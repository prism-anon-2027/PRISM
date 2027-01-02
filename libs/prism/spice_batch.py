"""Live-SPICE execution engine for PRISM:
- Single-Deck multi-condition ``(VDD, Temp)`` batching per BSIM4 process corner;
- Zero-cost BSIM4 ``.op`` transistor saturation/inversion telemetry extraction (``Phi_OP``);
- Strict ``ConditionLedger`` charging exact 1 unit per ``(candidate, condition)`` across all methods;
- 100-trial Pelgrom local-mismatch Monte Carlo engine (``mc_mm_switch=1``);
- Post-layout lumped internal-node parasitic capacitance injection (``c_par_ff``);
- Real SPICE Bode/transient waveform export for physical forensics and paper figures.
"""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
try:
    import fcntl
except ImportError:
    fcntl = None  # type: ignore
import math
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from libs.prism.benchmarks import Condition, PrismTask
from libs.prism.pdk_compiler import (
    active_bin_sky130_corner_deck,
    compile_ptm_corner_deck,
    full_sky130_corner_deck,
    ldo_sky130_includes,
    ngspice_bin,
    trimmed_sky130_corner_deck,
)

AC_POINTS_PER_DECADE = 40
AC_FSTART, AC_FSTOP = 1e-3, 1e9
OTA_FSTART, OTA_FSTOP = 1.0, 1e10
DEFAULT_TIMEOUT_S = 90.0


@dataclass
class SimOutcome:
    """Result of simulating one ``(candidate, condition)`` pair."""

    condition: str
    status: str  # "ok" | "fail:<reason>"
    metrics: dict[str, float] = field(default_factory=dict)
    seconds: float = 0.0
    op_telemetry: dict[str, Any] | None = None
    op_features: np.ndarray | None = None
    waveforms: dict[str, list[float]] | None = None

    @property
    def ok(self) -> bool:
        return self.status == "ok"


@dataclass
class ConditionLedger:
    """Hardware-independent accounting ledger enforcing 1 unit == 1 (candidate, condition)."""

    budget: int
    charged_sims: int = 0
    audit_sims: int = 0
    incumbent_sims: int = 0
    shadow_sims: int = 0
    shadow_seconds: float = 0.0
    cpu_wait_seconds: float = 0.0
    spice_seconds: float = 0.0
    surrogate_seconds: float = 0.0
    llm_seconds: float = 0.0
    llm_calls: int = 0
    llm_prompt_tokens: int = 0
    llm_completion_tokens: int = 0
    ngspice_invocations: int = 0

    @property
    def excluded_seconds(self) -> float:
        return self.shadow_seconds + self.cpu_wait_seconds

    @property
    def remaining(self) -> int:
        return max(0, self.budget - self.charged_sims)

    @property
    def exhausted(self) -> bool:
        return self.charged_sims >= self.budget

    def record(self, n_conds: int, seconds: float, kind: str = "main", invocations: int = 1) -> None:
        if kind == "shadow":
            self.shadow_sims += n_conds
            self.shadow_seconds += seconds
            return
        self.charged_sims += n_conds
        self.spice_seconds += seconds
        self.ngspice_invocations += invocations
        if kind == "audit":
            self.audit_sims += n_conds
        elif kind == "incumbent":
            self.incumbent_sims += n_conds


@contextmanager
def _cpu_slot_guard(ledger: ConditionLedger | None = None) -> Iterator[None]:
    """Acquire an exclusive physical CPU slot in /dev/shm when PRISM_CPU_SLOTS > 0."""
    n_slots = int(os.environ.get("PRISM_CPU_SLOTS", "0") or "0")
    if n_slots <= 0:
        yield
        return
    lock_dir = Path("/dev/shm") if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else Path(tempfile.gettempdir())
    t_w0 = time.perf_counter()
    fds: list[int] = []
    acquired_fd: int | None = None
    try:
        for i in range(n_slots):
            fd = os.open(str(lock_dir / f"prism_cpu_slot_{i}.lock"), os.O_CREAT | os.O_RDWR, 0o666)
            fds.append(fd)
        slot_start = os.getpid() % n_slots
        while acquired_fd is None:
            for off in range(n_slots):
                cand_fd = fds[(slot_start + off) % n_slots]
                try:
                    fcntl.flock(cand_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    acquired_fd = cand_fd
                    break
                except BlockingIOError:
                    continue
            if acquired_fd is None:
                time.sleep(0.004)
        wait_dt = time.perf_counter() - t_w0
        if ledger is not None:
            ledger.cpu_wait_seconds += wait_dt
        yield
    finally:
        if acquired_fd is not None:
            try:
                fcntl.flock(acquired_fd, fcntl.LOCK_UN)
            except OSError:
                pass
        for fd in fds:
            try:
                os.close(fd)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Subcircuit Parasitic Capacitance Injector
# ---------------------------------------------------------------------------
_SUBCKT_HDR_RE = re.compile(r"^\s*\.subckt\s+(\S+)\s+(.*)$", re.IGNORECASE)
_ENDS_RE = re.compile(r"^\s*\.ends\b", re.IGNORECASE)
_MOS_NODES_RE = re.compile(r"^\s*[xm]\S+\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+", re.IGNORECASE)


def inject_lumped_parasitics(netlist_text: str, target_subckt: str, c_par_ff: float) -> str:
    """Inject ``c_par_ff`` fF lumped capacitors to ground on internal subcircuit nodes."""
    if c_par_ff <= 0.0:
        return netlist_text
    c_val = f"{c_par_ff * 1e-15:.6e}"
    lines = netlist_text.splitlines()
    out: list[str] = []
    in_target = False
    ports: set[str] = set()
    internal_nodes: list[str] = []
    seen_nodes: set[str] = set()
    rails = {"0", "gnd", "gnda", "vss", "vdd", "vdda"}

    for line in lines:
        m_hdr = _SUBCKT_HDR_RE.match(line)
        if m_hdr and m_hdr.group(1).lower() == target_subckt.lower():
            in_target = True
            ports = {tok.lower() for tok in m_hdr.group(2).split() if "=" not in tok}
            internal_nodes = []
            seen_nodes = set()
            out.append(line)
            continue
        if in_target and _ENDS_RE.match(line):
            for idx, nd in enumerate(internal_nodes):
                out.append(f"Cpar_int_{idx} {nd} 0 {c_val}")
            in_target = False
            out.append(line)
            continue
        if in_target:
            mm = _MOS_NODES_RE.match(line)
            if mm:
                for nd_raw in mm.groups()[:3]:
                    nd_lo = nd_raw.lower()
                    if nd_lo not in ports and nd_lo not in rails and nd_lo not in seen_nodes:
                        seen_nodes.add(nd_lo)
                        internal_nodes.append(nd_raw)
        out.append(line)
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# BSIM4 Operating-Point (.op) Telemetry Parser
# ---------------------------------------------------------------------------
_OP_WANTED_KEYS = {"vgs", "vth", "vds", "vdsat", "gm", "gds", "id"}


def parse_bsim4_op_telemetry(stdout_text: str) -> tuple[dict[str, Any], np.ndarray]:
    """Parse ``show m : vgs vth vds vdsat gm gds id`` output from ngspice-42."""
    in_block = False
    devices: dict[str, dict[str, float]] = {}
    cur_cols: list[str] = []

    for raw_line in stdout_text.splitlines():
        if "PRISM_OP_START" in raw_line:
            in_block = True
            continue
        if "PRISM_OP_END" in raw_line:
            in_block = False
            break
        if not in_block:
            continue
        s = raw_line.strip()
        if not s:
            continue
        parts = s.split()
        if parts[0].lower() == "device" and len(parts) >= 2:
            cur_cols = parts[1:]
            for c in cur_cols:
                devices.setdefault(c, {})
            continue
        if parts[0].lower() == "model" and len(parts) >= 2:
            for c, mod in zip(cur_cols, parts[1:]):
                devices.setdefault(c, {})["_is_pmos"] = 1.0 if ("pfet" in mod.lower() or "_p_" in mod.lower()) else 0.0
            continue
        key = parts[0].lower()
        if key in _OP_WANTED_KEYS and cur_cols and len(parts) == 1 + len(cur_cols):
            for c, val_s in zip(cur_cols, parts[1:]):
                try:
                    devices[c][key] = float(val_s)
                except ValueError:
                    pass

    if not devices:
        return {"n_devices": 0, "devices": {}, "summary": {}}, np.zeros(12, dtype=float)

    vds_margins: list[float] = []
    vovs: list[float] = []
    gm_ids: list[float] = []
    gm_gdss: list[float] = []
    regions = {"cutoff": 0, "subthreshold": 0, "triode": 0, "saturation": 0}
    total_id = 0.0
    per_dev_summary: dict[str, dict[str, Any]] = {}

    for dev_name, d in devices.items():
        if "vds" not in d or "vdsat" not in d:
            continue
        vgs = abs(d.get("vgs", 0.0))
        vth = abs(d.get("vth", 0.4))
        vds = abs(d.get("vds", 0.0))
        vdsat = abs(d.get("vdsat", 0.05))
        gm = abs(d.get("gm", 0.0))
        gds = max(abs(d.get("gds", 1e-12)), 1e-15)
        id_a = abs(d.get("id", 0.0))
        total_id += id_a

        vov = vgs - vth
        vmarg = vds - vdsat
        gm_id = gm / max(id_a, 1e-12)
        gm_gds = min(gm / gds, 1e4)

        if vov < -0.045 or id_a < 1e-10:
            reg = "cutoff"
        elif vds < vdsat:
            reg = "triode"
        elif vov < 0.035:
            reg = "subthreshold"
        else:
            reg = "saturation"
        regions[reg] += 1

        vds_margins.append(vmarg)
        vovs.append(vov)
        gm_ids.append(min(gm_id, 40.0))
        gm_gdss.append(np.log10(max(gm_gds, 1.0)))

        # Simplify hierarchical ngspice device name (e.g., m.xop1.xm17.msky130... -> xm17)
        short_toks = [tok for tok in dev_name.split(".") if tok.startswith("xm") or tok.startswith("m")]
        short_name = short_toks[1] if len(short_toks) >= 2 else dev_name[-18:]
        per_dev_summary[short_name] = {
            "region": reg,
            "vov_v": round(vov, 4),
            "vds_margin_v": round(vmarg, 4),
            "gm_id": round(min(gm_id, 40.0), 2),
            "gm_gds": round(min(gm_gds, 9999.0), 1),
            "id_ua": round(id_a * 1e6, 3),
        }

    n_valid = max(len(vds_margins), 1)
    vm_arr = np.asarray(vds_margins, dtype=float) if vds_margins else np.zeros(1)
    vov_arr = np.asarray(vovs, dtype=float) if vovs else np.zeros(1)
    gmid_arr = np.asarray(gm_ids, dtype=float) if gm_ids else np.zeros(1)
    gmgds_arr = np.asarray(gm_gdss, dtype=float) if gm_gdss else np.zeros(1)

    op_vec = np.array(
        [
            float(np.clip(np.min(vm_arr), -1.0, 2.0)),
            float(np.clip(np.percentile(vm_arr, 15), -1.0, 2.0)),
            float(regions["triode"] / n_valid),
            float(regions["cutoff"] / n_valid),
            float(regions["subthreshold"] / n_valid),
            float(np.clip(np.min(vov_arr), -1.0, 2.0)),
            float(np.mean(gmid_arr) / 25.0),
            float(np.max(gmid_arr) / 35.0),
            float(np.min(gmgds_arr) / 4.0),
            float(np.mean(gmgds_arr) / 4.0),
            float(np.log10(max(total_id, 1e-12)) / 6.0),
            float(n_valid / 30.0),
        ],
        dtype=float,
    )
    bottlenecks = sorted(
        per_dev_summary.items(),
        key=lambda kv: (0 if kv[1]["region"] in ("cutoff", "triode") else 1, kv[1]["vds_margin_v"]),
    )[:8]
    telemetry = {
        "n_devices": n_valid,
        "region_counts": regions,
        "min_vds_margin_v": round(float(np.min(vm_arr)), 4),
        "bottleneck_devices": dict(bottlenecks),
    }
    return telemetry, op_vec


# ---------------------------------------------------------------------------
# Frequency-Response Helpers (Exact Unwrapped Phase Margin)
# ---------------------------------------------------------------------------
def _zero_db_crossings(freq: np.ndarray, gain_db: np.ndarray) -> list[tuple[float, int]]:
    above = gain_db >= 0.0
    out: list[tuple[float, int]] = []
    for i in np.nonzero(above[:-1] != above[1:])[0]:
        g0, g1 = float(gain_db[i]), float(gain_db[i + 1])
        f0, f1 = math.log10(float(freq[i])), math.log10(float(freq[i + 1]))
        frac = g0 / (g0 - g1) if g0 != g1 else 0.0
        out.append((10.0 ** (f0 + frac * (f1 - f0)), -1 if above[i] else 1))
    return out


def ugf_and_phase_margin(
    freq: np.ndarray,
    gain_db: np.ndarray,
    phase_rad: np.ndarray,
    inverting: bool = True,
) -> tuple[float, float]:
    """Unwrapped open-loop UGF and conservative phase margin across all 0 dB crossings."""
    if len(gain_db) == 0 or gain_db[0] < 0.0:
        return 0.0, -180.0
    crossings = _zero_db_crossings(freq, gain_db)
    downs = [f for f, d in crossings if d < 0]
    if not downs:
        return 0.0, -180.0
    phase = np.degrees(np.unwrap(phase_rad))
    ph0 = float(phase[0])
    if inverting:
        ref = 180.0 * (2.0 * round((ph0 / 180.0 - 1.0) / 2.0) + 1.0)
    else:
        ref = 360.0 * round(ph0 / 360.0)
    if abs(ph0 - ref) > 90.0:
        return float(downs[0]), -180.0
    logf = np.log10(freq)
    margins = [180.0 - (ref - float(np.interp(math.log10(f), logf, phase))) for f, _ in crossings]
    return float(downs[0]), float(min(margins))


def _read_wrdata(path: Path) -> np.ndarray:
    return np.loadtxt(path, skiprows=1, ndmin=2, dtype=float)


def _fmt_param(value: float | int) -> str:
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return f"{float(value):.6e}"


def _pdk_include_block(task: PrismTask, proc: str, deck_kind: str, wl_pairs: list[tuple[float, float]]) -> str:
    if task.pdk in ("ptm45", "ptm22"):
        deck = compile_ptm_corner_deck(task.pdk, proc)
        return f'.include "{deck}"'
    if task.family == "ldo":
        incs = ldo_sky130_includes(proc, deck_kind=deck_kind, wl_pairs_um=wl_pairs)
        return "\n".join(f'.include "{p}"' for p in incs)
    if deck_kind == "full":
        deck = full_sky130_corner_deck(proc)
    elif deck_kind == "trimmed":
        deck = trimmed_sky130_corner_deck(proc, include_lvt_mim=False)
    else:
        deck = active_bin_sky130_corner_deck(proc, wl_pairs, include_lvt_mim=False)
    return f'.include "{deck}"'


# ---------------------------------------------------------------------------
# Family-Specific Batched SPICE Deck Renderers & Parsers
# ---------------------------------------------------------------------------
def _run_amp_or_ota_proc_group(
    task: PrismTask,
    design: dict[str, float | int],
    conds: list[Condition],
    work: Path,
    deck_kind: str,
    wl_pairs: list[tuple[float, float]],
    extract_op_idx: int | None,
    c_par_ff: float,
    export_waveforms: bool,
    timeout: float,
) -> tuple[dict[str, SimOutcome], int]:
    """Run 1..N conditions sharing ``proc`` inside ONE ngspice deck for amp/folded_cascode/miller_ota."""
    t0 = time.perf_counter()
    proc = conds[0].proc
    nl_txt = inject_lumped_parasitics(task.netlist_text, task.subckt, c_par_ff)
    (work / "subckt.spice").write_text(nl_txt, encoding="utf-8")
    defaults_inc = ""
    if task.defaults_text:
        (work / "defaults.spice").write_text(task.defaults_text, encoding="utf-8")
        defaults_inc = '.include "defaults.spice"'

    params_str = " ".join(f"{k}={_fmt_param(v)}" for k, v in design.items())
    pdk_inc = _pdk_include_block(task, proc, deck_kind, wl_pairs)
    fstart = AC_FSTART if task.family == "amp" else OTA_FSTART
    fstop = AC_FSTOP if task.family == "amp" else OTA_FSTOP

    need_psn = any(s.metric == "psrr_n_db" for s in task.specs)
    c0 = conds[0]
    ctrl_blocks: list[str] = []
    for idx, cond in enumerate(conds):
        vcm = task.vcm_ratio * cond.vdd
        tag = f"c{idx}"
        if idx > 0:
            ctrl_blocks.append(f"alter @Vsup[dc] = {cond.vdd:.6g}")
            ctrl_blocks.append(f"alter @Vindc[dc] = {vcm:.6g}")
            ctrl_blocks.append(f"alter @Vin[dc] = {vcm:.6g}")
        ctrl_blocks.append(f"option temp = {cond.temp:g}")
        ctrl_blocks.append("op")
        if extract_op_idx == idx:
            ctrl_blocks.append("echo PRISM_OP_START")
            ctrl_blocks.append("show m : vgs vth vds vdsat gm gds id")
            ctrl_blocks.append("echo PRISM_OP_END")
        ctrl_blocks.extend(
            [
                "let p_vo = v(opout)",
                "let p_idd = i(Vsup)",
                f"echo PRISM_DC_{tag} $&p_vo $&p_idd",
                f"ac dec {AC_POINTS_PER_DECADE} {fstart:g} {fstop:g}",
                f"wrdata ac_{tag}_dm vdb(opout) vp(opout)",
                "alter @Vcmac[acmag] = 1",
                f"ac lin 1 {fstart:g} {fstart:g}",
                "let p_cm = real(vdb(opout))",
                f"echo PRISM_CM_{tag} $&p_cm",
                "alter @Vcmac[acmag] = 0",
                "alter @Vin[acmag] = 0",
                "alter @Vsup[acmag] = 1",
                f"ac lin 1 {fstart:g} {fstart:g}",
                "let p_psp = real(vdb(opout))",
                f"echo PRISM_PSP_{tag} $&p_psp",
                "alter @Vsup[acmag] = 0",
            ]
        )
        if need_psn:
            ctrl_blocks.extend(
                [
                    "alter @Vgnd[acmag] = 1",
                    f"ac lin 1 {fstart:g} {fstart:g}",
                    "let p_psn = real(vdb(opout))",
                    f"echo PRISM_PSN_{tag} $&p_psn",
                    "alter @Vgnd[acmag] = 0",
                ]
            )
        ctrl_blocks.append("alter @Vin[acmag] = 1")

    deck_str = f"""* PRISM Single-Deck Batch Amp/OTA ({task.name}, {proc}, {len(conds)} conds)
.include "subckt.spice"
{defaults_inc}
.param {params_str}
.param mc_mm_switch=0
.param mc_pr_switch=0
{pdk_inc}
.options noopalter
.temp {c0.temp:g}
.param cload_tb={task.cload:.6g}
Vsup vdd 0 dc {c0.vdd:.6g} ac 0
Vgnd vss 0 dc 0 ac 0
Vindc opin_dc 0 dc {task.vcm_ratio * c0.vdd:.6g}
Vcmac opin opin_dc dc 0 ac 0
Vin signal_in 0 dc {task.vcm_ratio * c0.vdd:.6g} ac 1
Lfb opout opout_dc 1T
Cin opout_dc signal_in 1T
Xop1 vss vdd opout_dc opin opout {task.subckt}
Cload1 opout 0 {{cload_tb}}
.control
set wr_singlescale
set wr_vecnames
{chr(10).join(ctrl_blocks)}
echo PRISM_BATCH_DONE
quit
.endc
.end
"""
    (work / ".spiceinit").write_text("set ngbehavior=hsa\nset num_threads=1\n", encoding="utf-8")
    (work / "batch.cir").write_text(deck_str, encoding="utf-8")
    try:
        proc_run = subprocess.run(
            [ngspice_bin(), "-b", "batch.cir"],
            cwd=work,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        dt = (time.perf_counter() - t0) / max(len(conds), 1)
        return {c.key: SimOutcome(c.key, "fail:timeout", {}, dt) for c in conds}, 1

    out_txt = proc_run.stdout + proc_run.stderr
    elapsed = time.perf_counter() - t0
    per_sec = elapsed / max(len(conds), 1)
    if proc_run.returncode != 0 or "PRISM_BATCH_DONE" not in out_txt:
        return {c.key: SimOutcome(c.key, "fail:ngspice", {}, per_sec) for c in conds}, 1

    op_tel, op_vec = (
        parse_bsim4_op_telemetry(out_txt) if extract_op_idx is not None else (None, None)
    )
    dc_map: dict[str, tuple[float, float]] = {}
    cm_map: dict[str, float] = {}
    psp_map: dict[str, float] = {}
    psn_map: dict[str, float] = {}
    for line in out_txt.splitlines():
        if line.startswith("PRISM_DC_"):
            toks = line.split()
            if len(toks) >= 3:
                try:
                    dc_map[toks[0].replace("PRISM_DC_", "")] = (float(toks[1]), float(toks[2]))
                except ValueError:
                    pass
        elif line.startswith("PRISM_CM_"):
            toks = line.split()
            if len(toks) >= 2:
                try:
                    cm_map[toks[0].replace("PRISM_CM_", "")] = float(toks[1])
                except ValueError:
                    pass
        elif line.startswith("PRISM_PSP_"):
            toks = line.split()
            if len(toks) >= 2:
                try:
                    psp_map[toks[0].replace("PRISM_PSP_", "")] = float(toks[1])
                except ValueError:
                    pass
        elif line.startswith("PRISM_PSN_"):
            toks = line.split()
            if len(toks) >= 2:
                try:
                    psn_map[toks[0].replace("PRISM_PSN_", "")] = float(toks[1])
                except ValueError:
                    pass

    results: dict[str, SimOutcome] = {}
    for idx, cond in enumerate(conds):
        tag = f"c{idx}"
        vcm = task.vcm_ratio * cond.vdd
        try:
            vo, idd = dc_map[tag]
            dm = _read_wrdata(work / f"ac_{tag}_dm")
            ugf_val, pm_val = ugf_and_phase_margin(dm[:, 0], dm[:, 1], dm[:, 2], inverting=True)
            vos_v = float(vo - vcm)
            metrics = {
                "gain_db": float(dm[0, 1]),
                "ugf_hz": ugf_val,
                "pm_deg": pm_val,
                "cmrr_db": float(dm[0, 1] - cm_map[tag]),
                "psrr_p_db": float(dm[0, 1] - psp_map[tag]),
                "psrr_n_db": float(dm[0, 1] - psn_map[tag]) if need_psn else float(dm[0, 1] - psp_map[tag]),
                "power_w": float(max(-idd * cond.vdd, 0.0)),
                "vos_v": vos_v,
                "vos_abs_v": abs(vos_v),
            }
            if any(not np.isfinite(v) for v in metrics.values()):
                results[cond.key] = SimOutcome(cond.key, "fail:nonfinite", {}, per_sec)
                continue
            wf = None
            if export_waveforms:
                stride = max(1, len(dm) // 120)
                wf = {
                    "freq_hz": dm[::stride, 0].tolist(),
                    "gain_db": dm[::stride, 1].tolist(),
                    "phase_deg": np.degrees(np.unwrap(dm[::stride, 2])).tolist(),
                }
            results[cond.key] = SimOutcome(
                cond.key,
                "ok",
                metrics,
                per_sec,
                op_telemetry=op_tel if extract_op_idx == idx else None,
                op_features=op_vec if extract_op_idx == idx else None,
                waveforms=wf,
            )
        except Exception as exc:
            results[cond.key] = SimOutcome(cond.key, f"fail:parse:{type(exc).__name__}", {}, per_sec)
    return results, 1


def _run_ldo_proc_group(
    task: PrismTask,
    design: dict[str, float | int],
    conds: list[Condition],
    work: Path,
    deck_kind: str,
    wl_pairs: list[tuple[float, float]],
    extract_op_idx: int | None,
    c_par_ff: float,
    export_waveforms: bool,
    timeout: float,
) -> tuple[dict[str, SimOutcome], int]:
    """Single-deck batched LDO AC/DC + transient load-step simulator."""
    t0 = time.perf_counter()
    proc = conds[0].proc
    nl_txt = inject_lumped_parasitics(task.netlist_text, task.subckt, c_par_ff)
    (work / "ldo_sub.spice").write_text(nl_txt, encoding="utf-8")
    params_str = " ".join(f"{k}={_fmt_param(v)}" for k, v in design.items())
    pdk_inc = _pdk_include_block(task, proc, deck_kind, wl_pairs)
    vref = 0.4
    vout_nom = 1.6
    imax, imin = 8e-3, 1e-3
    sweep = f"ac dec {AC_POINTS_PER_DECADE} 0.1 1e9"

    c0 = conds[0]
    ac_ctrl: list[str] = []
    tr_ctrl: list[str] = []
    for idx, cond in enumerate(conds):
        tag = f"c{idx}"
        if idx > 0:
            ac_ctrl.extend([f"alterparam supply_voltage = {cond.vdd:.6g}", "reset"])
            tr_ctrl.extend([f"alterparam supply_voltage = {cond.vdd:.6g}", "reset"])
        ac_ctrl.append(f"option temp = {cond.temp:g}")
        ac_ctrl.append("op")
        if extract_op_idx == idx:
            ac_ctrl.extend(["echo PRISM_OP_START", "show m : vgs vth vds vdsat gm gds id", "echo PRISM_OP_END"])
        ac_ctrl.extend(
            [
                "let p_vo = v(vout_cl)",
                "let p_idd = i(Vcl)",
                f"echo PRISM_LDO_MAX_{tag} $&p_vo $&p_idd",
                f"alter Iload2 dc={imin:g}",
                "op",
                "let p_vo = v(vout_cl)",
                "let p_idd = i(Vcl)",
                f"echo PRISM_LDO_MIN_{tag} $&p_vo $&p_idd",
                f"alter Iload2 dc={imax:g}",
                "alter @Vcl[acmag] = 1",
                sweep,
                f"wrdata ldo_{tag}_max vdb(vout_lg) vp(vout_lg) vdb(vout_cl)",
                f"alter Iload1 dc={imin:g}",
                f"alter Iload2 dc={imin:g}",
                sweep,
                f"wrdata ldo_{tag}_min vdb(vout_lg) vp(vout_lg) vdb(vout_cl)",
                f"alter Iload1 dc={imax:g}",
                f"alter Iload2 dc={imax:g}",
                "alter @Vcl[acmag] = 0",
            ]
        )
        tr_ctrl.extend(
            [
                f"option temp = {cond.temp:g}",
                "tran 50n 20u",
                "let p_tend = vecmax(time)",
                "meas tran p_vmin MIN v(vout) from=0 to=10u",
                "meas tran p_vmax MAX v(vout) from=9u to=20u",
                f"echo PRISM_LDO_TR_{tag} $&p_tend $&p_vmin $&p_vmax",
            ]
        )
        if export_waveforms and idx == 0:
            tr_ctrl.append(f"wrdata ldo_{tag}_tran v(vout)")

    hdr = f"""* PRISM Batched LDO ({proc}, {len(conds)} conds)
.include "ldo_sub.spice"
.param {params_str}
.param mc_mm_switch=0
.param mc_pr_switch=0
{pdk_inc}
.temp {c0.temp:g}
.param supply_voltage={c0.vdd:.6g}
.param vref_tb={vref:g}
Vindc vref_in 0 dc {{vref_tb}}
"""
    ac_deck = hdr + f"""Vlg vdd_lg 0 dc {{supply_voltage}} ac 0
Vin signal_in 0 dc {{vref_tb}} ac 1
x1 0 vdd_lg vref_in vout_lg vfb_lg vinp_lg ib_lg {task.subckt}
Ib1 ib_lg 0 dc {{current_0_bias}}
Lfb vinp_lg vfb_lg 1T
Cfb vinp_lg signal_in 1T
XCL1 vout_lg 0 sky130_fd_pr__cap_mim_m3_1 W=30 L=30 MF={{M_CL}} m={{M_CL}}
Iload1 vout_lg 0 dc {imax:g}
Vcl vdd_cl 0 dc {{supply_voltage}} ac 0
x2 0 vdd_cl vref_in vout_cl vfb_cl vfb_cl ib_cl {task.subckt}
Ib2 ib_cl 0 dc {{current_0_bias}}
XCL2 vout_cl 0 sky130_fd_pr__cap_mim_m3_1 W=30 L=30 MF={{M_CL}} m={{M_CL}}
Iload2 vout_cl 0 dc {imax:g}
.control
set wr_singlescale
set wr_vecnames
{chr(10).join(ac_ctrl)}
echo PRISM_BATCH_DONE
quit
.endc
.end
"""
    tr_deck = hdr + f"""Vcl vdd_cl 0 dc {{supply_voltage}}
x1 0 vdd_cl vref_in vout vfb vfb ib {task.subckt}
Ib1 ib 0 dc {{current_0_bias}}
XCL vout 0 sky130_fd_pr__cap_mim_m3_1 W=30 L=30 MF={{M_CL}} m={{M_CL}}
Iload1 vout 0 pulse(1m 8m 1u 100n 100n 8u 20u)
.control
set wr_singlescale
set wr_vecnames
{chr(10).join(tr_ctrl)}
echo PRISM_BATCH_DONE
quit
.endc
.end
"""
    (work / ".spiceinit").write_text("set ngbehavior=hsa\nset num_threads=1\n", encoding="utf-8")
    (work / "acdc.cir").write_text(ac_deck, encoding="utf-8")
    (work / "tran.cir").write_text(tr_deck, encoding="utf-8")

    try:
        r_ac = subprocess.run([ngspice_bin(), "-b", "acdc.cir"], cwd=work, capture_output=True, text=True, timeout=timeout)
        rem_t = max(5.0, timeout - (time.perf_counter() - t0))
        r_tr = subprocess.run([ngspice_bin(), "-b", "tran.cir"], cwd=work, capture_output=True, text=True, timeout=rem_t)
    except subprocess.TimeoutExpired:
        dt = (time.perf_counter() - t0) / max(len(conds), 1)
        return {c.key: SimOutcome(c.key, "fail:timeout", {}, dt) for c in conds}, 2

    out_ac = r_ac.stdout + r_ac.stderr
    out_tr = r_tr.stdout + r_tr.stderr
    per_sec = (time.perf_counter() - t0) / max(len(conds), 1)
    if "PRISM_BATCH_DONE" not in out_ac or "PRISM_BATCH_DONE" not in out_tr:
        return {c.key: SimOutcome(c.key, "fail:ngspice", {}, per_sec) for c in conds}, 2

    op_tel, op_vec = (parse_bsim4_op_telemetry(out_ac) if extract_op_idx is not None else (None, None))
    op_max_map, op_min_map, tr_map = {}, {}, {}
    for line in out_ac.splitlines():
        if line.startswith("PRISM_LDO_MAX_"):
            p = line.split()
            if len(p) >= 3:
                op_max_map[p[0].replace("PRISM_LDO_MAX_", "")] = (float(p[1]), float(p[2]))
        elif line.startswith("PRISM_LDO_MIN_"):
            p = line.split()
            if len(p) >= 3:
                op_min_map[p[0].replace("PRISM_LDO_MIN_", "")] = (float(p[1]), float(p[2]))
    for line in out_tr.splitlines():
        if line.startswith("PRISM_LDO_TR_"):
            p = line.split()
            if len(p) >= 4:
                try:
                    tr_map[p[0].replace("PRISM_LDO_TR_", "")] = (float(p[1]), float(p[2]), float(p[3]))
                except ValueError:
                    pass

    results: dict[str, SimOutcome] = {}
    for idx, cond in enumerate(conds):
        tag = f"c{idx}"
        try:
            vo_max, idd_max = op_max_map[tag]
            vo_min, _ = op_min_map[tag]
            tend, vmin, vmax = tr_map[tag]
            if tend < 19.5e-6:
                results[cond.key] = SimOutcome(cond.key, "fail:tran_abort", {}, per_sec)
                continue
            ac_max = _read_wrdata(work / f"ldo_{tag}_max")
            ac_min = _read_wrdata(work / f"ldo_{tag}_min")
            gbw_max, pm_max = ugf_and_phase_margin(ac_max[:, 0], ac_max[:, 1], ac_max[:, 2])
            gbw_min, pm_min = ugf_and_phase_margin(ac_min[:, 0], ac_min[:, 1], ac_min[:, 2])
            metrics = {
                "vos_max_v": abs(vo_max - vout_nom),
                "vos_min_v": abs(vo_min - vout_nom),
                "ldr": abs(vo_min - vo_max) / max(abs(0.5 * (vo_min + vo_max)), 1e-6),
                "power_q_w": max((-idd_max - imax) * cond.vdd, 0.0),
                "undershoot_v": max(0.0, vout_nom - vmin),
                "overshoot_v": max(0.0, vmax - vout_nom),
                "gbw_max_hz": gbw_max,
                "pm_max_deg": pm_max,
                "psrr_max_db": float(ac_max[0, 3]),
                "gbw_min_hz": gbw_min,
                "pm_min_deg": pm_min,
                "psrr_min_db": float(ac_min[0, 3]),
            }
            wf = None
            if export_waveforms and idx == 0 and (work / f"ldo_{tag}_tran").is_file():
                tr_arr = _read_wrdata(work / f"ldo_{tag}_tran")
                st = max(1, len(tr_arr) // 600)
                wf = {"time_s": tr_arr[::st, 0].tolist(), "vout_v": tr_arr[::st, -1].tolist()}
            results[cond.key] = SimOutcome(
                cond.key,
                "ok",
                metrics,
                per_sec,
                op_telemetry=op_tel if extract_op_idx == idx else None,
                op_features=op_vec if extract_op_idx == idx else None,
                waveforms=wf,
            )
        except Exception as exc:
            results[cond.key] = SimOutcome(cond.key, f"fail:parse:{type(exc).__name__}", {}, per_sec)
    return results, 2


def _run_bandgap_proc_group(
    task: PrismTask,
    design: dict[str, float | int],
    conds: list[Condition],
    work: Path,
    deck_kind: str,
    wl_pairs: list[tuple[float, float]],
    extract_op_idx: int | None,
    c_par_ff: float,
    export_waveforms: bool,
    timeout: float,
) -> tuple[dict[str, SimOutcome], int]:
    """Single-deck batched Bandgap Reference (DC + -40..125C TC sweep + line reg + PSRR)."""
    t0 = time.perf_counter()
    proc = conds[0].proc
    nl_txt = inject_lumped_parasitics(task.netlist_text, task.subckt, c_par_ff)
    (work / "bg_sub.spice").write_text(nl_txt, encoding="utf-8")
    params_str = " ".join(f"{k}={_fmt_param(v)}" for k, v in design.items())
    pdk_inc = _pdk_include_block(task, proc, deck_kind, wl_pairs)
    c0 = conds[0]

    ctrl: list[str] = []
    for idx, cond in enumerate(conds):
        tag = f"c{idx}"
        if idx > 0:
            ctrl.extend([f"alterparam supply_voltage = {cond.vdd:.6g}", "reset"])
        ctrl.append(f"option temp = {cond.temp:g}")
        ctrl.append("op")
        if extract_op_idx == idx:
            ctrl.extend(["echo PRISM_OP_START", "show m : vgs vth vds vdsat gm gds id", "echo PRISM_OP_END"])
        ctrl.extend(
            [
                "let p_vref = v(vref)",
                "let p_idd = i(Vdd)",
                "let p_vbal = abs(v(xbg.va) - v(xbg.vb))",
                f"echo PRISM_BG_OP_{tag} $&p_vref $&p_idd $&p_vbal",
                # Temperature sweep -40..125C at this supply voltage
                "dc temp -40 125 15",
                "let p_vmin = vecmin(v(vref))",
                "let p_vmax = vecmax(v(vref))",
                f"echo PRISM_BG_TC_{tag} $&p_vmin $&p_vmax",
            ]
        )
        if export_waveforms and idx == 0:
            ctrl.append(f"wrdata bg_{tag}_tc temp-sweep v(vref)")
        v_lo, v_hi = 0.92 * task.vdd_nom, 1.08 * task.vdd_nom
        ctrl.extend(
            [
                f"option temp = {cond.temp:g}",
                f"dc Vdd {v_lo:.4g} {v_hi:.4g} {(v_hi - v_lo)/4.0:.4g}",
                "let p_lmin = vecmin(v(vref))",
                "let p_lmax = vecmax(v(vref))",
                f"echo PRISM_BG_LN_{tag} $&p_lmin $&p_lmax",
                "alter @Vdd[acmag] = 1",
                "ac dec 10 100 100k",
                "meas ac p_psrr1k FIND vdb(vref) AT=1k",
                f"echo PRISM_BG_PSRR_{tag} $&p_psrr1k",
                "alter @Vdd[acmag] = 0",
            ]
        )

    deck_str = f"""* PRISM Batched Bandgap ({proc}, {len(conds)} conds)
.include "bg_sub.spice"
.param {params_str}
.param mc_mm_switch=0
.param mc_pr_switch=0
{pdk_inc}
.temp {c0.temp:g}
.param supply_voltage={c0.vdd:.6g}
Vdd vdd 0 dc {{supply_voltage}} ac 0
Vgnd vss 0 dc 0
xbg vss vdd vref {task.subckt}
.control
set wr_singlescale
set wr_vecnames
{chr(10).join(ctrl)}
echo PRISM_BATCH_DONE
quit
.endc
.end
"""
    (work / ".spiceinit").write_text("set ngbehavior=hsa\nset num_threads=1\n", encoding="utf-8")
    (work / "bg.cir").write_text(deck_str, encoding="utf-8")
    try:
        r = subprocess.run([ngspice_bin(), "-b", "bg.cir"], cwd=work, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        dt = (time.perf_counter() - t0) / max(len(conds), 1)
        return {c.key: SimOutcome(c.key, "fail:timeout", {}, dt) for c in conds}, 1

    out_txt = r.stdout + r.stderr
    per_sec = (time.perf_counter() - t0) / max(len(conds), 1)
    if r.returncode != 0 or "PRISM_BATCH_DONE" not in out_txt:
        return {c.key: SimOutcome(c.key, "fail:ngspice", {}, per_sec) for c in conds}, 1

    op_tel, op_vec = (parse_bsim4_op_telemetry(out_txt) if extract_op_idx is not None else (None, None))
    op_m, tc_m, ln_m, ps_m = {}, {}, {}, {}
    for line in out_txt.splitlines():
        p = line.split()
        if len(p) >= 4 and p[0].startswith("PRISM_BG_OP_"):
            op_m[p[0].replace("PRISM_BG_OP_", "")] = (float(p[1]), float(p[2]), float(p[3]))
        elif len(p) >= 3 and p[0].startswith("PRISM_BG_TC_"):
            tc_m[p[0].replace("PRISM_BG_TC_", "")] = (float(p[1]), float(p[2]))
        elif len(p) >= 3 and p[0].startswith("PRISM_BG_LN_"):
            ln_m[p[0].replace("PRISM_BG_LN_", "")] = (float(p[1]), float(p[2]))
        elif len(p) >= 2 and p[0].startswith("PRISM_BG_PSRR_"):
            try:
                ps_m[p[0].replace("PRISM_BG_PSRR_", "")] = float(p[1])
            except ValueError:
                pass

    v_span = 0.16 * task.vdd_nom
    results: dict[str, SimOutcome] = {}
    for idx, cond in enumerate(conds):
        tag = f"c{idx}"
        try:
            vref_dc, idd, vbal = op_m[tag]
            vmin, vmax = tc_m[tag]
            lmin, lmax = ln_m[tag]
            psrr_raw_db = ps_m[tag]  # negative dB -> rejection is -psrr_raw_db
            vavg = max(0.5 * (vmin + vmax), 0.1)
            tc_ppm = (vmax - vmin) / (vavg * 165.0) * 1e6
            line_reg_mv_v = ((lmax - lmin) * 1e3) / v_span
            metrics = {
                "vref_v": vref_dc,
                "vref_err_v": abs(vref_dc - 1.00),
                "tc_ppm_c": tc_ppm,
                "line_reg_mv_v": line_reg_mv_v,
                "psrr_1k_db": float(-psrr_raw_db),
                "loop_bal_v": vbal,
                "power_w": max(-idd * cond.vdd, 0.0),
            }
            results[cond.key] = SimOutcome(
                cond.key,
                "ok",
                metrics,
                per_sec,
                op_telemetry=op_tel if extract_op_idx == idx else None,
                op_features=op_vec if extract_op_idx == idx else None,
            )
        except Exception as exc:
            results[cond.key] = SimOutcome(cond.key, f"fail:parse:{type(exc).__name__}", {}, per_sec)
    return results, 1


def _run_comparator_proc_group(
    task: PrismTask,
    design: dict[str, float | int],
    conds: list[Condition],
    work: Path,
    deck_kind: str,
    wl_pairs: list[tuple[float, float]],
    extract_op_idx: int | None,
    c_par_ff: float,
    export_waveforms: bool,
    timeout: float,
) -> tuple[dict[str, SimOutcome], int]:
    """Single-deck batched StrongARM dynamic latch comparator transient simulator."""
    t0 = time.perf_counter()
    proc = conds[0].proc
    nl_txt = inject_lumped_parasitics(task.netlist_text, task.subckt, c_par_ff)
    (work / "comp_sub.spice").write_text(nl_txt, encoding="utf-8")
    params_str = " ".join(f"{k}={_fmt_param(v)}" for k, v in design.items())
    pdk_inc = _pdk_include_block(task, proc, deck_kind, wl_pairs)
    is_22 = task.pdk == "ptm22"
    # Clock period: 4 ns (250 MHz) for SKY130, 2 ns (500 MHz) for PTM 22nm LP
    t_per = 2.0e-9 if is_22 else 4.0e-9
    t_half = 0.5 * t_per
    t_rf = 25e-12 if is_22 else 40e-12
    dv_in = 6.0e-3 if is_22 else 5.0e-3  # +/-5 mV (SKY130) or +/-6 mV (PTM22) input differential test
    t_step = t_per / 200.0
    t_stop = 2.0 * t_per

    c0 = conds[0]
    ctrl: list[str] = []
    for idx, cond in enumerate(conds):
        tag = f"c{idx}"
        vcm = task.vcm_ratio * cond.vdd
        if idx > 0:
            ctrl.extend(
                [
                    f"alterparam supply_voltage = {cond.vdd:.6g}",
                    f"alterparam vcm_tb = {vcm:.6g}",
                    "reset",
                ]
            )
        ctrl.append(f"option temp = {cond.temp:g}")
        if extract_op_idx == idx:
            # Evaluate DC operating point during active evaluation phase (clk=VDD) to inspect input/tail saturation
            ctrl.extend(
                [
                    f"alter Vclk dc = {cond.vdd:.6g}",
                    "op",
                    "echo PRISM_OP_START",
                    "show m : vgs vth vds vdsat gm gds id",
                    "echo PRISM_OP_END",
                    "reset",
                    f"option temp = {cond.temp:g}",
                ]
            )
        # Cycle 1: clk high on [0.5*T, 1.0*T] with Vin_diff = +dv_in -> outp high, outn low
        # Precharge on [1.0*T, 1.5*T] -> outp, outn return to VDD
        # Cycle 2: clk high on [1.5*T, 2.0*T] with Vin_diff = -dv_in -> outn high, outp low
        t_eval1_end = 0.96 * t_per
        t_pre_end = 1.46 * t_per
        t_eval2_end = 1.96 * t_per
        t_clk1_edge = t_half + 0.5 * t_rf
        ctrl.extend(
            [
                f"tran {t_step:.4e} {t_stop:.4e}",
                "let vdiff = v(outp) - v(outn)",
                f"meas tran vd1 FIND vdiff AT={t_eval1_end:.6e}",
                f"meas tran vrp FIND v(outp) AT={t_pre_end:.6e}",
                f"meas tran vrn FIND v(outn) AT={t_pre_end:.6e}",
                f"meas tran vd2 FIND vdiff AT={t_eval2_end:.6e}",
                f"let v_thresh = {0.5 * cond.vdd:.6g}",
                "let tcross1 = -1",
                f"meas tran tcross1 WHEN vdiff=v_thresh RISE=1 FROM={t_half:.6e} TO={t_per:.6e}",
                "let i_pos = -i(Vdd)",
                f"meas tran q_tot INTEG i_pos FROM=0 TO={t_stop:.6e}",
                f"echo PRISM_COMP_{tag} $&vd1 $&vd2 $&vrp $&vrn $&tcross1 $&q_tot",
            ]
        )
        if export_waveforms:
            ctrl.append(f"wrdata comp_{tag}_tr v(clk) v(outp) v(outn)")

    vcm0 = task.vcm_ratio * c0.vdd
    deck_str = f"""* PRISM Batched StrongARM Comparator ({task.name}, {proc}, {len(conds)} conds)
.include "comp_sub.spice"
.param {params_str}
.param mc_mm_switch=0
.param mc_pr_switch=0
{pdk_inc}
.temp {c0.temp:g}
.param supply_voltage={c0.vdd:.6g}
.param vcm_tb={vcm0:.6g}
Vdd vdd 0 dc {{supply_voltage}}
Vgnd vss 0 dc 0
Vclk clk 0 pulse(0 {{supply_voltage}} {t_half:.6e} {t_rf:.6e} {t_rf:.6e} {t_half - t_rf:.6e} {t_per:.6e})
Vinp vinp 0 pwl(0 {{vcm_tb + {0.5*dv_in:.6e}}} {1.25*t_per:.6e} {{vcm_tb + {0.5*dv_in:.6e}}} {1.26*t_per:.6e} {{vcm_tb - {0.5*dv_in:.6e}}} {t_stop:.6e} {{vcm_tb - {0.5*dv_in:.6e}}})
Vinn vinn 0 pwl(0 {{vcm_tb - {0.5*dv_in:.6e}}} {1.25*t_per:.6e} {{vcm_tb - {0.5*dv_in:.6e}}} {1.26*t_per:.6e} {{vcm_tb + {0.5*dv_in:.6e}}} {t_stop:.6e} {{vcm_tb + {0.5*dv_in:.6e}}})
xcmp vss vdd clk vinp vinn outp outn {task.subckt}
Clp outp 0 {task.cload:.6e}
Cln outn 0 {task.cload:.6e}
.control
set wr_singlescale
set wr_vecnames
{chr(10).join(ctrl)}
echo PRISM_BATCH_DONE
quit
.endc
.end
"""
    (work / ".spiceinit").write_text("set ngbehavior=hsa\nset num_threads=1\n", encoding="utf-8")
    (work / "comp.cir").write_text(deck_str, encoding="utf-8")
    try:
        r = subprocess.run([ngspice_bin(), "-b", "comp.cir"], cwd=work, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        dt = (time.perf_counter() - t0) / max(len(conds), 1)
        return {c.key: SimOutcome(c.key, "fail:timeout", {}, dt) for c in conds}, 1

    out_txt = r.stdout + r.stderr
    per_sec = (time.perf_counter() - t0) / max(len(conds), 1)
    if r.returncode != 0 or "PRISM_BATCH_DONE" not in out_txt:
        return {c.key: SimOutcome(c.key, "fail:ngspice", {}, per_sec) for c in conds}, 1

    op_tel, op_vec = (parse_bsim4_op_telemetry(out_txt) if extract_op_idx is not None else (None, None))
    comp_m: dict[str, list[str]] = {}
    for line in out_txt.splitlines():
        if line.startswith("PRISM_COMP_"):
            p = line.split()
            if len(p) >= 7:
                comp_m[p[0].replace("PRISM_COMP_", "")] = p[1:7]

    t_clk1_edge = t_half + 0.5 * t_rf
    results: dict[str, SimOutcome] = {}
    for idx, cond in enumerate(conds):
        tag = f"c{idx}"
        try:
            raw_vals = comp_m[tag]
            vd1 = float(raw_vals[0])
            vd2 = float(raw_vals[1])
            vrp = float(raw_vals[2])
            vrn = float(raw_vals[3])
            try:
                tcross = float(raw_vals[4])
                delay_s = max(1e-12, tcross - t_clk1_edge) if tcross >= t_half else t_half
            except ValueError:
                delay_s = t_half
            q_tot = float(raw_vals[5])
            energy_j = max(0.0, 0.5 * q_tot * cond.vdd)
            reset_err = max(abs(cond.vdd - vrp), abs(cond.vdd - vrn)) / cond.vdd
            metrics = {
                "swing_pos_ratio": vd1 / cond.vdd,
                "swing_neg_ratio": -vd2 / cond.vdd,
                "reset_err_ratio": reset_err,
                "delay_s": delay_s,
                "energy_j": energy_j,
            }
            wf = None
            wf_path = work / f"comp_{tag}_tr"
            if export_waveforms and wf_path.is_file():
                tr_arr = _read_wrdata(wf_path)
                if tr_arr.ndim == 2 and tr_arr.shape[1] >= 4:
                    st = max(1, len(tr_arr) // 600)
                    t_ns = (tr_arr[::st, 0] * 1e9).tolist()
                    clk_v = tr_arr[::st, -3].tolist()
                    outp_v = tr_arr[::st, -2].tolist()
                    outn_v = tr_arr[::st, -1].tolist()
                    vdiff_v = (tr_arr[::st, -2] - tr_arr[::st, -1]).tolist()
                    wf = {
                        "time_ns": t_ns,
                        "clk_v": clk_v,
                        "outp_v": outp_v,
                        "outn_v": outn_v,
                        "vdiff_v": vdiff_v,
                    }
            results[cond.key] = SimOutcome(
                cond.key,
                "ok",
                metrics,
                per_sec,
                op_telemetry=op_tel if extract_op_idx == idx else None,
                op_features=op_vec if extract_op_idx == idx else None,
                waveforms=wf,
            )
        except Exception as exc:
            results[cond.key] = SimOutcome(cond.key, f"fail:parse:{type(exc).__name__}", {}, per_sec)
    return results, 1


def _run_biquad_proc_group(
    task: PrismTask,
    design: dict[str, float | int],
    conds: list[Condition],
    work: Path,
    deck_kind: str,
    wl_pairs: list[tuple[float, float]],
    extract_op_idx: int | None,
    c_par_ff: float,
    export_waveforms: bool,
    timeout: float,
) -> tuple[dict[str, SimOutcome], int]:
    """Single-deck batched Active-RC Low-Pass Biquad Filter AC/DC simulator."""
    t0 = time.perf_counter()
    proc = conds[0].proc
    nl_txt = inject_lumped_parasitics(task.netlist_text, task.subckt, c_par_ff)
    (work / "flt_sub.spice").write_text(nl_txt, encoding="utf-8")
    params_str = " ".join(f"{k}={_fmt_param(v)}" for k, v in design.items())
    pdk_inc = _pdk_include_block(task, proc, deck_kind, wl_pairs)
    c0 = conds[0]

    ctrl: list[str] = []
    for idx, cond in enumerate(conds):
        tag = f"c{idx}"
        vcm = task.vcm_ratio * cond.vdd
        if idx > 0:
            ctrl.extend(
                [
                    f"alterparam supply_voltage = {cond.vdd:.6g}",
                    f"alterparam vcm_tb = {vcm:.6g}",
                    "reset",
                ]
            )
        ctrl.append(f"option temp = {cond.temp:g}")
        ctrl.append("op")
        if extract_op_idx == idx:
            ctrl.extend(["echo PRISM_OP_START", "show m : vgs vth vds vdsat gm gds id", "echo PRISM_OP_END"])
        ctrl.extend(
            [
                "let p_vo = v(vout)",
                "let p_idd = i(Vdd)",
                f"echo PRISM_FLT_DC_{tag} $&p_vo $&p_idd",
                "ac dec 50 1k 100Meg",
                f"wrdata flt_{tag}_ac vdb(vout) vp(vout)",
            ]
        )

    deck_str = f"""* PRISM Batched Active-RC Biquad ({proc}, {len(conds)} conds)
.include "flt_sub.spice"
.param {params_str}
.param mc_mm_switch=0
.param mc_pr_switch=0
{pdk_inc}
.temp {c0.temp:g}
.param supply_voltage={c0.vdd:.6g}
.param vcm_tb={task.vcm_ratio * c0.vdd:.6g}
Vdd vdd 0 dc {{supply_voltage}}
Vgnd vss 0 dc 0
Vvcm vcm 0 dc {{vcm_tb}}
Vin vin 0 dc {{vcm_tb}} ac 1
xflt vss vdd vcm vin vout {task.subckt}
Cload vout vcm {task.cload:.6e}
.control
set wr_singlescale
set wr_vecnames
{chr(10).join(ctrl)}
echo PRISM_BATCH_DONE
quit
.endc
.end
"""
    (work / ".spiceinit").write_text("set ngbehavior=hsa\nset num_threads=1\n", encoding="utf-8")
    (work / "flt.cir").write_text(deck_str, encoding="utf-8")
    try:
        r = subprocess.run([ngspice_bin(), "-b", "flt.cir"], cwd=work, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        dt = (time.perf_counter() - t0) / max(len(conds), 1)
        return {c.key: SimOutcome(c.key, "fail:timeout", {}, dt) for c in conds}, 1

    out_txt = r.stdout + r.stderr
    per_sec = (time.perf_counter() - t0) / max(len(conds), 1)
    if r.returncode != 0 or "PRISM_BATCH_DONE" not in out_txt:
        return {c.key: SimOutcome(c.key, "fail:ngspice", {}, per_sec) for c in conds}, 1

    op_tel, op_vec = (parse_bsim4_op_telemetry(out_txt) if extract_op_idx is not None else (None, None))
    dc_m = {}
    for line in out_txt.splitlines():
        if line.startswith("PRISM_FLT_DC_"):
            p = line.split()
            if len(p) >= 3:
                dc_m[p[0].replace("PRISM_FLT_DC_", "")] = (float(p[1]), float(p[2]))

    results: dict[str, SimOutcome] = {}
    for idx, cond in enumerate(conds):
        tag = f"c{idx}"
        vcm = task.vcm_ratio * cond.vdd
        try:
            vo, idd = dc_m[tag]
            ac = _read_wrdata(work / f"flt_{tag}_ac")
            freq, g_db = ac[:, 0], ac[:, 1]
            g_dc = float(g_db[0])
            g_max = float(np.max(g_db))
            peaking = max(0.0, g_max - g_dc)
            # -3 dB cutoff relative to passband DC gain
            target_db = g_dc - 3.0103
            above = g_db >= target_db
            cross = np.nonzero(above[:-1] != above[1:])[0]
            if len(cross) > 0 and above[0]:
                i0 = int(cross[0])
                frac = (g_db[i0] - target_db) / max(abs(g_db[i0] - g_db[i0 + 1]), 1e-9)
                f3db = float(10.0 ** (math.log10(freq[i0]) + frac * (math.log10(freq[i0 + 1]) - math.log10(freq[i0]))))
            else:
                f3db = 0.0
            g_20m = float(np.interp(math.log10(20.0e6), np.log10(freq), g_db))
            atten_20m = g_dc - g_20m
            metrics = {
                "dc_gain_db": g_dc,
                "dc_gain_err_db": abs(g_dc),
                "f3db_lo_hz": f3db,
                "f3db_hi_hz": f3db if f3db > 0 else 1e9,
                "peaking_db": peaking,
                "atten_20m_db": atten_20m,
                "vos_abs_v": abs(vo - vcm),
                "power_w": max(-idd * cond.vdd, 0.0),
            }
            results[cond.key] = SimOutcome(
                cond.key,
                "ok",
                metrics,
                per_sec,
                op_telemetry=op_tel if extract_op_idx == idx else None,
                op_features=op_vec if extract_op_idx == idx else None,
            )
        except Exception as exc:
            results[cond.key] = SimOutcome(cond.key, f"fail:parse:{type(exc).__name__}", {}, per_sec)
    return results, 1


# ---------------------------------------------------------------------------
# Unified Public Entry Points
# ---------------------------------------------------------------------------
def simulate_conditions(
    task: PrismTask,
    x: np.ndarray,
    conditions: list[Condition],
    ledger: ConditionLedger | None = None,
    charge_kind: str = "main",
    deck_kind: str = "active_bin",
    single_deck: bool = True,
    extract_op_nominal: bool = False,
    c_par_ff: float = 0.0,
    export_waveforms: bool = False,
    timeout: float = DEFAULT_TIMEOUT_S,
) -> dict[str, SimOutcome]:
    """Simulate ``conditions`` for candidate ``x`` with exact ConditionLedger accounting.

    When ``single_deck=True``, conditions sharing a BSIM4 process corner execute in one
    batched ``ngspice`` deck; when ``single_deck=False``, each condition spawns its own
    standalone ``ngspice`` process (used for A0 ablation and bit-exactness verification).
    In BOTH modes, ``ledger`` charges exact ``len(conditions)`` condition-units.
    """
    if not conditions:
        return {}
    design = task.decode(x)
    wl_pairs = task.active_wl_pairs_um(design) if deck_kind == "active_bin" else []

    runner_map = {
        "amp": _run_amp_or_ota_proc_group,
        "folded_cascode": _run_amp_or_ota_proc_group,
        "miller_ota": _run_amp_or_ota_proc_group,
        "ldo": _run_ldo_proc_group,
        "bandgap": _run_bandgap_proc_group,
        "comparator": _run_comparator_proc_group,
        "biquad_filter": _run_biquad_proc_group,
    }
    runner = runner_map[task.family]

    if single_deck:
        groups: dict[str, list[Condition]] = defaultdict(list)
        for c in conditions:
            groups[c.proc].append(c)
        batches = list(groups.values())
    else:
        batches = [[c] for c in conditions]

    all_outcomes: dict[str, SimOutcome] = {}
    total_sec = 0.0
    total_inv = 0
    tmp_root = os.environ.get("PRISM_TMPDIR") or ("/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else None)
    for batch in batches:
        op_idx = None
        if extract_op_nominal:
            for bi, bc in enumerate(batch):
                if bc.proc == "tt" and abs(bc.temp - 27.0) < 1e-6 and abs(bc.vdd - task.vdd_nom) < 1e-4:
                    op_idx = bi
                    break
        with tempfile.TemporaryDirectory(prefix="prism_sp_", dir=tmp_root) as tmp:
            with _cpu_slot_guard(ledger):
                t_b0 = time.perf_counter()
                res_map, n_inv = runner(
                    task=task,
                    design=design,
                    conds=batch,
                    work=Path(tmp),
                    deck_kind=deck_kind,
                    wl_pairs=wl_pairs,
                    extract_op_idx=op_idx,
                    c_par_ff=c_par_ff,
                    export_waveforms=export_waveforms,
                    timeout=timeout,
                )
                total_sec += time.perf_counter() - t_b0
            total_inv += n_inv
            all_outcomes.update(res_map)

    if ledger is not None:
        ledger.record(len(conditions), total_sec, kind=charge_kind, invocations=total_inv)
    return all_outcomes


# ---------------------------------------------------------------------------
# Out-of-Loop 100-Trial Pelgrom Local-Mismatch Monte Carlo Engine
# ---------------------------------------------------------------------------
def evaluate_pelgrom_mc(
    task: PrismTask,
    x: np.ndarray,
    n_trials: int = 100,
    seed: int = 2027,
    c_par_ff: float = 0.0,
    timeout: float = 180.0,
) -> dict[str, Any]:
    """Run ``n_trials`` live-SPICE Pelgrom local-mismatch Monte Carlo simulations at nominal PVT.

    Uses SKY130's foundry ``mc_mm_switch=1`` mismatch subcircuits on ``sky130`` tasks and
    BSIM4 Pelgrom ``A_VT / sqrt(W*L*M)`` wrappers on ``ptm45``/``ptm22`` tasks.
    All ``n_trials`` execute inside a single compiled ``ngspice`` ``.control`` loop with ``reset``.
    """
    design = task.decode(x)
    wl_pairs = task.active_wl_pairs_um(design)
    nom_cond = task.grid()[0]
    pdk_inc = _pdk_include_block(task, "tt", "active_bin", wl_pairs)
    nl_txt = inject_lumped_parasitics(task.netlist_text, task.subckt, c_par_ff)
    params_str = " ".join(f"{k}={_fmt_param(v)}" for k, v in design.items())
    tmp_root = os.environ.get("PRISM_TMPDIR") or ("/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else None)

    with _cpu_slot_guard(None):
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="prism_mc_", dir=tmp_root) as tmp:
            work = Path(tmp)
            (work / ".spiceinit").write_text("set ngbehavior=hsa\nset num_threads=1\n", encoding="utf-8")
            (work / "sub.spice").write_text(nl_txt, encoding="utf-8")
            defaults_inc = ""
            if task.defaults_text:
                (work / "defaults.spice").write_text(task.defaults_text, encoding="utf-8")
                defaults_inc = '.include "defaults.spice"'

            if task.family in ("amp", "folded_cascode", "miller_ota"):
                fstart = AC_FSTART if task.family == "amp" else OTA_FSTART
                fstop = AC_FSTOP if task.family == "amp" else OTA_FSTOP
                vcm = task.vcm_ratio * nom_cond.vdd
                spec_map = {s.metric: s.threshold for s in task.specs}
                p_lim = spec_map.get("power_w", 1.0)
                vos_lim = spec_map.get("vos_abs_v", 1.0)
                gain_lim = spec_map.get("gain_db", -1e9)
                need_psn = "psrr_n_db" in spec_map
                loop_lines = []
                for tr in range(n_trials):
                    if tr > 0:
                        loop_lines.append("reset")
                    psn_lines = (
                        [
                            "alter @Vgnd[acmag] = 1",
                            f"ac lin 1 {fstart:g} {fstart:g}",
                            "let p_psn = real(vdb(opout))",
                            f"echo MC_PSN_{tr} $&p_psn",
                            "alter @Vgnd[acmag] = 0",
                        ]
                        if need_psn
                        else []
                    )
                    loop_lines.extend(
                        [
                            "op",
                            "let p_vo = v(opout)",
                            "let p_idd = i(Vsup)",
                            f"echo MC_DC_{tr} $&p_vo $&p_idd",
                            f"if ( (-p_idd * {nom_cond.vdd:.6g}) <= {p_lim * 1.0001:.6e} & abs(p_vo - {vcm:.6g}) <= {vos_lim * 1.0001:.6e} )",
                            f"ac dec 20 {fstart:g} {fstop:g}",
                            "let p_g0 = real(vdb(opout))[0]",
                            f"if ( p_g0 >= {gain_lim - 1e-4:.6g} )",
                            f"wrdata mc_{tr}_dm vdb(opout) vp(opout)",
                            "alter @Vcmac[acmag] = 1",
                            f"ac lin 1 {fstart:g} {fstart:g}",
                            "let p_cm = real(vdb(opout))",
                            f"echo MC_CM_{tr} $&p_cm",
                            "alter @Vcmac[acmag] = 0",
                            "alter @Vin[acmag] = 0",
                            "alter @Vsup[acmag] = 1",
                            f"ac lin 1 {fstart:g} {fstart:g}",
                            "let p_psp = real(vdb(opout))",
                            f"echo MC_PSP_{tr} $&p_psp",
                            "alter @Vsup[acmag] = 0",
                            *psn_lines,
                            "alter @Vin[acmag] = 1",
                            "end",
                            "end",
                        ]
                    )
                mc_deck = f"""* PRISM Pelgrom MC ({task.name}, {n_trials} trials)
.include "sub.spice"
{defaults_inc}
.param {params_str}
.param mc_pr_switch=0
{pdk_inc}
.param mc_mm_switch=1
.options noopalter
.temp 27
.param supply_voltage={nom_cond.vdd:.6g}
.param vcm_tb={vcm:.6g}
.param cload_tb={task.cload:.6g}
Vsup vdd 0 dc {{supply_voltage}} ac 0
Vgnd vss 0 dc 0 ac 0
Vindc opin_dc 0 dc {{vcm_tb}}
Vcmac opin opin_dc dc 0 ac 0
Vin signal_in 0 dc {{vcm_tb}} ac 1
Lfb opout opout_dc 1T
Cin opout_dc signal_in 1T
Xop1 vss vdd opout_dc opin opout {task.subckt}
Cload1 opout 0 {{cload_tb}}
.control
set rndseed = {int(seed + 17)}
set wr_singlescale
set wr_vecnames
{chr(10).join(loop_lines)}
echo PRISM_MC_DONE
quit
.endc
.end
"""
                (work / "mc.cir").write_text(mc_deck, encoding="utf-8")
                proc_mc = subprocess.run([ngspice_bin(), "-b", "mc.cir"], cwd=work, capture_output=True, text=True, timeout=timeout)
                out_mc = proc_mc.stdout + proc_mc.stderr
                if "PRISM_MC_DONE" not in out_mc:
                    return {"yield_pct": 0.0, "n_pass": 0, "n_trials": n_trials, "seconds": time.perf_counter() - t0}
                dc_mc: dict[int, tuple[float, float]] = {}
                cm_mc: dict[int, float] = {}
                psp_mc: dict[int, float] = {}
                psn_mc: dict[int, float] = {}
                for line in out_mc.splitlines():
                    if line.startswith("MC_DC_"):
                        p = line.split()
                        if len(p) >= 3:
                            dc_mc[int(p[0].replace("MC_DC_", ""))] = (float(p[1]), float(p[2]))
                    elif line.startswith("MC_CM_"):
                        p = line.split()
                        if len(p) >= 2:
                            cm_mc[int(p[0].replace("MC_CM_", ""))] = float(p[1])
                    elif line.startswith("MC_PSP_"):
                        p = line.split()
                        if len(p) >= 2:
                            psp_mc[int(p[0].replace("MC_PSP_", ""))] = float(p[1])
                    elif line.startswith("MC_PSN_"):
                        p = line.split()
                        if len(p) >= 2:
                            psn_mc[int(p[0].replace("MC_PSN_", ""))] = float(p[1])
                n_pass = 0
                vos_samples = []
                min_margins = []
                for tr in range(n_trials):
                    try:
                        vo, idd = dc_mc[tr]
                        vos_v = float(vo - vcm)
                        vos_samples.append(abs(vos_v) * 1e3)
                        dm_path = work / f"mc_{tr}_dm"
                        if not dm_path.is_file() or tr not in cm_mc or tr not in psp_mc:
                            min_margins.append(-1.0)
                            continue
                        dm = _read_wrdata(dm_path)
                        ugf_val, pm_val = ugf_and_phase_margin(dm[:, 0], dm[:, 1], dm[:, 2], inverting=True)
                        m_dict = {
                            "gain_db": float(dm[0, 1]),
                            "ugf_hz": ugf_val,
                            "pm_deg": pm_val,
                            "cmrr_db": float(dm[0, 1] - cm_mc[tr]),
                            "psrr_p_db": float(dm[0, 1] - psp_mc[tr]),
                            "psrr_n_db": float(dm[0, 1] - psn_mc[tr]) if need_psn else float(dm[0, 1] - psp_mc[tr]),
                            "power_w": float(max(-idd * nom_cond.vdd, 0.0)),
                            "vos_v": vos_v,
                            "vos_abs_v": abs(vos_v),
                        }
                        g = task.margins(m_dict)
                        min_margins.append(float(np.min(g)))
                        if bool(np.all(g >= 0.0)):
                            n_pass += 1
                    except Exception:
                        min_margins.append(-50.0)
                return {
                    "yield_pct": round(100.0 * n_pass / max(n_trials, 1), 2),
                    "n_pass": n_pass,
                    "n_trials": n_trials,
                    "vos_mean_mv": round(float(np.mean(vos_samples)), 3) if vos_samples else None,
                    "vos_std_mv": round(float(np.std(vos_samples)), 3) if vos_samples else None,
                    "worst_margin_p05": round(float(np.percentile(min_margins, 5)), 4) if min_margins else -50.0,
                    "seconds": round(time.perf_counter() - t0, 3),
                }

            return _evaluate_pelgrom_mc_generic(task, design, wl_pairs, nom_cond, pdk_inc, nl_txt, n_trials, seed, timeout, t0)


def _evaluate_pelgrom_mc_generic(
    task: PrismTask,
    design: dict[str, float | int],
    wl_pairs: list[tuple[float, float]],
    nom_cond: Condition,
    pdk_inc: str,
    nl_txt: str,
    n_trials: int,
    seed: int,
    timeout: float,
    t0: float,
) -> dict[str, Any]:
    """Single-deck Pelgrom MC for LDO, Bandgap, Comparator, and Active-RC Biquad."""
    params_str = " ".join(f"{k}={_fmt_param(v)}" for k, v in design.items())
    tmp_root = os.environ.get("PRISM_TMPDIR") or ("/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else None)
    with tempfile.TemporaryDirectory(prefix="prism_mcg_", dir=tmp_root) as tmp:
        work = Path(tmp)
        (work / ".spiceinit").write_text("set ngbehavior=hsa\nset num_threads=1\n", encoding="utf-8")
        (work / "sub.spice").write_text(nl_txt, encoding="utf-8")

        if task.family == "comparator":
            is_22 = task.pdk == "ptm22"
            t_per = 2.0e-9 if is_22 else 4.0e-9
            t_half = 0.5 * t_per
            t_rf = 25e-12 if is_22 else 40e-12
            dv_in = 6.0e-3 if is_22 else 5.0e-3
            t_step, t_stop = t_per / 150.0, 2.0 * t_per
            t_clk1_edge = t_half + 0.5 * t_rf
            vcm = task.vcm_ratio * nom_cond.vdd
            loop_lines = []
            for tr in range(n_trials):
                if tr > 0:
                    loop_lines.append("reset")
                loop_lines.extend(
                    [
                        f"tran {t_step:.4e} {t_stop:.4e}",
                        "let vdiff = v(outp) - v(outn)",
                        f"meas tran vd1 FIND vdiff AT={0.96*t_per:.6e}",
                        f"meas tran vd2 FIND vdiff AT={1.96*t_per:.6e}",
                        f"meas tran vrp FIND v(outp) AT={1.46*t_per:.6e}",
                        f"meas tran vrn FIND v(outn) AT={1.46*t_per:.6e}",
                        f"let v_thresh = {0.5 * nom_cond.vdd:.6g}",
                        "let tcross1 = -1",
                        f"meas tran tcross1 WHEN vdiff=v_thresh RISE=1 FROM={t_half:.6e} TO={t_per:.6e}",
                        "let i_pos = -i(Vdd)",
                        f"meas tran q_tot INTEG i_pos FROM=0 TO={t_stop:.6e}",
                        f"echo MC_CMP_{tr} $&vd1 $&vd2 $&vrp $&vrn $&tcross1 $&q_tot",
                    ]
                )
            deck = f"""* PRISM Pelgrom MC Comparator ({n_trials} trials)
.include "sub.spice"
.param {params_str}
.param mc_pr_switch=0
{pdk_inc}
.param mc_mm_switch=1
.temp 27
.param supply_voltage={nom_cond.vdd:.6g}
.param vcm_tb={vcm:.6g}
Vdd vdd 0 dc {{supply_voltage}}
Vgnd vss 0 dc 0
Vclk clk 0 pulse(0 {{supply_voltage}} {t_half:.6e} {t_rf:.6e} {t_rf:.6e} {t_half - t_rf:.6e} {t_per:.6e})
Vinp vinp 0 pwl(0 {{vcm_tb + {0.5*dv_in:.6e}}} {1.25*t_per:.6e} {{vcm_tb + {0.5*dv_in:.6e}}} {1.26*t_per:.6e} {{vcm_tb - {0.5*dv_in:.6e}}} {t_stop:.6e} {{vcm_tb - {0.5*dv_in:.6e}}})
Vinn vinn 0 pwl(0 {{vcm_tb - {0.5*dv_in:.6e}}} {1.25*t_per:.6e} {{vcm_tb - {0.5*dv_in:.6e}}} {1.26*t_per:.6e} {{vcm_tb + {0.5*dv_in:.6e}}} {t_stop:.6e} {{vcm_tb + {0.5*dv_in:.6e}}})
xcmp vss vdd clk vinp vinn outp outn {task.subckt}
Clp outp 0 {task.cload:.6e}
Cln outn 0 {task.cload:.6e}
.control
set rndseed = {int(seed + 31)}
{chr(10).join(loop_lines)}
echo PRISM_MC_DONE
quit
.endc
.end
"""
            (work / "mc.cir").write_text(deck, encoding="utf-8")
            r = subprocess.run([ngspice_bin(), "-b", "mc.cir"], cwd=work, capture_output=True, text=True, timeout=timeout)
            out = r.stdout + r.stderr
            n_pass = 0
            delay_ps_samples: list[float] = []
            min_margins: list[float] = []
            for line in out.splitlines():
                if line.startswith("MC_CMP_"):
                    p = line.split()
                    if len(p) >= 7:
                        try:
                            vd1, vd2, vrp, vrn = float(p[1]), float(p[2]), float(p[3]), float(p[4])
                            try:
                                tc_v = float(p[5])
                                delay_s = max(1e-12, tc_v - t_clk1_edge) if tc_v >= t_half else t_half
                            except ValueError:
                                delay_s = t_half
                            energy_j = max(0.0, 0.5 * float(p[6]) * nom_cond.vdd)
                            reset_err = max(abs(nom_cond.vdd - vrp), abs(nom_cond.vdd - vrn)) / nom_cond.vdd
                            m_d = {
                                "swing_pos_ratio": vd1 / nom_cond.vdd,
                                "swing_neg_ratio": -vd2 / nom_cond.vdd,
                                "reset_err_ratio": reset_err,
                                "delay_s": delay_s,
                                "energy_j": energy_j,
                            }
                            g = task.margins(m_d)
                            delay_ps_samples.append(delay_s * 1e12)
                            min_margins.append(float(np.min(g)))
                            if bool(np.all(g >= 0.0)):
                                n_pass += 1
                        except Exception:
                            min_margins.append(-50.0)
            return {
                "yield_pct": round(100.0 * n_pass / max(n_trials, 1), 2),
                "n_pass": n_pass,
                "n_trials": n_trials,
                "delay_std_ps": round(float(np.std(delay_ps_samples)), 3) if delay_ps_samples else None,
                "worst_margin_p05": round(float(np.percentile(min_margins, 5)), 4) if min_margins else -50.0,
                "seconds": round(time.perf_counter() - t0, 3),
            }

        if task.family == "bandgap":
            v_lo, v_hi = 0.92 * task.vdd_nom, 1.08 * task.vdd_nom
            v_span = 0.16 * task.vdd_nom
            loop_lines = []
            for tr in range(n_trials):
                if tr > 0:
                    loop_lines.append("reset")
                loop_lines.extend(
                    [
                        "op",
                        "let p_vref = v(vref)",
                        "let p_idd = i(Vdd)",
                        "let p_vbal = abs(v(xbg.va) - v(xbg.vb))",
                        "dc temp -40 125 25",
                        "let p_vmin = vecmin(v(vref))",
                        "let p_vmax = vecmax(v(vref))",
                        f"dc Vdd {v_lo:.4g} {v_hi:.4g} {(v_hi - v_lo)/2.0:.4g}",
                        "let p_lmin = vecmin(v(vref))",
                        "let p_lmax = vecmax(v(vref))",
                        "alter @Vdd[acmag] = 1",
                        "ac dec 5 100 10k",
                        "meas ac p_psrr1k FIND vdb(vref) AT=1k",
                        "alter @Vdd[acmag] = 0",
                        f"echo MC_BG_{tr} $&p_vref $&p_idd $&p_vbal $&p_vmin $&p_vmax $&p_lmin $&p_lmax $&p_psrr1k",
                    ]
                )
            deck = f"""* PRISM Pelgrom MC Bandgap ({n_trials} trials)
.include "sub.spice"
.param {params_str}
.param mc_pr_switch=0
{pdk_inc}
.param mc_mm_switch=1
.temp 27
.param supply_voltage={nom_cond.vdd:.6g}
Vdd vdd 0 dc {{supply_voltage}} ac 0
Vgnd vss 0 dc 0
xbg vss vdd vref {task.subckt}
.control
set rndseed = {int(seed + 43)}
{chr(10).join(loop_lines)}
echo PRISM_MC_DONE
quit
.endc
.end
"""
            (work / "mc.cir").write_text(deck, encoding="utf-8")
            r = subprocess.run([ngspice_bin(), "-b", "mc.cir"], cwd=work, capture_output=True, text=True, timeout=timeout)
            out = r.stdout + r.stderr
            n_pass = 0
            for line in out.splitlines():
                if line.startswith("MC_BG_"):
                    p = line.split()
                    if len(p) >= 9:
                        try:
                            vref_dc, idd, vbal = float(p[1]), float(p[2]), float(p[3])
                            vmin, vmax, lmin, lmax, psrr = float(p[4]), float(p[5]), float(p[6]), float(p[7]), float(p[8])
                            vavg = max(0.5 * (vmin + vmax), 0.1)
                            m_d = {
                                "vref_err_v": abs(vref_dc - 1.00),
                                "tc_ppm_c": (vmax - vmin) / (vavg * 165.0) * 1e6,
                                "line_reg_mv_v": ((lmax - lmin) * 1e3) / v_span,
                                "psrr_1k_db": -psrr,
                                "loop_bal_v": vbal,
                                "power_w": max(-idd * nom_cond.vdd, 0.0),
                            }
                            if bool(np.all(task.margins(m_d) >= 0.0)):
                                n_pass += 1
                        except Exception:
                            pass
            return {
                "yield_pct": round(100.0 * n_pass / max(n_trials, 1), 2),
                "n_pass": n_pass,
                "n_trials": n_trials,
                "seconds": round(time.perf_counter() - t0, 3),
            }

        if task.family == "biquad_filter":
            vcm = task.vcm_ratio * nom_cond.vdd
            loop_lines = []
            for tr in range(n_trials):
                if tr > 0:
                    loop_lines.append("reset")
                loop_lines.extend(
                    [
                        "op",
                        "let p_vo = v(vout)",
                        "let p_idd = i(Vdd)",
                        f"echo MC_FLT_DC_{tr} $&p_vo $&p_idd",
                        "ac dec 30 1k 100Meg",
                        f"wrdata mc_flt_{tr} vdb(vout)",
                    ]
                )
            deck = f"""* PRISM Pelgrom MC Biquad ({n_trials} trials)
.include "sub.spice"
.param {params_str}
.param mc_pr_switch=0
{pdk_inc}
.param mc_mm_switch=1
.temp 27
.param supply_voltage={nom_cond.vdd:.6g}
.param vcm_tb={vcm:.6g}
Vdd vdd 0 dc {{supply_voltage}}
Vgnd vss 0 dc 0
Vvcm vcm 0 dc {{vcm_tb}}
Vin vin 0 dc {{vcm_tb}} ac 1
xflt vss vdd vcm vin vout {task.subckt}
Cload vout vcm {task.cload:.6e}
.control
set rndseed = {int(seed + 59)}
set wr_singlescale
set wr_vecnames
{chr(10).join(loop_lines)}
echo PRISM_MC_DONE
quit
.endc
.end
"""
            (work / "mc.cir").write_text(deck, encoding="utf-8")
            r = subprocess.run([ngspice_bin(), "-b", "mc.cir"], cwd=work, capture_output=True, text=True, timeout=timeout)
            out = r.stdout + r.stderr
            dc_map = {}
            for line in out.splitlines():
                if line.startswith("MC_FLT_DC_"):
                    p = line.split()
                    if len(p) >= 3:
                        dc_map[int(p[0].replace("MC_FLT_DC_", ""))] = (float(p[1]), float(p[2]))
            n_pass = 0
            for tr in range(n_trials):
                try:
                    vo, idd = dc_map[tr]
                    ac = _read_wrdata(work / f"mc_flt_{tr}")
                    freq, g_db = ac[:, 0], ac[:, 1]
                    g_dc = float(g_db[0])
                    peaking = max(0.0, float(np.max(g_db)) - g_dc)
                    target_db = g_dc - 3.0103
                    above = g_db >= target_db
                    cross = np.nonzero(above[:-1] != above[1:])[0]
                    if len(cross) > 0 and above[0]:
                        i0 = int(cross[0])
                        frac = (g_db[i0] - target_db) / max(abs(g_db[i0] - g_db[i0 + 1]), 1e-9)
                        f3db = float(10.0 ** (math.log10(freq[i0]) + frac * (math.log10(freq[i0 + 1]) - math.log10(freq[i0]))))
                    else:
                        f3db = 0.0
                    atten_20m = g_dc - float(np.interp(math.log10(20.0e6), np.log10(freq), g_db))
                    m_d = {
                        "dc_gain_err_db": abs(g_dc),
                        "f3db_lo_hz": f3db,
                        "f3db_hi_hz": f3db if f3db > 0 else 1e9,
                        "peaking_db": peaking,
                        "atten_20m_db": atten_20m,
                        "vos_abs_v": abs(vo - vcm),
                        "power_w": max(-idd * nom_cond.vdd, 0.0),
                    }
                    if bool(np.all(task.margins(m_d) >= 0.0)):
                        n_pass += 1
                except Exception:
                    pass
            return {
                "yield_pct": round(100.0 * n_pass / max(n_trials, 1), 2),
                "n_pass": n_pass,
                "n_trials": n_trials,
                "seconds": round(time.perf_counter() - t0, 3),
            }

        # LDO Pelgrom MC (AC/DC + transient load step)
        imax, imin, vout_nom = 8e-3, 1e-3, 1.6
        ac_loop, tr_loop = [], []
        for tr in range(n_trials):
            if tr > 0:
                ac_loop.append("reset")
                tr_loop.append("reset")
            ac_loop.extend(
                [
                    "op",
                    "let p_vo = v(vout_cl)",
                    "let p_idd = i(Vcl)",
                    f"echo MC_LDO_MAX_{tr} $&p_vo $&p_idd",
                    f"alter Iload2 dc={imin:g}",
                    "op",
                    "let p_vo = v(vout_cl)",
                    f"echo MC_LDO_MIN_{tr} $&p_vo",
                    f"alter Iload2 dc={imax:g}",
                    "alter @Vcl[acmag] = 1",
                    "ac dec 20 0.1 1e9",
                    f"wrdata mc_ldo_{tr}_max vdb(vout_lg) vp(vout_lg) vdb(vout_cl)",
                    f"alter Iload1 dc={imin:g}",
                    f"alter Iload2 dc={imin:g}",
                    "ac dec 20 0.1 1e9",
                    f"wrdata mc_ldo_{tr}_min vdb(vout_lg) vp(vout_lg) vdb(vout_cl)",
                    f"alter Iload1 dc={imax:g}",
                    f"alter Iload2 dc={imax:g}",
                    "alter @Vcl[acmag] = 0",
                ]
            )
            tr_loop.extend(
                [
                    "tran 80n 20u",
                    "meas tran p_vmin MIN v(vout) from=0 to=10u",
                    "meas tran p_vmax MAX v(vout) from=9u to=20u",
                    f"echo MC_LDO_TR_{tr} $&p_vmin $&p_vmax",
                ]
            )
        hdr = f""".include "sub.spice"
.param {params_str}
.param mc_pr_switch=0
{pdk_inc}
.param mc_mm_switch=1
.temp 27
.param supply_voltage={nom_cond.vdd:.6g}
.param vref_tb=0.4
Vindc vref_in 0 dc {{vref_tb}}
"""
        (work / "mc_ac.cir").write_text(
            hdr
            + f"""Vlg vdd_lg 0 dc {{supply_voltage}} ac 0
Vin signal_in 0 dc {{vref_tb}} ac 1
x1 0 vdd_lg vref_in vout_lg vfb_lg vinp_lg ib_lg {task.subckt}
Ib1 ib_lg 0 dc {{current_0_bias}}
Lfb vinp_lg vfb_lg 1T
Cfb vinp_lg signal_in 1T
XCL1 vout_lg 0 sky130_fd_pr__cap_mim_m3_1 W=30 L=30 MF={{M_CL}} m={{M_CL}}
Iload1 vout_lg 0 dc {imax:g}
Vcl vdd_cl 0 dc {{supply_voltage}} ac 0
x2 0 vdd_cl vref_in vout_cl vfb_cl vfb_cl ib_cl {task.subckt}
Ib2 ib_cl 0 dc {{current_0_bias}}
XCL2 vout_cl 0 sky130_fd_pr__cap_mim_m3_1 W=30 L=30 MF={{M_CL}} m={{M_CL}}
Iload2 vout_cl 0 dc {imax:g}
.control
set rndseed = {int(seed + 71)}
set wr_singlescale
set wr_vecnames
{chr(10).join(ac_loop)}
echo PRISM_MC_DONE
quit
.endc
.end
""",
            encoding="utf-8",
        )
        (work / "mc_tr.cir").write_text(
            hdr
            + f"""Vcl vdd_cl 0 dc {{supply_voltage}}
x1 0 vdd_cl vref_in vout vfb vfb ib {task.subckt}
Ib1 ib 0 dc {{current_0_bias}}
XCL vout 0 sky130_fd_pr__cap_mim_m3_1 W=30 L=30 MF={{M_CL}} m={{M_CL}}
Iload1 vout 0 pulse(1m 8m 1u 100n 100n 8u 20u)
.control
set rndseed = {int(seed + 71)}
{chr(10).join(tr_loop)}
echo PRISM_MC_DONE
quit
.endc
.end
""",
            encoding="utf-8",
        )
        r_ac = subprocess.run([ngspice_bin(), "-b", "mc_ac.cir"], cwd=work, capture_output=True, text=True, timeout=timeout)
        r_tr = subprocess.run([ngspice_bin(), "-b", "mc_tr.cir"], cwd=work, capture_output=True, text=True, timeout=timeout)
        out_ac, out_tr = r_ac.stdout + r_ac.stderr, r_tr.stdout + r_tr.stderr
        mx_m, mn_m, tr_m = {}, {}, {}
        for line in out_ac.splitlines():
            p = line.split()
            if len(p) >= 3 and p[0].startswith("MC_LDO_MAX_"):
                mx_m[int(p[0].replace("MC_LDO_MAX_", ""))] = (float(p[1]), float(p[2]))
            elif len(p) >= 2 and p[0].startswith("MC_LDO_MIN_"):
                mn_m[int(p[0].replace("MC_LDO_MIN_", ""))] = float(p[1])
        for line in out_tr.splitlines():
            p = line.split()
            if len(p) >= 3 and p[0].startswith("MC_LDO_TR_"):
                try:
                    tr_m[int(p[0].replace("MC_LDO_TR_", ""))] = (float(p[1]), float(p[2]))
                except ValueError:
                    pass
        n_pass = 0
        for tr in range(n_trials):
            try:
                vo_max, idd_max = mx_m[tr]
                vo_min = mn_m[tr]
                vmin, vmax = tr_m[tr]
                ac_max = _read_wrdata(work / f"mc_ldo_{tr}_max")
                ac_min = _read_wrdata(work / f"mc_ldo_{tr}_min")
                gbw_max, pm_max = ugf_and_phase_margin(ac_max[:, 0], ac_max[:, 1], ac_max[:, 2])
                gbw_min, pm_min = ugf_and_phase_margin(ac_min[:, 0], ac_min[:, 1], ac_min[:, 2])
                m_d = {
                    "vos_max_v": abs(vo_max - vout_nom),
                    "vos_min_v": abs(vo_min - vout_nom),
                    "ldr": abs(vo_min - vo_max) / max(abs(0.5 * (vo_min + vo_max)), 1e-6),
                    "power_q_w": max((-idd_max - imax) * nom_cond.vdd, 0.0),
                    "undershoot_v": max(0.0, vout_nom - vmin),
                    "overshoot_v": max(0.0, vmax - vout_nom),
                    "gbw_max_hz": gbw_max,
                    "pm_max_deg": pm_max,
                    "psrr_max_db": float(ac_max[0, 3]),
                    "gbw_min_hz": gbw_min,
                    "pm_min_deg": pm_min,
                    "psrr_min_db": float(ac_min[0, 3]),
                }
                if bool(np.all(task.margins(m_d) >= 0.0)):
                    n_pass += 1
            except Exception:
                pass
        return {
            "yield_pct": round(100.0 * n_pass / max(n_trials, 1), 2),
            "n_pass": n_pass,
            "n_trials": n_trials,
            "seconds": round(time.perf_counter() - t0, 3),
        }
