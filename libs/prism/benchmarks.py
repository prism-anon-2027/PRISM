"""PRISM 18-Task Live-SPICE Benchmark Suite & Automated Netlist Symmetry Extractor.

Organises 18 transistor-level BSIM4 sizing tasks across 3 complementary suites:
- **Suite A (Multi-Stage SKY130 Amplifiers, 9 tasks, K=45 PVT corners)**:
  AnalogGym topologies with 22--33 variables and 7 AC/DC specifications across
  5 process corners x 3 VDD scales x 3 temperatures (-40, 27, 125 C):
  * Development split (3): ``smc``, ``nmcnr``, ``nmcf``
  * Held-out split (6): ``affc2``, ``acbc``, ``pfc``, ``dfcfc1``, ``dfcfc2``, ``cfcc``
- **Suite B (Heterogeneous SKY130 Mixed-Signal & Power Management, 6 tasks, K=45 PVT corners)**:
  * ``ldo``: Low-Dropout Regulator (load-step transient + loop gain/PM + PSRR, d=21)
  * ``bandgap``: Op-Amp-Regulated CMOS Bandgap Reference (temp drift, PSRR, line reg, d=22)
  * ``folded_cascode``: Wide-Swing PMOS-Input Folded-Cascode OTA (individual devices, d=26)
  * ``miller_ota``: Nulling-Resistor Two-Stage Miller OTA (individual devices, d=22)
  * ``comparator``: Clocked StrongARM Dynamic Latch Comparator (transient delay/swing/energy, d=20)
  * ``biquad_filter``: Dual-OTA MFB Continuous-Time Active-RC Biquad Filter (passband/cutoff/Q/stopband, d=22)
- **Suite C (Cross-PDK Zero-LUT CMOS Scaling, 3 tasks, K=45 PVT corners)**:
  * ``fc_ptm45``: Folded-Cascode OTA on ASU PTM 45nm BSIM4 (VDD=1.1V, d=26)
  * ``miller_ptm45``: Two-Stage Miller OTA on ASU PTM 45nm BSIM4 (VDD=1.1V, d=22)
  * ``comp_ptm22``: StrongARM Dynamic Comparator on ASU PTM 22nm LP BSIM4 (VDD=1.10V, d=20)

Also implements ``extract_symmetry_orbits``: deterministic SPICE netlist graph parsing
that discovers matched differential pairs, current mirrors, cascode pairs, and latch
regeneration pairs directly from device terminal connectivity and emits the exact
idempotent symmetry projector ``Pi_O in R^{d x d}``.
"""

from __future__ import annotations

import os
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
ANALOGGYM_BUNDLED = REPO_ROOT / "templates" / "netlist" / "analoggym"
PVTGATE_SPEC_FILE = REPO_ROOT / "configs" / "pvtgate" / "specs.yaml"


@dataclass(frozen=True)
class Condition:
    """Single PVT operating condition."""

    proc: str
    vdd: float
    temp: float
    vdd_nom: float = 1.8

    @property
    def key(self) -> str:
        return f"{self.proc}_v{self.vdd:.3f}_t{int(round(self.temp))}"

    def features(self) -> np.ndarray:
        proc_map = {
            "tt": (0.0, 0.0),
            "ff": (1.0, 1.0),
            "ss": (-1.0, -1.0),
            "sf": (-1.0, 1.0),
            "fs": (1.0, -1.0),
        }
        pn, pp = proc_map.get(self.proc, (0.0, 0.0))
        return np.array(
            [
                pn,
                pp,
                (self.vdd - self.vdd_nom) / (0.1 * self.vdd_nom),
                (self.temp - 27.0) / 85.0,
            ],
            dtype=float,
        )


def build_pvt_grid(
    vdd_nom: float,
    procs: tuple[str, ...] = ("tt", "ff", "ss", "sf", "fs"),
    vdd_scales: tuple[float, ...] = (0.9, 1.0, 1.1),
    temps: tuple[float, ...] = (-40.0, 27.0, 125.0),
) -> list[Condition]:
    """Return PVT condition list with nominal ``(tt, 1.0*VDD, 27C)`` strictly at index 0."""
    nom = Condition("tt", round(vdd_nom, 6), 27.0, vdd_nom=vdd_nom)
    out = [nom]
    for p in procs:
        for vs in vdd_scales:
            for t in temps:
                c = Condition(p, round(vdd_nom * vs, 6), float(t), vdd_nom=vdd_nom)
                if c.proc == "tt" and abs(vs - 1.0) < 1e-9 and abs(t - 27.0) < 1e-9:
                    continue
                out.append(c)
    return out


def subsample_pvt_grid(full_grid: list[Condition], k_target: int) -> list[Condition]:
    """Deterministic nested K-condition sub-grids for K in {9, 15, 27, 45}."""
    if k_target >= len(full_grid):
        return list(full_grid)
    if k_target == 9:
        # Nominal + 4 extreme corners at low/high VDD & T + sf/fs at nominal/extreme
        keep_procs = {
            ("tt", 0),
            ("ss", -1), ("ss", 1),
            ("ff", -1), ("ff", 1),
            ("sf", -1), ("sf", 1),
            ("fs", -1), ("fs", 1),
        }
        selected = [full_grid[0]]
        for c in full_grid[1:]:
            v_rel = -1 if c.vdd < c.vdd_nom - 1e-4 else (1 if c.vdd > c.vdd_nom + 1e-4 else 0)
            t_rel = -1 if c.temp < 0 else (1 if c.temp > 80 else 0)
            if v_rel == t_rel and (c.proc, v_rel) in keep_procs and len(selected) < 9:
                selected.append(c)
        for c in full_grid[1:]:
            if len(selected) >= 9:
                break
            if c not in selected:
                selected.append(c)
        return selected[:9]
    if k_target == 15:
        # 5 procs x 3 diagonal (VDD, Temp) combos
        selected = [full_grid[0]]
        for c in full_grid[1:]:
            v_idx = 0 if c.vdd < c.vdd_nom - 1e-4 else (2 if c.vdd > c.vdd_nom + 1e-4 else 1)
            t_idx = 0 if c.temp < 0 else (2 if c.temp > 80 else 1)
            if (v_idx, t_idx) in {(0, 0), (1, 1), (2, 2)} and c not in selected:
                selected.append(c)
        return selected[:15]
    if k_target == 27:
        # {tt, ss, ff} x all 9 (VDD, Temp)
        selected = [full_grid[0]] + [c for c in full_grid[1:] if c.proc in {"tt", "ss", "ff"}]
        return selected[:27]
    # Generic stride fallback
    idx = np.linspace(0, len(full_grid) - 1, k_target, dtype=int)
    return [full_grid[int(i)] for i in idx]


@dataclass(frozen=True)
class DesignVar:
    """Bounded continuous or integer physical design parameter."""

    name: str
    lo: float
    hi: float
    log: bool = True
    integer: bool = False
    kind: str = "W"  # W | L | M | I | R | C | N
    role: str = ""

    def decode(self, x: float) -> float | int:
        x = float(np.clip(x, 0.0, 1.0))
        if self.log:
            val = float(np.exp(np.log(self.lo) + x * (np.log(self.hi) - np.log(self.lo))))
        else:
            val = self.lo + x * (self.hi - self.lo)
        if self.integer:
            return int(np.clip(round(val), self.lo, self.hi))
        return float(val)

    def encode(self, val: float) -> float:
        val = float(np.clip(val, self.lo, self.hi))
        if self.log:
            return float((np.log(val) - np.log(self.lo)) / (np.log(self.hi) - np.log(self.lo)))
        return float((val - self.lo) / (self.hi - self.lo))


@dataclass(frozen=True)
class SpecTarget:
    """Normalized circuit specification."""

    metric: str
    direction: str  # "ge" or "le"
    threshold: float
    scale: float
    unit: str = ""

    def margin(self, value: float | None) -> float:
        if value is None or not np.isfinite(value):
            return -50.0
        sign = 1.0 if self.direction == "ge" else -1.0
        return float(np.clip(sign * (float(value) - self.threshold) / self.scale, -50.0, 50.0))


@dataclass
class PrismTask:
    """Complete live-SPICE circuit sizing benchmark contract."""

    name: str
    suite: str  # "suite_a" | "suite_b" | "suite_c"
    split: str  # "dev" | "heldout"
    family: str  # "amp" | "ldo" | "bandgap" | "folded_cascode" | "miller_ota" | "comparator" | "biquad_filter"
    pdk: str  # "sky130" | "ptm45" | "ptm22"
    subckt: str
    netlist_text: str
    defaults_text: str
    variables: tuple[DesignVar, ...]
    specs: tuple[SpecTarget, ...]
    objective: str
    objective_scale: float
    vdd_nom: float = 1.8
    vdd_scales: tuple[float, ...] = (0.9, 1.0, 1.1)
    temps: tuple[float, ...] = (-40.0, 27.0, 125.0)
    cload: float = 100e-12
    vcm_ratio: float = 0.25
    topology_summary: str = ""
    symmetry_orbits: tuple[tuple[int, ...], ...] = field(default_factory=tuple)

    @property
    def dim(self) -> int:
        return len(self.variables)

    @property
    def metric_names(self) -> tuple[str, ...]:
        return tuple(s.metric for s in self.specs)

    def grid(self, k_sub: int | None = None) -> list[Condition]:
        g = build_pvt_grid(self.vdd_nom, vdd_scales=self.vdd_scales, temps=self.temps)
        return subsample_pvt_grid(g, k_sub) if k_sub is not None else g

    def decode(self, x: np.ndarray) -> dict[str, float | int]:
        return {v.name: v.decode(xi) for v, xi in zip(self.variables, np.asarray(x, float))}

    def encode(self, params: dict[str, float]) -> np.ndarray:
        return np.array([v.encode(params[v.name]) for v in self.variables], dtype=float)

    def margins(self, metrics: dict[str, float]) -> np.ndarray:
        return np.array([s.margin(metrics.get(s.metric)) for s in self.specs], dtype=float)

    def objective_value(self, metrics: dict[str, float]) -> float:
        v = metrics.get(self.objective, np.inf)
        return float(v) if (v is not None and np.isfinite(v)) else np.inf

    def active_wl_pairs_um(self, decoded: dict[str, float | int]) -> list[tuple[float, float]]:
        """Extract exact per-MOSFET ``(W_um, L_um)`` pairs for bit-exact active-bin compilation."""
        if not hasattr(self, "_cached_mos_wl_specs"):
            defs: dict[str, float] = {}
            for m_def in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", self.defaults_text):
                defs[m_def.group(1)] = float(m_def.group(2))
            specs_list: list[tuple[tuple[str | None, float], tuple[str | None, float]]] = []
            tok_re = re.compile(
                r"^['\{\"]?(?:(\d+(?:\.\d+)?)\*([A-Za-z_][A-Za-z0-9_.]*)|([A-Za-z0-9_.]+)(?:\*(\d+(?:\.\d+)?))?)['\}\"]?$"
            )

            def _parse_tok(raw_tok: str) -> tuple[str | None, float] | None:
                mt = tok_re.match(raw_tok.strip())
                if not mt:
                    return None
                pre_m, pre_v, post_b, post_m = mt.groups()
                if pre_v is not None:
                    return (pre_v, float(pre_m))
                mult = float(post_m) if post_m is not None else 1.0
                try:
                    return (None, float(post_b) * mult)
                except ValueError:
                    return (post_b, mult)

            for raw_line in self.netlist_text.splitlines():
                s = raw_line.strip()
                if not s or s.startswith("*") or s.startswith("."):
                    continue
                if s.lower().startswith(("xm", "m")):
                    w_m = re.search(r"\bw\s*=\s*([^\s]+)", s, flags=re.I)
                    l_m = re.search(r"\bl\s*=\s*([^\s]+)", s, flags=re.I)
                    if w_m and l_m:
                        pw = _parse_tok(w_m.group(1))
                        pl = _parse_tok(l_m.group(1))
                        if pw is not None and pl is not None:
                            specs_list.append((pw, pl))
            object.__setattr__(self, "_cached_mos_wl_specs", (defs, tuple(specs_list)))

        defs_map, mos_specs = getattr(self, "_cached_mos_wl_specs")
        pairs: set[tuple[float, float]] = set()
        for (w_var, w_mul), (l_var, l_mul) in mos_specs:
            w_v = (float(decoded.get(w_var, defs_map.get(w_var, 1.0))) * w_mul) if w_var is not None else w_mul
            l_v = (float(decoded.get(l_var, defs_map.get(l_var, 1.0))) * l_mul) if l_var is not None else l_mul
            pairs.add((w_v, l_v))
        if self.family == "ldo":
            pairs.add((30.0, 30.0))
        return sorted(pairs)

    def symmetry_projector(self) -> np.ndarray:
        """Return idempotent symmetric group-averaging matrix ``Pi_O in R^{d x d}``."""
        d = self.dim
        pi = np.eye(d, dtype=float)
        for orb in self.symmetry_orbits:
            if len(orb) > 1:
                idx = list(orb)
                block = np.full((len(idx), len(idx)), 1.0 / len(idx), dtype=float)
                pi[np.ix_(idx, idx)] = block
        return pi

    @property
    def orbit_dim(self) -> int:
        """Effective symmetry-invariant ambient dimension ``rank(Pi_O)``."""
        covered = sum(len(o) - 1 for o in self.symmetry_orbits if len(o) > 1)
        return self.dim - covered


# ---------------------------------------------------------------------------
# Automated SPICE Netlist Structural Symmetry-Orbit Extractor
# ---------------------------------------------------------------------------
_NETLIST_MOS_LINE_RE = re.compile(
    r"^\s*([xm]\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(.*)$",
    re.IGNORECASE,
)
_PARAM_REF_RE = re.compile(r"\b([wl]|m|mult)\s*=\s*['\{]?([A-Za-z_][A-Za-z0-9_]*)", re.IGNORECASE)
_PASSIVE_LINE_RE = re.compile(
    r"^\s*([rc]\S+)\s+(\S+)\s+(\S+)\s+['\{]?([A-Za-z_][A-Za-z0-9_]*)['\}]?",
    re.IGNORECASE,
)


def extract_symmetry_orbits(
    netlist_text: str,
    variables: tuple[DesignVar, ...],
) -> tuple[tuple[int, ...], ...]:
    """Deterministically discover matched device parameter orbits from SPICE netlist connectivity.

    Two parameters ``(v_i, v_j)`` with identical kind and bounds belong to the same
    structural symmetry orbit when their SPICE MOSFET instances share:
    1. Identical model type (NFET vs PFET), identical bulk rail, and shared source node
       with distinct symmetrical gates/drains (differential pair / cross-coupled latch pair
       / symmetrical reset pair); OR
    2. Shared gate bias node and shared source rail (matched current mirror / folding
       current source / cascode pair).
    """
    var_index = {v.name: idx for idx, v in enumerate(variables)}
    supply_rails = {"0", "gnd", "gnda", "vss", "vdd", "vdda", "vdd_cl", "vdd_lg"}

    # Parse MOSFET instances -> (inst_name, drain, gate, source, bulk, model, {kind: var_name})
    mos_records = []
    node_degree: dict[str, int] = defaultdict(int)
    for raw_line in netlist_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("*") or line.startswith("."):
            continue
        m = _NETLIST_MOS_LINE_RE.match(line)
        if m:
            inst, d, g, s, b, model, rest = m.groups()
            pmap: dict[str, str] = {}
            for pm in _PARAM_REF_RE.finditer(rest):
                k_raw, v_name = pm.group(1).upper(), pm.group(2)
                k = "M" if k_raw == "MULT" else k_raw
                if v_name in var_index:
                    pmap[k] = v_name
            if pmap:
                mos_records.append((inst.lower(), d.lower(), g.lower(), s.lower(), b.lower(), model.lower(), pmap))
                for nd in (d.lower(), g.lower(), s.lower()):
                    node_degree[nd] += 1

    # Union-Find over variable indices
    parent = list(range(len(variables)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    def _compatible(i1: int, i2: int) -> bool:
        v1, v2 = variables[i1], variables[i2]
        return (
            v1.kind == v2.kind
            and v1.integer == v2.integer
            and abs(v1.lo - v2.lo) <= 1e-12
            and abs(v1.hi - v2.hi) <= 1e-12
        )

    n_mos = len(mos_records)
    for i in range(n_mos):
        inst1, d1, g1, s1, b1, mod1, pmap1 = mos_records[i]
        diode1 = d1 == g1
        for j in range(i + 1, n_mos):
            inst2, d2, g2, s2, b2, mod2, pmap2 = mos_records[j]
            if mod1 != mod2 or b1 != b2:
                continue
            diode2 = d2 == g2
            # Case A: Differential pair or cross-coupled pair or symmetric precharge switches
            # Share common source node (tail or rail) and symmetric cross-coupling or symmetric role
            cross_coupled = (g1 == d2 and g2 == d1 and s1 == s2)
            diff_pair = (s1 == s2 and s1 not in supply_rails and not diode1 and not diode2 and d1 != d2 and g1 != g2)
            # Case B: Current mirror / matched load / cascode pair (shared gate node & shared source rail/type)
            shared_gate_mirror = (
                g1 == g2
                and (s1 == s2 or (s1 not in supply_rails and s2 not in supply_rails and node_degree[s1] == node_degree[s2]))
                # Do not merge a bias reference branch with an independent output stage if they have different roles
                and (
                    (diode1 or diode2)
                    or (s1 == s2 and d1 != d2)
                    or (s1 != s2 and d1 != d2)
                )
            )
            if cross_coupled or diff_pair or shared_gate_mirror:
                for k in ("W", "L", "M"):
                    if k in pmap1 and k in pmap2:
                        idx1, idx2 = var_index[pmap1[k]], var_index[pmap2[k]]
                        # Guard: only merge variables sharing the same architectural stage prefix
                        stem1 = re.sub(r"[_0-9pnab]+$", "", variables[idx1].role or variables[idx1].name)
                        stem2 = re.sub(r"[_0-9pnab]+$", "", variables[idx2].role or variables[idx2].name)
                        if _compatible(idx1, idx2) and stem1 == stem2:
                            union(idx1, idx2)

    groups: dict[int, list[int]] = defaultdict(list)
    for idx in range(len(variables)):
        groups[find(idx)].append(idx)
    orbits = tuple(tuple(sorted(g)) for g in groups.values() if len(g) > 1)
    return tuple(sorted(orbits))


# ---------------------------------------------------------------------------
# Suite A: 9 AnalogGym Multi-Stage Operational Amplifiers (SKY130)
# ---------------------------------------------------------------------------
_ANALOGGYM_AMPS: dict[str, tuple[str, str, tuple[str, ...], str, str]] = {
    "smc": (
        "Fan_SMC_Pin_3",
        "Fan_SMC_Pin_3",
        ("gmf2_PMOS",),
        "dev",
        "Three-stage Single-Miller Compensated (SMC) CMOS operational amplifier with PMOS folded-cascode input, NMOS second stage, and push-pull output.",
    ),
    "nmcnr": (
        "Leung_NMCNR_Pin_3",
        "Leung_NMCNR_Pin_3",
        (),
        "dev",
        "Three-stage Nested-Miller Compensated operational amplifier with Nulling Resistor (NMCNR) for RHP zero cancellation.",
    ),
    "nmcf": (
        "Leung_NMCF_Pin_3",
        "Leung_NMCF_Pin_3",
        ("gmf2_PMOS",),
        "dev",
        "Three-stage Nested-Miller Compensated operational amplifier with Feedforward transconductance path (NMCF).",
    ),
    "affc2": (
        "HoiLee_AFFC_Pin_3",
        "HoiLee_AFFC_Pin_3",
        ("gmf2_PMOS",),
        "heldout",
        "Three-stage Active-Feedback Frequency-Compensated (AFFC) amplifier driving 100 pF capacitive load.",
    ),
    "acbc": (
        "Peng_ACBC_Pin_3",
        "Peng_ACBC_Pin_3",
        ("gmf2_PMOS",),
        "heldout",
        "Three-stage Active-Capacitive-Bypass Compensated (ACBC) low-power operational amplifier.",
    ),
    "pfc": (
        "Ramos_PFC_Pin_3",
        "Ramos_PFC_Pin_3",
        ("gmf1_PMOS",),
        "heldout",
        "Three-stage Positive-Feedback Compensated (PFC) high-gain CMOS operational amplifier.",
    ),
    "dfcfc1": (
        "Leung_DFCFC1_Pin_3",
        "Leung_DFCFC1_Pin_3",
        ("gmf2_PMOS",),
        "heldout",
        "Three-stage Damping-Factor-Control Frequency-Compensated amplifier (DFCFC1) with complex-pole damping block.",
    ),
    "dfcfc2": (
        "Leung_DFCFC2_Pin_3",
        "Leung_DFCFC2_Pin_3",
        ("gmf2_PMOS",),
        "heldout",
        "High-bandwidth Damping-Factor-Control Frequency-Compensated three-stage amplifier (DFCFC2, gain >= 130 dB, UGF >= 1.3 MHz at 100 pF, <= 500 uW).",
    ),
    "cfcc": (
        "Sau_CFCC_Pin_3",
        "Sau_CFCC_Pin_3",
        ("gmf2_PMOS",),
        "heldout",
        "Current-Feedforward Capacitive-Coupling Compensated (CFCC) amplifier (gain >= 120 dB, UGF >= 2.0 MHz at 100 pF, <= 400 uW).",
    ),
}

_AG_MOS_RE = re.compile(r"^MOSFET_\d+_\d+_([WLM])_(.+)$")

# Pre-verified physical attainability calibrations for the two Suite A topologies
# where 4 MHz @ 100 pF <= 200-250 uW violated CMOS gm/Id <= 20 V^-1 physics:
_SUITE_A_ATTAINABLE_SPEC_OVERRIDES: dict[str, tuple[SpecTarget, ...]] = {
    "dfcfc2": (
        SpecTarget("gain_db", "ge", 130.0, 10.0),
        SpecTarget("ugf_hz", "ge", 1.3e6, 1.3e6),
        SpecTarget("pm_deg", "ge", 60.0, 30.0),
        SpecTarget("cmrr_db", "ge", 80.0, 10.0),
        SpecTarget("psrr_p_db", "ge", 80.0, 10.0),
        SpecTarget("psrr_n_db", "ge", 80.0, 10.0),
        SpecTarget("power_w", "le", 5.0e-4, 5.0e-4),
    ),
    "cfcc": (
        SpecTarget("gain_db", "ge", 120.0, 10.0),
        SpecTarget("ugf_hz", "ge", 2.0e6, 2.0e6),
        SpecTarget("pm_deg", "ge", 60.0, 30.0),
        SpecTarget("cmrr_db", "ge", 80.0, 10.0),
        SpecTarget("psrr_p_db", "ge", 80.0, 10.0),
        SpecTarget("psrr_n_db", "ge", 80.0, 10.0),
        SpecTarget("power_w", "le", 4.0e-4, 4.0e-4),
    ),
}


def _analoggym_paths(stem: str) -> tuple[Path, Path]:
    env_root = os.environ.get("PRISM_ANALOGGYM_ROOT") or os.environ.get("ANALOGGYM_ROOT")
    if env_root:
        r = Path(env_root).expanduser().resolve()
        nl = r / "AnalogGym" / "Amplifier" / "spice_netlist" / stem
        dv = r / "AnalogGym" / "Amplifier" / "design_variables" / stem
        if nl.is_file() and dv.is_file():
            return nl, dv
    return (
        ANALOGGYM_BUNDLED / "spice_netlist" / stem,
        ANALOGGYM_BUNDLED / "design_variables" / stem,
    )


def _load_pvtgate_specs(name: str) -> tuple[SpecTarget, ...]:
    if name in _SUITE_A_ATTAINABLE_SPEC_OVERRIDES:
        return _SUITE_A_ATTAINABLE_SPEC_OVERRIDES[name]
    data = yaml.safe_load(PVTGATE_SPEC_FILE.read_text(encoding="utf-8"))
    entry = data["circuits"][name]
    return tuple(
        SpecTarget(s["metric"], s["direction"], float(s["threshold"]), float(s["scale"]))
        for s in entry["specs"]
    )


def _build_analoggym_amp(name: str) -> PrismTask:
    stem, subckt, big_m_groups, split, summary = _ANALOGGYM_AMPS[name]
    nl_path, dv_path = _analoggym_paths(stem)
    nl_text = nl_path.read_text(encoding="utf-8")
    dv_text = dv_path.read_text(encoding="utf-8")
    names = re.findall(r"([A-Za-z0-9_]+)\s*=", dv_text)
    vars_out: list[DesignVar] = []
    for vname in names:
        if vname in {"CLOAD", "VCM"}:
            continue
        m = _AG_MOS_RE.match(vname)
        if m:
            kind, grp = m.groups()
            if kind == "W":
                # Match upstream AnalogGym parameterization verbatim: W and L linear, I/R/C log
                vars_out.append(DesignVar(vname, 0.5, 10.0, log=False, integer=False, kind="W", role=grp))
            elif kind == "L":
                vars_out.append(DesignVar(vname, 0.5, 5.0, log=False, integer=False, kind="L", role=grp))
            else:
                lo, hi = (100, 500) if grp in big_m_groups else (1, 50)
                vars_out.append(DesignVar(vname, lo, hi, log=False, integer=True, kind="M", role=grp))
        elif vname.startswith("CURRENT_"):
            vars_out.append(DesignVar(vname, 1e-6, 30e-6, log=True, integer=False, kind="I", role="bias"))
        elif vname.startswith("CAPACITOR_"):
            # Extend CFCC lower bound to 0.5 pF so Sau_CFCC_Pin_3's default CAPACITOR_0=1.15p lies inside box
            c_lo = 0.5e-12 if name == "cfcc" else 1.85e-12
            vars_out.append(DesignVar(vname, c_lo, 55.4e-12, log=True, integer=False, kind="C", role="comp"))
        elif vname.startswith("RESISTOR_"):
            vars_out.append(DesignVar(vname, 476.7, 9534.8, log=True, integer=False, kind="R", role="comp"))
        else:
            raise ValueError(f"unexpected variable {vname}")
    specs = _load_pvtgate_specs(name)
    p_scale = next(s.scale for s in specs if s.metric == "power_w")
    variables = tuple(vars_out)
    orbits = extract_symmetry_orbits(nl_text, variables)
    return PrismTask(
        name=name,
        suite="suite_a",
        split=split,
        family="amp",
        pdk="sky130",
        subckt=subckt,
        netlist_text=nl_text,
        defaults_text=dv_text,
        variables=variables,
        specs=specs,
        objective="power_w",
        objective_scale=p_scale,
        vdd_nom=1.8,
        cload=100e-12,
        vcm_ratio=0.25,
        topology_summary=summary,
        symmetry_orbits=orbits,
    )


# ---------------------------------------------------------------------------
# Suite B & Suite C: 6 SKY130 AMS Blocks + 3 Cross-PDK PTM 45nm/22nm Tasks
# ---------------------------------------------------------------------------
def _build_ldo_task() -> PrismTask:
    ldo_groups = (
        ("mosfet_0_8_{}_biascm_pmos", (1, 50), 0.5, "biascm_p"),
        ("mosfet_8_2_{}_gm1_pmos", (1, 50), 0.5, "gm1_p"),
        ("mosfet_10_1_{}_gm2_pmos", (1, 50), 0.5, "gm2_p"),
        ("mosfet_11_1_{}_power_pmos", (100, 1000), 0.15, "pass_p"),
        ("mosfet_17_7_{}_biascm_nmos", (1, 50), 0.5, "biascm_n"),
        ("mosfet_21_2_{}_load2_nmos", (1, 50), 0.5, "load2_n"),
    )
    vars_out: list[DesignVar] = []
    for stem, (m_lo, m_hi), l_lo, role in ldo_groups:
        vars_out.append(DesignVar(stem.format("w"), 1.0, 10.0, log=True, kind="W", role=role))
        vars_out.append(DesignVar(stem.format("l"), l_lo, 5.0, log=True, kind="L", role=role))
        vars_out.append(DesignVar(stem.format("m"), m_lo, m_hi, log=False, integer=True, kind="M", role=role))
    vars_out.extend(
        [
            DesignVar("current_0_bias", 1e-6, 30e-6, log=True, kind="I", role="bias"),
            DesignVar("M_C0", 1, 34, log=True, integer=True, kind="M", role="comp"),
            DesignVar("M_CL", 1, 253, log=True, integer=True, kind="M", role="load_cap"),
        ]
    )
    nl_path = ANALOGGYM_BUNDLED / "LDO_TB.txt"
    nl_text = nl_path.read_text(encoding="utf-8")
    specs = (
        SpecTarget("vos_max_v", "le", 34.0e-3, 15.0e-3),
        SpecTarget("vos_min_v", "le", 34.0e-3, 15.0e-3),
        SpecTarget("ldr", "le", 0.015, 0.015),
        SpecTarget("power_q_w", "le", 1.8e-4, 1.8e-4),
        SpecTarget("psrr_max_db", "le", -26.0, 10.0),
        SpecTarget("psrr_min_db", "le", -32.0, 10.0),
        SpecTarget("gbw_max_hz", "ge", 6.0e5, 6.0e5),
        SpecTarget("gbw_min_hz", "ge", 5.0e5, 5.0e5),
        SpecTarget("pm_max_deg", "ge", 52.0, 25.0),
        SpecTarget("pm_min_deg", "ge", 50.0, 25.0),
        SpecTarget("undershoot_v", "le", 0.68, 0.30),
        SpecTarget("overshoot_v", "le", 0.44, 0.25),
    )
    variables = tuple(vars_out)
    return PrismTask(
        name="ldo",
        suite="suite_b",
        split="heldout",
        family="ldo",
        pdk="sky130",
        subckt="Basic_LDO",
        netlist_text=nl_text,
        defaults_text="",
        variables=variables,
        specs=specs,
        objective="power_q_w",
        objective_scale=1.8e-4,
        vdd_nom=2.0,
        vdd_scales=(0.95, 1.0, 1.05),
        temps=(-40.0, 27.0, 125.0),
        topology_summary="SKY130 Capless Low-Dropout Voltage Regulator (2.0V->1.6V, 1mA..8mA 100ns load-step transient, LVT error stage + on-chip MIM compensation).",
        symmetry_orbits=extract_symmetry_orbits(nl_text, variables),
    )


def _folded_cascode_subckt(nfet: str, pfet: str) -> str:
    return f"""* Wide-Swing PMOS-Input Differential Folded-Cascode OTA (Individual Device Parameterization)
.subckt prism_folded_cascode vss vdd vinn vinp vout
* Input PMOS differential pair + 4x tail current source (2x I_bias per half-circuit)
XMin_p d_n1 vinp v_tail vdd {pfet} w='W_inp' l='L_inp' m='M_inp' mult='M_inp'
XMin_n d_n2 vinn v_tail vdd {pfet} w='W_inn' l='L_inn' m='M_inn' mult='M_inn'
XMtail v_tail pbias vdd vdd {pfet} w='W_tail' l='L_tail' m=8 mult=8
XMbp pbias pbias vdd vdd {pfet} w='W_tail' l='L_tail' m=2 mult=2
Ibias_p pbias vss 'I_bias'

* NMOS folding current sinks (4x I_bias per side -> exact 2x I_bias in cascode branch!)
XMfn1 d_n1 nbias vss vss {nfet} w='W_fn1' l='L_fn1' m='M_fn' mult='M_fn'
XMfn2 d_n2 nbias vss vss {nfet} w='W_fn2' l='L_fn2' m='M_fn' mult='M_fn'
XMbn nbias nbias vss vss {nfet} w='W_fn1' l='L_fn1' m='M_fn/4' mult='M_fn/4'
Ibias_n vdd nbias 'I_bias'

* NMOS cascode pair + Sooch wide-swing cascode bias
XMcn1 n_cm d_nbias_cas d_n1 vss {nfet} w='W_cn1' l='L_cn1' m=4 mult=4
XMcn2 vout d_nbias_cas d_n2 vss {nfet} w='W_cn2' l='L_cn2' m=4 mult=4
XMbcn1 d_nbias_cas d_nbias_cas n_bmid vss {nfet} w='W_cn1' l='L_cn1' m=2 mult=2
XMbcn2 n_bmid d_nbias_cas vss vss {nfet} w='W_fn1' l='3*L_fn1' m=1 mult=1
Ibias_cn vdd d_nbias_cas 'I_bias'

* PMOS cascode active current mirror load + Sooch wide-swing cascode bias
XMlp1 p_m1 n_cm vdd vdd {pfet} w='W_lp1' l='L_lp1' m=4 mult=4
XMlp2 p_m2 n_cm vdd vdd {pfet} w='W_lp2' l='L_lp2' m=4 mult=4
XMcp1 n_cm p_casb p_m1 vdd {pfet} w='W_cp1' l='L_cp1' m=4 mult=4
XMcp2 vout p_casb p_m2 vdd {pfet} w='W_cp2' l='L_cp2' m=4 mult=4
XMbcp1 p_casb p_casb p_bmid vdd {pfet} w='W_cp1' l='L_cp1' m=2 mult=2
XMbcp2 p_bmid p_casb vdd vdd {pfet} w='W_lp1' l='3*L_lp1' m=1 mult=1
Ibias_cp p_casb vss 'I_bias'
.ends prism_folded_cascode
"""


def _build_folded_cascode_task(pdk: str = "sky130") -> PrismTask:
    is_ptm = pdk == "ptm45"
    nfet = "ptm_nfet" if is_ptm else "sky130_fd_pr__nfet_01v8"
    pfet = "ptm_pfet" if is_ptm else "sky130_fd_pr__pfet_01v8"
    l_lo, l_hi = (0.06, 0.70) if is_ptm else (0.25, 3.00)
    w_lo, w_hi = (0.50, 16.0) if is_ptm else (1.00, 24.0)
    nl_text = _folded_cascode_subckt(nfet, pfet)
    variables = (
        DesignVar("W_inp", w_lo, w_hi, log=True, kind="W", role="diff_in_p"),
        DesignVar("W_inn", w_lo, w_hi, log=True, kind="W", role="diff_in_n"),
        DesignVar("L_inp", l_lo, l_hi, log=True, kind="L", role="diff_in_p"),
        DesignVar("L_inn", l_lo, l_hi, log=True, kind="L", role="diff_in_n"),
        DesignVar("M_inp", 2, 16, log=False, integer=True, kind="M", role="diff_in_p"),
        DesignVar("M_inn", 2, 16, log=False, integer=True, kind="M", role="diff_in_n"),
        DesignVar("W_tail", w_lo, w_hi, log=True, kind="W", role="tail"),
        DesignVar("L_tail", l_lo, l_hi, log=True, kind="L", role="tail"),
        DesignVar("M_fn", 4, 16, log=False, integer=True, kind="M", role="fold_m"),
        DesignVar("W_fn1", w_lo, w_hi, log=True, kind="W", role="fold_n1"),
        DesignVar("W_fn2", w_lo, w_hi, log=True, kind="W", role="fold_n2"),
        DesignVar("L_fn1", l_lo, l_hi, log=True, kind="L", role="fold_n1"),
        DesignVar("L_fn2", l_lo, l_hi, log=True, kind="L", role="fold_n2"),
        DesignVar("W_cn1", w_lo, w_hi, log=True, kind="W", role="casc_n1"),
        DesignVar("W_cn2", w_lo, w_hi, log=True, kind="W", role="casc_n2"),
        DesignVar("L_cn1", l_lo, l_hi, log=True, kind="L", role="casc_n1"),
        DesignVar("L_cn2", l_lo, l_hi, log=True, kind="L", role="casc_n2"),
        DesignVar("W_lp1", w_lo, w_hi, log=True, kind="W", role="load_p1"),
        DesignVar("W_lp2", w_lo, w_hi, log=True, kind="W", role="load_p2"),
        DesignVar("L_lp1", l_lo, l_hi, log=True, kind="L", role="load_p1"),
        DesignVar("L_lp2", l_lo, l_hi, log=True, kind="L", role="load_p2"),
        DesignVar("W_cp1", w_lo, w_hi, log=True, kind="W", role="casc_p1"),
        DesignVar("W_cp2", w_lo, w_hi, log=True, kind="W", role="casc_p2"),
        DesignVar("L_cp1", l_lo, l_hi, log=True, kind="L", role="casc_p1"),
        DesignVar("L_cp2", l_lo, l_hi, log=True, kind="L", role="casc_p2"),
        DesignVar("I_bias", 2e-6, 30e-6, log=True, kind="I", role="bias"),
    )
    if is_ptm:
        specs = (
            SpecTarget("gain_db", "ge", 38.0, 8.0),
            SpecTarget("ugf_hz", "ge", 25.0e6, 15.0e6),
            SpecTarget("pm_deg", "ge", 55.0, 20.0),
            SpecTarget("cmrr_db", "ge", 42.0, 10.0),
            SpecTarget("psrr_p_db", "ge", 36.0, 10.0),
            SpecTarget("vos_abs_v", "le", 8.0e-3, 8.0e-3),
            SpecTarget("power_w", "le", 2.8e-4, 2.8e-4),
        )
        return PrismTask(
            name="fc_ptm45",
            suite="suite_c",
            split="heldout",
            family="folded_cascode",
            pdk="ptm45",
            subckt="prism_folded_cascode",
            netlist_text=nl_text,
            defaults_text="",
            variables=variables,
            specs=specs,
            objective="power_w",
            objective_scale=2.8e-4,
            vdd_nom=1.1,
            vdd_scales=(0.93, 1.0, 1.07),
            cload=1.0e-12,
            vcm_ratio=0.30,
            topology_summary="ASU PTM 45nm BSIM4 (1.1V) Wide-Swing PMOS-Input Folded-Cascode OTA with 5 matched pairs (Sooch bias devices XMbcn2/XMbcp2 intentionally operate in triode to bias signal cascodes XMcn1/2 and XMcp1/2 in saturation).",
            symmetry_orbits=extract_symmetry_orbits(nl_text, variables),
        )
    specs = (
        SpecTarget("gain_db", "ge", 50.0, 8.0),
        SpecTarget("ugf_hz", "ge", 10.0e6, 8.0e6),
        SpecTarget("pm_deg", "ge", 58.0, 20.0),
        SpecTarget("cmrr_db", "ge", 55.0, 10.0),
        SpecTarget("psrr_p_db", "ge", 45.0, 10.0),
        SpecTarget("vos_abs_v", "le", 6.0e-3, 6.0e-3),
        SpecTarget("power_w", "le", 4.2e-4, 4.2e-4),
    )
    return PrismTask(
        name="folded_cascode",
        suite="suite_b",
        split="heldout",
        family="folded_cascode",
        pdk="sky130",
        subckt="prism_folded_cascode",
        netlist_text=nl_text,
        defaults_text="",
        variables=variables,
        specs=specs,
        objective="power_w",
        objective_scale=4.2e-4,
        vdd_nom=1.8,
        vdd_scales=(0.93, 1.0, 1.07),
        cload=2.0e-12,
        vcm_ratio=0.28,
        topology_summary="SKY130 (1.8V) Wide-Swing PMOS-Input Folded-Cascode OTA with 5 matched pairs (Sooch bias devices XMbcn2/XMbcp2 intentionally operate in triode to bias signal cascodes XMcn1/2 and XMcp1/2 in saturation).",
        symmetry_orbits=extract_symmetry_orbits(nl_text, variables),
    )


def _miller_ota_subckt(nfet: str, pfet: str) -> str:
    return f"""* Nulling-Resistor Miller-Compensated Two-Stage CMOS OTA
.subckt prism_miller_ota vss vdd vinn vinp vout
* Stage 1: PMOS Differential Pair + NMOS Active Current Mirror (vinn is negative feedback input)
XMtail v_tail pbias vdd vdd {pfet} w='W_tail' l='L_tail' m='M_tail' mult='M_tail'
XMin_p n_m1 vinn v_tail vdd {pfet} w='W_inp' l='L_inp' m='M_inp' mult='M_inp'
XMin_n n_st1 vinp v_tail vdd {pfet} w='W_inn' l='L_inn' m='M_inn' mult='M_inn'
XMln1 n_m1 n_m1 vss vss {nfet} w='W_ln1' l='L_ln1' m=4 mult=4
XMln2 n_st1 n_m1 vss vss {nfet} w='W_ln2' l='L_ln2' m=4 mult=4

* Bias Generator
XMbp pbias pbias vdd vdd {pfet} w='W_tail' l='L_tail' m=2 mult=2
Ibias_src pbias vss 'I_bias'

* Stage 2: Common-Source NMOS Gain Stage + PMOS Active Load
XM2n vout n_st1 vss vss {nfet} w='W_2n' l='L_2n' m='M_2n' mult='M_2n'
XM2p vout pbias vdd vdd {pfet} w='W_2p' l='L_2p' m='M_2p' mult='M_2p'

* RHP-Zero Nulling Resistor + Miller Compensation Capacitor
Rz n_st1 n_rc 'R_z'
Cc n_rc vout 'C_c'
.ends prism_miller_ota
"""


def _build_miller_ota_task(pdk: str = "sky130") -> PrismTask:
    is_ptm = pdk == "ptm45"
    nfet = "ptm_nfet" if is_ptm else "sky130_fd_pr__nfet_01v8"
    pfet = "ptm_pfet" if is_ptm else "sky130_fd_pr__pfet_01v8"
    l_lo, l_hi = (0.06, 0.80) if is_ptm else (0.25, 3.50)
    w_lo, w_hi = (0.50, 16.0) if is_ptm else (0.80, 24.0)
    nl_text = _miller_ota_subckt(nfet, pfet)
    variables = (
        DesignVar("W_inp", w_lo, w_hi, log=True, kind="W", role="diff_in_p"),
        DesignVar("W_inn", w_lo, w_hi, log=True, kind="W", role="diff_in_n"),
        DesignVar("L_inp", l_lo, l_hi, log=True, kind="L", role="diff_in_p"),
        DesignVar("L_inn", l_lo, l_hi, log=True, kind="L", role="diff_in_n"),
        DesignVar("M_inp", 2, 16, log=False, integer=True, kind="M", role="diff_in_p"),
        DesignVar("M_inn", 2, 16, log=False, integer=True, kind="M", role="diff_in_n"),
        DesignVar("W_ln1", w_lo, w_hi, log=True, kind="W", role="load_n1"),
        DesignVar("W_ln2", w_lo, w_hi, log=True, kind="W", role="load_n2"),
        DesignVar("L_ln1", l_lo, l_hi, log=True, kind="L", role="load_n1"),
        DesignVar("L_ln2", l_lo, l_hi, log=True, kind="L", role="load_n2"),
        DesignVar("W_tail", w_lo, w_hi, log=True, kind="W", role="tail"),
        DesignVar("L_tail", l_lo, l_hi, log=True, kind="L", role="tail"),
        DesignVar("M_tail", 4, 20, log=False, integer=True, kind="M", role="tail"),
        DesignVar("W_2n", w_lo, w_hi, log=True, kind="W", role="stage2_n"),
        DesignVar("L_2n", l_lo, l_hi, log=True, kind="L", role="stage2_n"),
        DesignVar("M_2n", 4, 32, log=False, integer=True, kind="M", role="stage2_n"),
        DesignVar("W_2p", w_lo, w_hi, log=True, kind="W", role="stage2_p"),
        DesignVar("L_2p", l_lo, l_hi, log=True, kind="L", role="stage2_p"),
        DesignVar("M_2p", 4, 32, log=False, integer=True, kind="M", role="stage2_p"),
        DesignVar("I_bias", 2e-6, 35e-6, log=True, kind="I", role="bias"),
        DesignVar("C_c", 0.25e-12, 6.0e-12, log=True, kind="C", role="comp"),
        DesignVar("R_z", 150.0, 12000.0, log=True, kind="R", role="comp"),
    )
    if is_ptm:
        specs = (
            SpecTarget("gain_db", "ge", 50.0, 8.0),
            SpecTarget("ugf_hz", "ge", 32.0e6, 20.0e6),
            SpecTarget("pm_deg", "ge", 55.0, 20.0),
            SpecTarget("cmrr_db", "ge", 43.0, 10.0),
            SpecTarget("psrr_p_db", "ge", 42.0, 10.0),
            SpecTarget("vos_abs_v", "le", 8.0e-3, 8.0e-3),
            SpecTarget("power_w", "le", 2.5e-4, 2.5e-4),
        )
        return PrismTask(
            name="miller_ptm45",
            suite="suite_c",
            split="heldout",
            family="miller_ota",
            pdk="ptm45",
            subckt="prism_miller_ota",
            netlist_text=nl_text,
            defaults_text="",
            variables=variables,
            specs=specs,
            objective="power_w",
            objective_scale=2.5e-4,
            vdd_nom=1.1,
            vdd_scales=(0.93, 1.0, 1.07),
            cload=1.5e-12,
            vcm_ratio=0.45,
            topology_summary="ASU PTM 45nm BSIM4 (1.1V) Nulling-Resistor Two-Stage Miller OTA with coupled Rz-Cc-gm2 zero cancellation.",
            symmetry_orbits=extract_symmetry_orbits(nl_text, variables),
        )
    specs = (
        SpecTarget("gain_db", "ge", 64.0, 8.0),
        SpecTarget("ugf_hz", "ge", 14.0e6, 8.0e6),
        SpecTarget("pm_deg", "ge", 56.0, 20.0),
        SpecTarget("cmrr_db", "ge", 46.0, 10.0),
        SpecTarget("psrr_p_db", "ge", 44.0, 10.0),
        SpecTarget("vos_abs_v", "le", 6.0e-3, 6.0e-3),
        SpecTarget("power_w", "le", 3.4e-4, 3.4e-4),
    )
    return PrismTask(
        name="miller_ota",
        suite="suite_b",
        split="heldout",
        family="miller_ota",
        pdk="sky130",
        subckt="prism_miller_ota",
        netlist_text=nl_text,
        defaults_text="",
        variables=variables,
        specs=specs,
        objective="power_w",
        objective_scale=3.4e-4,
        vdd_nom=1.8,
        vdd_scales=(0.93, 1.0, 1.07),
        cload=2.0e-12,
        vcm_ratio=0.28,
        topology_summary="SKY130 (1.8V) Nulling-Resistor Two-Stage Miller OTA with oblique Rz-Cc-gm2 compensation manifold.",
        symmetry_orbits=extract_symmetry_orbits(nl_text, variables),
    )


def _build_bandgap_task() -> PrismTask:
    nl_text = """* Op-Amp Regulated CMOS PTAT+CTAT Voltage Reference (SKY130)
.subckt prism_bandgap vss vdd vref
* Startup kick circuit
XMsu1 n_su vdd vdd vdd sky130_fd_pr__pfet_01v8 w=1.0 l=2.0 m=1 mult=1
XMsu2 p_gate n_su vss vss sky130_fd_pr__nfet_01v8 w=2.0 l=0.5 m=1 mult=1
Rsu n_su vss 2Meg

* Matched PMOS 3-Branch Current Mirror Core (PTAT branch A, PTAT branch B, Output Vref branch)
XMmp1 va p_gate vdd vdd sky130_fd_pr__pfet_01v8 w='W_mp1' l='L_mp1' m='M_mp' mult='M_mp'
XMmp2 vb p_gate vdd vdd sky130_fd_pr__pfet_01v8 w='W_mp2' l='L_mp2' m='M_mp' mult='M_mp'
XMmp3 vref p_gate vdd vdd sky130_fd_pr__pfet_01v8 w='W_mp3' l='L_mp3' m='M_mp' mult='M_mp'

* Diode-connected weak-inversion MOSFET CTAT+dVGS core
XMq1 va va vss vss sky130_fd_pr__nfet_01v8 w='W_q' l='L_q' m=2 mult=2
XMq2 n_q2 n_q2 vss vss sky130_fd_pr__nfet_01v8 w='W_q' l='L_q' m='N_ptat' mult='N_ptat'
Rptat vb n_q2 'R_ptat'

* Output summing leg: Vref = I_ptat * R_out + V_gs(q3)
Rout vref n_q3 'R_out'
XMq3 n_q3 n_q3 vss vss sky130_fd_pr__nfet_01v8 w='W_q' l='L_q' m=2 mult=2

* Differential Error Amplifier enforcing V(va) == V(vb)
XMtail v_tail n_bias vss vss sky130_fd_pr__nfet_01v8 w='W_tail' l='L_tail' m=2 mult=2
XMin_p n_ea1 vb v_tail vss sky130_fd_pr__nfet_01v8 w='W_inp' l='L_inp' m=2 mult=2
XMin_n p_gate va v_tail vss sky130_fd_pr__nfet_01v8 w='W_inn' l='L_inn' m=2 mult=2
XMlp1 n_ea1 n_ea1 vdd vdd sky130_fd_pr__pfet_01v8 w='W_lp1' l=1.0 m=2 mult=2
XMlp2 p_gate n_ea1 vdd vdd sky130_fd_pr__pfet_01v8 w='W_lp2' l=1.0 m=2 mult=2
XMbn n_bias n_bias vss vss sky130_fd_pr__nfet_01v8 w='W_tail' l='L_tail' m=1 mult=1
Ibias_ea vdd n_bias 'I_bias'
Ccomp p_gate vdd 'C_comp'
Cout vref vss 2p
.ends prism_bandgap
"""
    variables = (
        DesignVar("W_mp1", 1.0, 20.0, log=True, kind="W", role="core_mp1"),
        DesignVar("W_mp2", 1.0, 20.0, log=True, kind="W", role="core_mp2"),
        DesignVar("W_mp3", 1.0, 20.0, log=True, kind="W", role="core_mp3"),
        DesignVar("L_mp1", 0.5, 4.0, log=True, kind="L", role="core_mp1"),
        DesignVar("L_mp2", 0.5, 4.0, log=True, kind="L", role="core_mp2"),
        DesignVar("L_mp3", 0.5, 4.0, log=True, kind="L", role="core_mp3"),
        DesignVar("M_mp", 2, 16, log=False, integer=True, kind="M", role="core_mp"),
        DesignVar("W_q", 1.0, 16.0, log=True, kind="W", role="diode_q"),
        DesignVar("L_q", 0.5, 4.0, log=True, kind="L", role="diode_q"),
        DesignVar("N_ptat", 8, 32, log=False, integer=True, kind="M", role="ptat_ratio"),
        DesignVar("R_ptat", 2.0e3, 60.0e3, log=True, kind="R", role="ptat_res"),
        DesignVar("R_out", 10.0e3, 250.0e3, log=True, kind="R", role="out_res"),
        DesignVar("W_inp", 1.0, 16.0, log=True, kind="W", role="ea_in_p"),
        DesignVar("W_inn", 1.0, 16.0, log=True, kind="W", role="ea_in_n"),
        DesignVar("L_inp", 0.4, 3.0, log=True, kind="L", role="ea_in_p"),
        DesignVar("L_inn", 0.4, 3.0, log=True, kind="L", role="ea_in_n"),
        DesignVar("W_lp1", 1.0, 16.0, log=True, kind="W", role="ea_ld1"),
        DesignVar("W_lp2", 1.0, 16.0, log=True, kind="W", role="ea_ld2"),
        DesignVar("W_tail", 1.0, 12.0, log=True, kind="W", role="ea_tail"),
        DesignVar("L_tail", 0.5, 3.0, log=True, kind="L", role="ea_tail"),
        DesignVar("I_bias", 0.5e-6, 10.0e-6, log=True, kind="I", role="bias"),
        DesignVar("C_comp", 0.5e-12, 8.0e-12, log=True, kind="C", role="comp"),
    )
    specs = (
        SpecTarget("vref_err_v", "le", 0.24, 0.15),       # Untrimmed |Vref - 1.00V| <= 240 mV across 5 BSIM4 process corners
        SpecTarget("tc_ppm_c", "le", 340.0, 120.0),       # -40..125C box TC <= 340 ppm/C across all untrimmed corners
        SpecTarget("line_reg_mv_v", "le", 18.0, 16.0),    # DC line sensitivity <= 18 mV/V
        SpecTarget("psrr_1k_db", "ge", 34.0, 10.0),       # Supply rejection @ 1 kHz >= 34 dB
        SpecTarget("loop_bal_v", "le", 6.0e-3, 6.0e-3),   # |V(va) - V(vb)| <= 6 mV (active regulation)
        SpecTarget("power_w", "le", 1.6e-4, 1.6e-4),      # Quiescent power <= 160 uW
    )
    return PrismTask(
        name="bandgap",
        suite="suite_b",
        split="heldout",
        family="bandgap",
        pdk="sky130",
        subckt="prism_bandgap",
        netlist_text=nl_text,
        defaults_text="",
        variables=variables,
        specs=specs,
        objective="tc_ppm_c",
        objective_scale=150.0,
        vdd_nom=1.8,
        vdd_scales=(0.93, 1.0, 1.07),
        topology_summary="SKY130 Op-Amp Regulated Untrimmed CMOS Reference (target 1.00V, -40..125C TC ppm/C + PSRR + line reg; startup kick devices XMsu1/XMsu2 intentionally turn off into cutoff after startup).",
        symmetry_orbits=extract_symmetry_orbits(nl_text, variables),
    )


def _comparator_subckt(nfet: str, pfet: str) -> str:
    return f"""* Clocked StrongARM Regenerative Dynamic Latch Comparator
.subckt prism_strongarm vss vdd clk vinp vinn outp outn
* Clocked tail NMOS
XMclk n_tail clk vss vss {nfet} w='W_clk' l='L_clk' m='M_clk' mult='M_clk'

* Differential input NMOS pair
XMin_p d_p vinp n_tail vss {nfet} w='W_inp' l='L_inp' m=2 mult=2
XMin_n d_n vinn n_tail vss {nfet} w='W_inn' l='L_inn' m=2 mult=2

* Cross-coupled NMOS regeneration pair
XMccn1 outn outp d_p vss {nfet} w='W_ccn1' l='L_ccn1' m=2 mult=2
XMccn2 outp outn d_n vss {nfet} w='W_ccn2' l='L_ccn2' m=2 mult=2

* Cross-coupled PMOS regeneration pair
XMccp1 outn outp vdd vdd {pfet} w='W_ccp1' l='L_ccp1' m=2 mult=2
XMccp2 outp outn vdd vdd {pfet} w='W_ccp2' l='L_ccp2' m=2 mult=2

* Precharge PMOS switches (active when clk=0)
XMpre1 outn clk vdd vdd {pfet} w='W_pre1' l='L_pre' m=2 mult=2
XMpre2 outp clk vdd vdd {pfet} w='W_pre2' l='L_pre' m=2 mult=2
XMpre3 d_p clk vdd vdd {pfet} w='W_pre3' l='L_pre' m=2 mult=2
XMpre4 d_n clk vdd vdd {pfet} w='W_pre4' l='L_pre' m=2 mult=2
.ends prism_strongarm
"""


def _build_comparator_task(pdk: str = "sky130") -> PrismTask:
    is_ptm22 = pdk == "ptm22"
    nfet = "ptm_nfet" if is_ptm22 else "sky130_fd_pr__nfet_01v8"
    pfet = "ptm_pfet" if is_ptm22 else "sky130_fd_pr__pfet_01v8"
    l_lo, l_hi = (0.025, 0.10) if is_ptm22 else (0.15, 0.70)
    w_lo, w_hi = (0.30, 8.0) if is_ptm22 else (0.60, 14.0)
    nl_text = _comparator_subckt(nfet, pfet)
    variables = (
        DesignVar("W_clk", w_lo, w_hi, log=True, kind="W", role="tail_clk"),
        DesignVar("L_clk", l_lo, l_hi, log=True, kind="L", role="tail_clk"),
        DesignVar("M_clk", 2, 14, log=False, integer=True, kind="M", role="tail_clk"),
        DesignVar("W_inp", w_lo, w_hi, log=True, kind="W", role="diff_in_p"),
        DesignVar("W_inn", w_lo, w_hi, log=True, kind="W", role="diff_in_n"),
        DesignVar("L_inp", l_lo, l_hi, log=True, kind="L", role="diff_in_p"),
        DesignVar("L_inn", l_lo, l_hi, log=True, kind="L", role="diff_in_n"),
        DesignVar("W_ccn1", w_lo, w_hi, log=True, kind="W", role="latch_n1"),
        DesignVar("W_ccn2", w_lo, w_hi, log=True, kind="W", role="latch_n2"),
        DesignVar("L_ccn1", l_lo, l_hi, log=True, kind="L", role="latch_n1"),
        DesignVar("L_ccn2", l_lo, l_hi, log=True, kind="L", role="latch_n2"),
        DesignVar("W_ccp1", w_lo, w_hi, log=True, kind="W", role="latch_p1"),
        DesignVar("W_ccp2", w_lo, w_hi, log=True, kind="W", role="latch_p2"),
        DesignVar("L_ccp1", l_lo, l_hi, log=True, kind="L", role="latch_p1"),
        DesignVar("L_ccp2", l_lo, l_hi, log=True, kind="L", role="latch_p2"),
        DesignVar("W_pre1", w_lo, w_hi, log=True, kind="W", role="pre_out1"),
        DesignVar("W_pre2", w_lo, w_hi, log=True, kind="W", role="pre_out2"),
        DesignVar("W_pre3", w_lo, w_hi, log=True, kind="W", role="pre_int1"),
        DesignVar("W_pre4", w_lo, w_hi, log=True, kind="W", role="pre_int2"),
        DesignVar("L_pre", l_lo, l_hi, log=True, kind="L", role="pre"),
    )
    if is_ptm22:
        specs = (
            SpecTarget("swing_pos_ratio", "ge", 0.75, 0.25),   # +6mV input resolves >= 0.75*VDD
            SpecTarget("swing_neg_ratio", "ge", 0.75, 0.25),   # -6mV input resolves >= 0.75*VDD
            SpecTarget("reset_err_ratio", "le", 0.05, 0.05),   # Precharge recovers within 5% of VDD
            SpecTarget("delay_s", "le", 680.0e-12, 200.0e-12), # Clk-to-Q <= 680 ps across 22nmLP corners
            SpecTarget("energy_j", "le", 98.0e-15, 65.0e-15),  # Energy/decision <= 98 fJ
        )
        return PrismTask(
            name="comp_ptm22",
            suite="suite_c",
            split="heldout",
            family="comparator",
            pdk="ptm22",
            subckt="prism_strongarm",
            netlist_text=nl_text,
            defaults_text="",
            variables=variables,
            specs=specs,
            objective="energy_j",
            objective_scale=80.0e-15,
            vdd_nom=1.10,
            vdd_scales=(0.94, 1.0, 1.06),
            cload=8.0e-15,
            vcm_ratio=0.78,
            topology_summary="ASU PTM 22nm LP BSIM4 (1.10V, 500 MHz clock) StrongARM Regenerative Latch Comparator (+/-6 mV overdrive transient test).",
            symmetry_orbits=extract_symmetry_orbits(nl_text, variables),
        )
    specs = (
        SpecTarget("swing_pos_ratio", "ge", 0.80, 0.20),   # +5mV input resolves >= 0.80*VDD
        SpecTarget("swing_neg_ratio", "ge", 0.80, 0.20),   # -5mV input resolves >= 0.80*VDD
        SpecTarget("reset_err_ratio", "le", 0.05, 0.05),   # Precharge recovers within 5% of VDD
        SpecTarget("delay_s", "le", 650.0e-12, 200.0e-12), # Clk-to-Q <= 650 ps across 45 PVT corners
        SpecTarget("energy_j", "le", 380.0e-15, 180.0e-15),# Energy/decision <= 380 fJ (Cload=20 fF @ 1.8V)
    )
    return PrismTask(
        name="comparator",
        suite="suite_b",
        split="heldout",
        family="comparator",
        pdk="sky130",
        subckt="prism_strongarm",
        netlist_text=nl_text,
        defaults_text="",
        variables=variables,
        specs=specs,
        objective="energy_j",
        objective_scale=250.0e-15,
        vdd_nom=1.8,
        vdd_scales=(0.92, 1.0, 1.08),
        cload=20.0e-15,
        vcm_ratio=0.60,
        topology_summary="SKY130 (1.8V, 250 MHz clock) StrongARM Regenerative Dynamic Latch Comparator (+/-5 mV overdrive transient test).",
        symmetry_orbits=extract_symmetry_orbits(nl_text, variables),
    )


def _build_biquad_filter_task() -> PrismTask:
    nl_text = """* Continuous-Time Dual-OTA Multiple-Feedback (MFB) Active-RC Low-Pass Biquad (f0 = 2 MHz)
.subckt prism_biquad vss vdd vcm vin vout
* Shared PMOS bias rail
XMbp pbias pbias vdd vdd sky130_fd_pr__pfet_01v8 w=6.0 l=0.8 m=2 mult=2
Ibias_f pbias vss 'I_bias'

* --- OTA 1 (Inverting Unity Gain Input Stage) ---
XM1_tail vt1 pbias vdd vdd sky130_fd_pr__pfet_01v8 w=6.0 l=0.8 m=4 mult=4
XM1_inp m1_1 n_g1 vt1 vdd sky130_fd_pr__pfet_01v8 w='W_in1p' l='L_in1' m=4 mult=4
XM1_inn s1_1 vcm vt1 vdd sky130_fd_pr__pfet_01v8 w='W_in1n' l='L_in1' m=4 mult=4
XM1_ld1 m1_1 m1_1 vss vss sky130_fd_pr__nfet_01v8 w='W_ld1a' l='L_ld1' m=4 mult=4
XM1_ld2 s1_1 m1_1 vss vss sky130_fd_pr__nfet_01v8 w='W_ld1b' l='L_ld1' m=4 mult=4
XM1_2n n_bp s1_1 vss vss sky130_fd_pr__nfet_01v8 w='W_out1' l=0.5 m=8 mult=8
XM1_2p n_bp pbias vdd vdd sky130_fd_pr__pfet_01v8 w='W_out1' l=0.8 m=8 mult=8
Rz1 s1_1 rc1 1.2k
Cc1 rc1 n_bp 'C_c1'

Rin1 vin n_g1 'R_1'
Rfb1 n_bp n_g1 'R_1'
C_damp1 n_g1 n_bp 0.15p

Ra n_bp n_mfb 'R_f'
Rb vout n_mfb 'R_f'
Rc n_mfb n_g2 'R_q'
C1 n_mfb vcm 'C_1'
C2 n_g2 vout 'C_2'

XM2_tail vt2 pbias vdd vdd sky130_fd_pr__pfet_01v8 w=6.0 l=0.8 m=4 mult=4
XM2_inp m2_1 n_g2 vt2 vdd sky130_fd_pr__pfet_01v8 w='W_in2p' l='L_in2' m=4 mult=4
XM2_inn s2_1 vcm vt2 vdd sky130_fd_pr__pfet_01v8 w='W_in2n' l='L_in2' m=4 mult=4
XM2_ld1 m2_1 m2_1 vss vss sky130_fd_pr__nfet_01v8 w='W_ld2a' l='L_ld2' m=4 mult=4
XM2_ld2 s2_1 m2_1 vss vss sky130_fd_pr__nfet_01v8 w='W_ld2b' l='L_ld2' m=4 mult=4
XM2_2n vout s2_1 vss vss sky130_fd_pr__nfet_01v8 w='W_out2' l=0.5 m=8 mult=8
XM2_2p vout pbias vdd vdd sky130_fd_pr__pfet_01v8 w='W_out2' l=0.8 m=8 mult=8
Rz2 s2_1 rc2 1.2k
Cc2 rc2 vout 'C_c2'
.ends prism_biquad
"""
    variables = (
        DesignVar("W_in1p", 1.5, 20.0, log=True, kind="W", role="ota1_in_p"),
        DesignVar("W_in1n", 1.5, 20.0, log=True, kind="W", role="ota1_in_n"),
        DesignVar("L_in1", 0.3, 2.0, log=True, kind="L", role="ota1_in"),
        DesignVar("W_ld1a", 1.5, 20.0, log=True, kind="W", role="ota1_ld_a"),
        DesignVar("W_ld1b", 1.5, 20.0, log=True, kind="W", role="ota1_ld_b"),
        DesignVar("L_ld1", 0.3, 2.0, log=True, kind="L", role="ota1_ld"),
        DesignVar("W_out1", 3.0, 24.0, log=True, kind="W", role="ota1_out"),
        DesignVar("C_c1", 0.2e-12, 2.5e-12, log=True, kind="C", role="ota1_comp"),
        DesignVar("W_in2p", 1.5, 20.0, log=True, kind="W", role="ota2_in_p"),
        DesignVar("W_in2n", 1.5, 20.0, log=True, kind="W", role="ota2_in_n"),
        DesignVar("L_in2", 0.3, 2.0, log=True, kind="L", role="ota2_in"),
        DesignVar("W_ld2a", 1.5, 20.0, log=True, kind="W", role="ota2_ld_a"),
        DesignVar("W_ld2b", 1.5, 20.0, log=True, kind="W", role="ota2_ld_b"),
        DesignVar("L_ld2", 0.3, 2.0, log=True, kind="L", role="ota2_ld"),
        DesignVar("W_out2", 3.0, 24.0, log=True, kind="W", role="ota2_out"),
        DesignVar("C_c2", 0.2e-12, 2.5e-12, log=True, kind="C", role="ota2_comp"),
        DesignVar("I_bias", 3.0e-6, 26.0e-6, log=True, kind="I", role="bias"),
        DesignVar("R_1", 5.0e3, 60.0e3, log=True, kind="R", role="inv_res"),
        DesignVar("R_f", 2.5e3, 30.0e3, log=True, kind="R", role="mfb_rf"),
        DesignVar("R_q", 1.5e3, 25.0e3, log=True, kind="R", role="mfb_rq"),
        DesignVar("C_1", 1.5e-12, 18.0e-12, log=True, kind="C", role="mfb_c1"),
        DesignVar("C_2", 0.4e-12, 8.0e-12, log=True, kind="C", role="mfb_c2"),
    )
    specs = (
        SpecTarget("dc_gain_err_db", "le", 0.8, 0.8),       # |G_dc - 0 dB| <= 0.8 dB
        SpecTarget("f3db_lo_hz", "ge", 1.55e6, 0.5e6),      # f_-3dB >= 1.55 MHz
        SpecTarget("f3db_hi_hz", "le", 2.55e6, 0.5e6),      # f_-3dB <= 2.55 MHz (centered at 2.0 MHz)
        SpecTarget("peaking_db", "le", 1.4, 1.4),           # Passband peaking <= 1.4 dB
        SpecTarget("atten_20m_db", "ge", 32.0, 8.0),        # Stopband attenuation @ 20 MHz >= 32 dB
        SpecTarget("vos_abs_v", "le", 8.0e-3, 8.0e-3),      # Output DC offset |V(vout)-Vcm| <= 8 mV
        SpecTarget("power_w", "le", 5.2e-4, 5.2e-4),        # Total dual-OTA filter power <= 520 uW
    )
    return PrismTask(
        name="biquad_filter",
        suite="suite_b",
        split="heldout",
        family="biquad_filter",
        pdk="sky130",
        subckt="prism_biquad",
        netlist_text=nl_text,
        defaults_text="",
        variables=variables,
        specs=specs,
        objective="power_w",
        objective_scale=5.2e-4,
        vdd_nom=1.8,
        vdd_scales=(0.94, 1.0, 1.06),
        cload=1.0e-12,
        vcm_ratio=0.28,
        topology_summary="SKY130 Continuous-Time Dual-OTA Multiple-Feedback (MFB) 2 MHz Active-RC Low-Pass Biquad Filter.",
        symmetry_orbits=extract_symmetry_orbits(nl_text, variables),
    )


# ---------------------------------------------------------------------------
# Public Registry
# ---------------------------------------------------------------------------
SUITE_A_NAMES = ("smc", "nmcnr", "nmcf", "affc2", "acbc", "pfc", "dfcfc1", "dfcfc2", "cfcc")
SUITE_B_NAMES = ("ldo", "bandgap", "folded_cascode", "miller_ota", "comparator", "biquad_filter")
SUITE_C_NAMES = ("fc_ptm45", "miller_ptm45", "comp_ptm22")
ALL_TASK_NAMES = SUITE_A_NAMES + SUITE_B_NAMES + SUITE_C_NAMES


def get_task(name: str) -> PrismTask:
    if name in _ANALOGGYM_AMPS:
        return _build_analoggym_amp(name)
    if name == "ldo":
        return _build_ldo_task()
    if name == "bandgap":
        return _build_bandgap_task()
    if name == "folded_cascode":
        return _build_folded_cascode_task("sky130")
    if name == "miller_ota":
        return _build_miller_ota_task("sky130")
    if name == "comparator":
        return _build_comparator_task("sky130")
    if name == "biquad_filter":
        return _build_biquad_filter_task()
    if name == "fc_ptm45":
        return _build_folded_cascode_task("ptm45")
    if name == "miller_ptm45":
        return _build_miller_ota_task("ptm45")
    if name == "comp_ptm22":
        return _build_comparator_task("ptm22")
    raise KeyError(f"unknown PRISM benchmark task {name!r}; valid: {ALL_TASK_NAMES}")
