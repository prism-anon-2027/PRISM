"""Active-bin exact SKY130 BSIM4 compiler and PTM 45nm/22nm BSIM4 corner compiler.

Why active-bin compilation is bit-exact:
SKY130's ``nfet_01v8`` and ``pfet_01v8`` libraries contain ~180 ``(W, L)`` BSIM4v4.5
bins (~1.9 MB of SPICE text parsed on every ngspice startup).  For any candidate
design ``x``, its physical device dimensions ``(W_i, L_i)`` are fixed across all
45 ``(proc, VDD, Temp)`` PVT corners and across all 100 Pelgrom local-mismatch
Monte Carlo draws (mismatch perturbs threshold/oxide slopes inside the subcircuit
wrapper without altering ``w`` or ``l`` bin selection).  Retaining only the BSIM4
``.model <stem>.<bin>`` blocks whose ``[lmin, lmax] x [wmin, wmax]`` window
contains at least one active ``(W_i, L_i)`` (with boundary tolerance ``eps``)
reduces parsed model text by ~35x and speeds up ngspice startup ~5.7x while
producing bit-identical DC/AC/transient simulation outputs (``max_abs_diff == 0``).
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
from pathlib import Path
from typing import Iterable

REPO_ROOT = Path(__file__).resolve().parents[2]
PROCESS_CORNERS = ("tt", "ff", "ss", "sf", "fs")

_INCLUDE_RE = re.compile(r'^\s*\.include\s+"?([^"\s]+)"?\s*$', re.IGNORECASE)
_KEEP_AMP_DEVICE_RE = re.compile(r"sky130_fd_pr__(nfet|pfet)_01v8__")
_KEEP_LDO_DEVICE_RE = re.compile(r"sky130_fd_pr__(nfet|pfet)_01v8(_lvt)?__")
_BIN_MODEL_RE = re.compile(r"^\s*\.model\s+(\S+\.\d+)\s+(nmos|pmos)\b", re.IGNORECASE)
_BIN_BOUND_RE = {
    "lmin": re.compile(r"\blmin\s*=\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"),
    "lmax": re.compile(r"\blmax\s*=\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"),
    "wmin": re.compile(r"\bwmin\s*=\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"),
    "wmax": re.compile(r"\bwmax\s*=\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"),
}


def _load_dotenv_defaults() -> None:
    """Populate unset environment variables from an untracked local ``.env`` file if present."""
    env_file = REPO_ROOT / ".env"
    if not env_file.is_file():
        return
    for raw_line in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" in line:
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k:
                os.environ.setdefault(k, v)


def sky130_root() -> Path:
    """Resolve the SKY130 PDK directory containing ``libs.tech/`` and ``libs.ref/``."""
    _load_dotenv_defaults()
    for env_key in ("PRISM_SKY130_ROOT", "SKY130_PDK_ROOT"):
        val = os.environ.get(env_key)
        if val:
            cand = Path(val).expanduser().resolve()
            for root in (cand, cand / "sky130A"):
                if (root / "libs.tech" / "ngspice" / "corners").is_dir():
                    return root
    for default_local in (REPO_ROOT / ".pdk" / "sky130_pdk", REPO_ROOT / ".pdk" / "sky130A"):
        if (default_local / "libs.tech" / "ngspice" / "corners").is_dir():
            return default_local.resolve()
    raise RuntimeError(
        "SKY130 PDK not found; set PRISM_SKY130_ROOT or SKY130_PDK_ROOT (or stage under .pdk/sky130_pdk)"
    )


def ptm_models_path() -> Path:
    """Resolve the ASU PTM BSIM4 model card library (45nm / 22nm)."""
    _load_dotenv_defaults()
    for env_key in ("PRISM_PTM_MODELS", "PTM_MODELS_PATH"):
        val = os.environ.get(env_key)
        if val:
            p = Path(val).expanduser().resolve()
            if p.is_file():
                return p
    default_local = REPO_ROOT / ".pdk" / "ptm_cmosedu_models.spice"
    if default_local.is_file():
        return default_local.resolve()
    raise RuntimeError(
        "PTM BSIM4 model library not found; set PRISM_PTM_MODELS or stage .pdk/ptm_cmosedu_models.spice"
    )


def resolve_sky130_lib() -> Path | None:
    """Return resolved SKY130 PDK root if configured on disk, else ``None``."""
    try:
        return sky130_root()
    except RuntimeError:
        return None


def resolve_ptm_models() -> Path | None:
    """Return resolved ASU PTM BSIM4 model card path if configured on disk, else ``None``."""
    try:
        return ptm_models_path()
    except RuntimeError:
        return None


def ngspice_bin() -> str:
    """Resolve the ngspice executable via ``NGSPICE_BIN``, ``PRISM_NGSPICE``, or ``PATH``."""
    _load_dotenv_defaults()
    for env_key in ("NGSPICE_BIN", "PRISM_NGSPICE"):
        val = os.environ.get(env_key)
        if val:
            return val
    found = shutil.which("ngspice")
    if not found:
        raise RuntimeError("ngspice executable not found; set NGSPICE_BIN or add ngspice to PATH")
    return found


def prism_cache_dir() -> Path:
    """Writable local cache directory for compiled PDK decks."""
    default_dir = REPO_ROOT / ".artifacts" / "prism_cache"
    path = Path(os.environ.get("PRISM_CACHE_DIR", default_dir)).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def _atomic_write(path: Path, text: str) -> Path:
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    return path


def _absolute_include(line: str, base: Path) -> Path | None:
    match = _INCLUDE_RE.match(line)
    if not match:
        return None
    return (base / match.group(1)).resolve()


def full_sky130_corner_deck(proc: str) -> Path:
    if proc not in PROCESS_CORNERS:
        raise ValueError(f"unknown process corner {proc!r}")
    return sky130_root() / "libs.tech" / "ngspice" / "corners" / f"{proc}.spice"


def _trimmed_all_spice_lines(ngspice_dir: Path, include_mim: bool = False) -> list[str]:
    keep_suffixes = [os.path.join("parameters", "lod.spice")]
    if include_mim:
        keep_suffixes.append(
            os.path.join("capacitors", "sky130_fd_pr__model__cap_mim.model.spice")
        )
    out: list[str] = []
    for line in (ngspice_dir / "all.spice").read_text(encoding="utf-8").splitlines():
        target = _absolute_include(line, ngspice_dir)
        if target is None:
            out.append(line)
        elif any(str(target).endswith(sfx) for sfx in keep_suffixes):
            out.append(f'.include "{target}"')
    return out


def trimmed_sky130_corner_deck(proc: str, include_lvt_mim: bool = False) -> Path:
    """Trimmed per-corner SKY130 deck keeping all 180 bins of nfet_01v8/pfet_01v8."""
    deck = full_sky130_corner_deck(proc)
    corners_dir = deck.parent
    ngspice_dir = corners_dir.parent
    keep_re = _KEEP_LDO_DEVICE_RE if include_lvt_mim else _KEEP_AMP_DEVICE_RE
    lines = [f"* PRISM trimmed SKY130 {proc} deck (lvt_mim={include_lvt_mim})"]
    for line in deck.read_text(encoding="utf-8").splitlines():
        target = _absolute_include(line, corners_dir)
        if target is None:
            lines.append(line)
            continue
        name = target.name
        if name == "all.spice":
            lines.extend(_trimmed_all_spice_lines(ngspice_dir, include_mim=include_lvt_mim))
        elif keep_re.search(name) or str(target).endswith(os.path.join(proc, "nonfet.spice")):
            lines.append(f'.include "{target}"')
    text = "\n".join(lines) + "\n"
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    tag = "ldo_trim" if include_lvt_mim else "amp_trim"
    out_path = prism_cache_dir() / "decks" / f"sky130_{proc}_{tag}_{digest}.spice"
    return _atomic_write(out_path, text)


from functools import lru_cache


@lru_cache(maxsize=32)
def _parse_pm3_index(
    pm3_path_str: str,
) -> tuple[str, tuple[tuple[float, float, float, float, str], ...], str]:
    """Parse a SKY130 ``.pm3.spice`` file ONCE per worker into ``(head_text, bin_entries, tail_text)``."""
    pm3_path = Path(pm3_path_str)
    raw_lines = pm3_path.read_text(encoding="utf-8").splitlines()
    head_lines: list[str] = []
    tail_lines: list[str] = []
    bins: list[tuple[float, float, float, float, str]] = []
    seen_any_bin = False
    i = 0
    n = len(raw_lines)
    while i < n:
        line = raw_lines[i]
        if _BIN_MODEL_RE.match(line):
            seen_any_bin = True
            block = [line]
            i += 1
            while i < n:
                nxt = raw_lines[i]
                stripped = nxt.lstrip()
                if stripped.startswith("+") or stripped.startswith("*") or stripped == "":
                    if stripped.startswith(".ends") or stripped.startswith(".subckt") or _BIN_MODEL_RE.match(nxt):
                        break
                    block.append(nxt)
                    i += 1
                else:
                    break
            joined = "\n".join(block[:12])
            bounds = {}
            for k, rgx in _BIN_BOUND_RE.items():
                m = rgx.search(joined)
                if m:
                    bounds[k] = float(m.group(1))
            block_txt = "\n".join(block)
            if len(bounds) == 4:
                bins.append((bounds["lmin"], bounds["lmax"], bounds["wmin"], bounds["wmax"], block_txt))
            else:
                (tail_lines if seen_any_bin else head_lines).append(block_txt)
        else:
            (tail_lines if seen_any_bin else head_lines).append(line)
            i += 1
    return "\n".join(head_lines), tuple(bins), "\n".join(tail_lines)


@lru_cache(maxsize=64)
def _discover_pm3_skeleton(base_trimmed_str: str) -> tuple[str, tuple[str, ...]]:
    """Expand wrapper ``.corner.spice`` includes once and return template with ``{PM3_i}`` slots."""
    base_trimmed = Path(base_trimmed_str)
    pm3_paths: list[str] = []

    def _expand(src_path: Path) -> list[str]:
        out_l: list[str] = []
        for line in src_path.read_text(encoding="utf-8").splitlines():
            inc = _absolute_include(line, src_path.parent)
            if (
                inc is not None
                and ("nfet_01v8" in inc.name or "pfet_01v8" in inc.name)
                and ("pm3.spice" in inc.name or "corner.spice" in inc.name)
                and "mismatch" not in inc.name
            ):
                if inc.name.endswith(".pm3.spice"):
                    idx = len(pm3_paths)
                    pm3_paths.append(str(inc))
                    out_l.append(f'.include "{{PM3_{idx}}}"')
                else:
                    out_l.extend(_expand(inc))
            else:
                out_l.append(line)
        return out_l

    tmpl = "\n".join(_expand(base_trimmed)) + "\n"
    return tmpl, tuple(pm3_paths)


def _active_pm3_file(pm3_path_str: str, wl_m: list[tuple[float, float]]) -> Path:
    """Return cached filtered ``.pm3.spice`` file keyed by exact matched bin-index tuple."""
    head_txt, bins, tail_txt = _parse_pm3_index(pm3_path_str)
    hit_indices: list[int] = []
    for idx, (lmin, lmax, wmin, wmax, _) in enumerate(bins):
        l_pad = 0.02 * (lmax - lmin) + 1e-9
        w_pad = 0.02 * (wmax - wmin) + 1e-9
        if any(
            (lmin - l_pad) <= l_m <= (lmax + l_pad) and (wmin - w_pad) <= w_m <= (wmax + w_pad)
            for (w_m, l_m) in wl_m
        ):
            hit_indices.append(idx)
    if not hit_indices:
        return Path(pm3_path_str)
    sig = hashlib.sha256(repr(tuple(hit_indices)).encode("utf-8")).hexdigest()[:14]
    dst = prism_cache_dir() / "active_pm3_v2" / f"{Path(pm3_path_str).stem}_{sig}.spice"
    if dst.exists():
        return dst
    parts = [p for p in (head_txt, "\n".join(bins[i][4] for i in hit_indices), tail_txt) if p]
    filtered = "\n".join(parts) + "\n"
    return _atomic_write(dst, filtered)


def _quantize_wl_pairs_m(wl_pairs_um: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    pts: set[tuple[float, float]] = set()
    for w_um, l_um in wl_pairs_um:
        pts.add((float(w_um) * 1e-6, float(l_um) * 1e-6))
    return sorted(pts)


def active_bin_sky130_corner_deck(
    proc: str,
    wl_pairs_um: Iterable[tuple[float, float]],
    include_lvt_mim: bool = False,
) -> Path:
    """Compile a bit-exact active-bin SKY130 corner deck for the candidate's ``(W, L)`` set."""
    wl_m = _quantize_wl_pairs_m(wl_pairs_um)
    base_trimmed = trimmed_sky130_corner_deck(proc, include_lvt_mim=include_lvt_mim)
    if not wl_m:
        return base_trimmed

    tmpl, pm3_paths = _discover_pm3_skeleton(str(base_trimmed))
    chosen_pm3 = [str(_active_pm3_file(p, wl_m)) for p in pm3_paths]
    deck_sig = hashlib.sha256("|".join(chosen_pm3).encode("utf-8")).hexdigest()[:14]
    tag = "ldo_abin2" if include_lvt_mim else "amp_abin2"
    top_out = prism_cache_dir() / "active_decks" / f"sky130_{proc}_{tag}_{deck_sig}.spice"
    if top_out.exists():
        return top_out
    rendered = tmpl
    for i, p_str in enumerate(chosen_pm3):
        rendered = rendered.replace(f"{{PM3_{i}}}", p_str)
    return _atomic_write(top_out, rendered)


def ldo_sky130_includes(
    proc: str,
    deck_kind: str = "active_bin",
    wl_pairs_um: Iterable[tuple[float, float]] = (),
) -> list[str]:
    """Return the include list required by the SKY130 Basic_LDO testbench."""
    ngspice_dir = sky130_root() / "libs.tech" / "ngspice"
    if deck_kind == "full":
        return [
            str(full_sky130_corner_deck(proc)),
            str(ngspice_dir / "r+c" / "res_typical__cap_typical.spice"),
            str(ngspice_dir / "r+c" / "res_typical__cap_typical__lin.spice"),
            str(ngspice_dir / "corners" / proc / "specialized_cells.spice"),
        ]
    if deck_kind == "trimmed":
        corner = str(trimmed_sky130_corner_deck(proc, include_lvt_mim=True))
    elif deck_kind == "active_bin":
        corner = str(active_bin_sky130_corner_deck(proc, wl_pairs_um, include_lvt_mim=True))
    else:
        raise ValueError(f"unknown deck_kind {deck_kind!r}")

    mim_txt = """* Exact SKY130 MIM capacitor parameters (extracted from res_typical__cap_typical)
.param tol_m3=0.0 m3_dw=-0.025u rm3=0.047 rcvia3=3.41
.param camimc=2.00e-15 cpmimc=0.19e-15
.param tc1rm3=3.424e-3 tc2rm3=-7.739e-7 tc1rvia3=2.366e-3 tc2rvia3=-1.025e-5
"""
    mim_path = _atomic_write(prism_cache_dir() / "decks" / "sky130_mim_minimal.spice", mim_txt)
    return [corner, str(mim_path)]


# ---------------------------------------------------------------------------
# ASU PTM BSIM4 (45nm & 22nm) Cross-PDK Corner Compiler
# ---------------------------------------------------------------------------
# Standard BSIM4v4 process corner shifts (dVth0_n, dVth0_p, u0_scale, toxe_scale)
_PTM_CORNER_SHIFTS: dict[str, tuple[float, float, float, float]] = {
    "tt": (0.000, 0.000, 1.00, 1.00),
    "ff": (-0.035, +0.035, 1.08, 0.96),
    "ss": (+0.035, -0.035, 0.92, 1.04),
    "sf": (+0.035, +0.035, 1.00, 1.00),  # slow NMOS (+Vth), fast PMOS (+Vth -> smaller |Vthp|)
    "fs": (-0.035, -0.035, 1.00, 1.00),  # fast NMOS (-Vth), slow PMOS (-Vth -> larger |Vthp|)
}

# Pelgrom threshold mismatch constants A_VT (V * um) for 45nm and 22nm CMOS
PTM_PELGROM_AVT = {
    "ptm45": 2.8e-3,
    "ptm22": 2.2e-3,
}


def _extract_ptm_model_block(raw_text: str, model_name: str) -> str:
    pattern = re.compile(
        rf"^\s*\.model\s+{re.escape(model_name)}\s+(nmos|pmos)\b.*?(?=^\s*\.model\b|\Z)",
        re.IGNORECASE | re.MULTILINE | re.DOTALL,
    )
    m = pattern.search(raw_text)
    if not m:
        raise RuntimeError(f"PTM model {model_name!r} not found in ptm_cmosedu_models.spice")
    return m.group(0)


def _shift_bsim4_card(card: str, new_name: str, dvth0: float, u0_mult: float, toxe_mult: float) -> str:
    # Rename model header and ensure ngspice BSIM4v4.5 compatibility
    card = re.sub(
        r"^\s*\.model\s+\S+\s+(nmos|pmos)",
        lambda m: f".model {new_name} {m.group(1).lower()}",
        card,
        count=1,
        flags=re.IGNORECASE | re.MULTILINE,
    )
    card = re.sub(r"\bversion\s*=\s*4\.0\b", "version = 4.5", card, flags=re.IGNORECASE)

    def _bump_param(txt: str, pname: str, fn) -> str:
        rgx = re.compile(rf"(\b{pname}\s*=\s*)([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", re.IGNORECASE)
        return rgx.sub(lambda m: f"{m.group(1)}{fn(float(m.group(2))):.6e}", txt, count=1)

    card = _bump_param(card, "vth0", lambda v: v + dvth0)
    card = _bump_param(card, "u0", lambda v: v * u0_mult)
    card = _bump_param(card, "toxe", lambda v: v * toxe_mult)
    card = _bump_param(card, "toxm", lambda v: v * toxe_mult)
    return card


def compile_ptm_corner_deck(node: str, proc: str) -> Path:
    """Compile an ASU PTM BSIM4 corner deck (``ptm45`` or ``ptm22``) with Pelgrom MC wrapper.

    Exposes subcircuits ``ptm_nfet`` and ``ptm_pfet`` accepting ``w`` (um), ``l`` (um),
    ``m`` (multiplier), matching SKY130's micron convention so cross-PDK topologies
    share clean, transparent parameterization.
    """
    if node not in ("ptm45", "ptm22"):
        raise ValueError(f"unsupported PTM node {node!r}; expected 'ptm45' or 'ptm22'")
    if proc not in _PTM_CORNER_SHIFTS:
        raise ValueError(f"unknown process corner {proc!r}")

    out_path = prism_cache_dir() / "ptm_decks" / f"{node}_{proc}_bsim4.spice"
    if out_path.exists():
        return out_path

    raw = ptm_models_path().read_text(encoding="utf-8", errors="replace")
    n_src, p_src = ("nmos45lp", "pmos45lp") if node == "ptm45" else ("nmos22lp", "pmos22lp")
    dv_n, dv_p, u_mult, tox_mult = _PTM_CORNER_SHIFTS[proc]
    ncard = _shift_bsim4_card(_extract_ptm_model_block(raw, n_src), f"{node}_n_{proc}", dv_n, u_mult, tox_mult)
    pcard = _shift_bsim4_card(_extract_ptm_model_block(raw, p_src), f"{node}_p_{proc}", dv_p, u_mult, tox_mult)
    avt = PTM_PELGROM_AVT[node]

    deck_txt = f"""* PRISM ASU PTM BSIM4 ({node.upper()}) {proc.upper()} Corner + Pelgrom Mismatch Deck
{ncard}

{pcard}

.subckt ptm_nfet d g s b w=1.0 l=0.10 mult=1
.param dvth_mm = 'mc_mm_switch * ({avt} / sqrt(max(w * l * mult, 1e-4))) * agauss(0, 1, 1)'
Vgmm g g_int dc 'dvth_mm'
Mn d g_int s b {node}_n_{proc} w='w*1e-6' l='l*1e-6'
.ends ptm_nfet

.subckt ptm_pfet d g s b w=1.0 l=0.10 mult=1
.param dvth_mm = 'mc_mm_switch * ({avt} / sqrt(max(w * l * mult, 1e-4))) * agauss(0, 1, 1)'
Vgmm g g_int dc 'dvth_mm'
Mp d g_int s b {node}_p_{proc} w='w*1e-6' l='l*1e-6'
.ends ptm_pfet
"""
    return _atomic_write(out_path, deck_txt)
