"""Standalone Cross-Platform Pure-CPU Verification & Table Exactness Audit for PRISM.

Executes in <60s on pure CPU with zero API keys, zero PDK installation, and zero network access:
  1. Stage 1 — Cryptographic Integrity, Syntax & Zero-Leakage Check
  2. Stage 2 — Raw JSONL (1,200 Records / 1,098 Unique Runs) -> Paper Table Exactness Audit
  3. Stage 3 — CPU Mathematical & Algorithmic Invariants (Proposition 1, Co-Kriging, Theorem 1 Martingale, Waveforms)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import py_compile
import re
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
warnings.filterwarnings("ignore")
for _thr in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_thr, "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def stage1_integrity_and_zero_leakage() -> dict[str, Any]:
    import yaml

    pdf_p = ROOT / "PRISM_Technical_Report.pdf"
    assert pdf_p.is_file() and pdf_p.stat().st_size > 100_000, "Missing or empty PRISM_Technical_Report.pdf"

    # 1a. Verify SHA256SUMS.txt (all present entries)
    sha_p = ROOT / "SHA256SUMS.txt"
    sha_verified = 0
    if sha_p.is_file():
        for raw_ln in sha_p.read_text(encoding="utf-8").splitlines():
            ln = raw_ln.strip()
            if not ln or ln.startswith("#"):
                continue
            parts = ln.split("  ", 1)
            if len(parts) == 2 and len(parts[0]) == 64:
                exp_h, rel = parts
                if rel == "SHA256SUMS.txt":
                    continue
                fp = ROOT / rel
                assert fp.is_file(), f"Missing file listed in SHA256SUMS.txt: {rel}"
                act_h = _sha256(fp.read_bytes())
                assert act_h == exp_h, f"SHA-256 mismatch on {rel}: expected {exp_h}, got {act_h}"
                sha_verified += 1

    # 1b. Verify CRLF-normalized DATA_SHA256SUMS.txt across all 8 outputs/prism/** files
    dsha_p = ROOT / "DATA_SHA256SUMS.txt"
    assert dsha_p.is_file(), "Missing DATA_SHA256SUMS.txt"
    data_verified = 0
    for raw_ln in dsha_p.read_text(encoding="utf-8").splitlines():
        ln = raw_ln.strip()
        if not ln or ln.startswith("#"):
            continue
        parts = ln.split()
        assert len(parts) == 3, f"Malformed DATA_SHA256SUMS line: {ln}"
        exp_h, exp_sz_s, rel = parts[0], parts[1], parts[2]
        fp = ROOT / rel
        assert fp.is_file(), f"Missing campaign output file: {rel}"
        lf_bytes = fp.read_bytes().replace(b"\r\n", b"\n")
        assert len(lf_bytes) == int(exp_sz_s), f"Normalized byte size mismatch on {rel}"
        assert _sha256(lf_bytes) == exp_h, f"Normalized SHA-256 mismatch on {rel}"
        data_verified += 1
    assert data_verified == 8, f"Expected 8 outputs/prism/** entries in DATA_SHA256SUMS.txt, got {data_verified}"

    # 1c. Verify configs/pvtgate/specs.yaml and templates/netlist/analoggym/**
    specs_p = ROOT / "configs/pvtgate/specs.yaml"
    assert specs_p.is_file(), "Missing configs/pvtgate/specs.yaml"
    specs_doc = yaml.safe_load(specs_p.read_text(encoding="utf-8"))
    assert "circuits" in specs_doc and len(specs_doc["circuits"]) >= 9

    tpl_files = [f for f in (ROOT / "templates/netlist/analoggym").rglob("*") if f.is_file()]
    assert len(tpl_files) >= 20, f"Expected >=20 AnalogGym template files, found {len(tpl_files)}"

    # 1d. Syntax-verify all staged .py files via py_compile (writing zero __pycache__ inside repo) and verify test imports
    import importlib

    py_files = sorted(f for f in ROOT.rglob("*.py") if ".git" not in f.parts and "__pycache__" not in f.parts)
    with tempfile.TemporaryDirectory() as tmpd:
        cbin = os.path.join(tmpd, "syntax_check.bin")
        for pyf in py_files:
            py_compile.compile(str(pyf), cfile=cbin, doraise=True)
    importlib.import_module("tests.unit.test_prism_core")

    # 1e. Zero-leakage scan across packaged text files (generic academic-email, user-home, and TeX-banner patterns)
    generic_leak_rx = re.compile(
        r"(@[a-z0-9_-]+\.edu\b|/(?:Users|home)/[a-z0-9._-]+\b|[a-z]:\\Users\\[a-z0-9._-]+\b|PTEX\.Fullbanner)",
        re.I,
    )
    scanned = 0
    for f in sorted(ROOT.rglob("*")):
        if not f.is_file() or ".git" in f.parts or "__pycache__" in f.parts or f.name == "verify_artifact.py":
            continue
        if f.suffix.lower() in {".py", ".md", ".toml", ".txt", ".yaml", ".yml", ".json"}:
            scanned += 1
            txt_s = f.read_text(encoding="utf-8", errors="ignore")
            m_lk = generic_leak_rx.search(txt_s)
            assert m_lk is None, f"Forbidden leak token {m_lk.group(0)!r} found in {f.relative_to(ROOT)}"

    return {
        "sha256_entries_verified": sha_verified,
        "data_sha256_files_verified": data_verified,
        "analoggym_templates_verified": len(tpl_files),
        "py_files_compiled": len(py_files),
        "text_files_scanned": scanned,
    }


def _summarize_variant_group(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    import numpy as np

    variants = sorted({r["variant"] for r in rows})
    out: dict[str, dict[str, Any]] = {}
    for v in variants:
        vr = [r for r in rows if r["variant"] == v]
        mc_vals = [r["pelgrom_mc"]["yield_pct"] for r in vr if r.get("pelgrom_mc") and "yield_pct" in r["pelgrom_mc"]]
        close_sims = [r["sims_at_first_close"] if r["sims_at_first_close"] is not None else r["total_charged_sims"] for r in vr]
        certs = [r["final_certificate"] for r in vr if r.get("final_certificate")]
        entry: dict[str, Any] = {
            "n_runs": len(vr),
            "closure_pct": round(100.0 * float(np.mean([r["closed_45pvt"] for r in vr])), 2),
            "fom_mean": round(float(np.mean([r["best_fom"] for r in vr])), 4),
            "fom_std": round(float(np.std([r["best_fom"] for r in vr])), 4),
            "worst_margin_mean": round(float(np.mean([r["best_worst_margin"] for r in vr])), 4),
            "sims_at_close_mean": round(float(np.mean(close_sims)), 1),
            "anytime_fom_auc_mean": round(float(np.mean([r["anytime_fom_auc"] for r in vr])), 4),
            "wall_clock_s_mean": round(float(np.mean([r["wall_clock_s"] for r in vr])), 2),
            "spice_s_mean": round(float(np.mean([r["spice_s"] for r in vr])), 2),
            "ngspice_invocations_mean": round(float(np.mean([r["ngspice_invocations"] for r in vr])), 1),
            "audit_sims_mean": round(float(np.mean([r["audit_sims"] for r in vr])), 1),
            "pelgrom_yield_pct_mean": round(float(np.mean(mc_vals)), 2) if mc_vals else None,
        }
        if certs:
            u_vals = [float(c["prism_u_fpr"]) for c in certs if c.get("prism_u_fpr") is not None]
            fr_vals = [min(1.0, max(0.0, float(c["freedman_u_fpr"]))) for c in certs if c.get("freedman_u_fpr") is not None]
            sh_vals = [
                float(c.get("shadow_true_fpr", c.get("shadow_realized_fpr")))
                for c in certs
                if c.get("shadow_true_fpr", c.get("shadow_realized_fpr")) is not None
            ]
            active_certs = [c for c in certs if int(c.get("n_unescalated_tp", 0)) > 0]
            if u_vals:
                entry["prism_u_fpr_mean"] = round(float(np.mean(u_vals)), 4)
            if fr_vals:
                entry["freedman_u_fpr_mean"] = round(float(np.mean(fr_vals)), 4)
            if sh_vals:
                entry["shadow_realized_fpr_mean"] = round(float(np.mean(sh_vals)), 4)
                entry["shadow_breach_gt_005_pct"] = round(100.0 * float(np.mean([x > 0.05 for x in sh_vals])), 2)
            entry["active_gate_n_runs"] = len(active_certs)
            if active_certs:
                entry["active_prism_u_fpr_mean"] = round(float(np.mean([float(c["prism_u_fpr"]) for c in active_certs])), 4)
                entry["active_freedman_u_fpr_mean"] = round(
                    float(np.mean([min(1.0, max(0.0, float(c["freedman_u_fpr"]))) for c in active_certs])), 4
                )
                act_sh = [
                    float(c.get("shadow_true_fpr", c.get("shadow_realized_fpr")))
                    for c in active_certs
                    if c.get("shadow_true_fpr", c.get("shadow_realized_fpr")) is not None
                ]
                if act_sh:
                    entry["active_shadow_realized_fpr_mean"] = round(float(np.mean(act_sh)), 4)
        out[v] = entry
    return out


def _assert_trees_match(a: Any, b: Any, path: str = "root") -> int:
    checked = 0
    if isinstance(a, dict):
        assert isinstance(b, dict) and set(a.keys()) == set(b.keys()), f"Key mismatch at {path}: {set(a) ^ set(b)}"
        for k in sorted(a.keys()):
            checked += _assert_trees_match(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b), f"List length mismatch at {path}"
        for i, (va, vb) in enumerate(zip(a, b)):
            checked += _assert_trees_match(va, vb, f"{path}[{i}]")
    elif isinstance(a, float) or isinstance(b, float):
        assert abs(float(a) - float(b)) <= 1e-7, f"Float discrepancy at {path}: {a} vs {b}"
        checked += 1
    else:
        assert a == b, f"Value discrepancy at {path}: {a!r} vs {b!r}"
        checked += 1
    return checked


def stage2_jsonl_to_table_exactness() -> dict[str, Any]:
    import numpy as np
    from scipy.stats import wilcoxon

    out_root = ROOT / "outputs/prism"
    tracked_summary = json.loads((out_root / "summary_tables.json").read_text(encoding="utf-8"))

    b1_rows = _load_jsonl(out_root / "b1_main/runs.jsonl")
    b2_rows = _load_jsonl(out_root / "b2_ablations/runs.jsonl")
    b3_rows = _load_jsonl(out_root / "b3_backbones/runs.jsonl")
    b4_rows = _load_jsonl(out_root / "b4_scaling_transfer/runs.jsonl")
    b5_rows = _load_jsonl(out_root / "b5_cross_pdk_parasitics/runs.jsonl")
    par_list = json.loads((out_root / "b5_cross_pdk_parasitics/parasitic_sweep.json").read_text(encoding="utf-8"))

    assert (len(b1_rows), len(b2_rows), len(b3_rows), len(b4_rows), len(b5_rows)) == (405, 252, 90, 348, 105)
    total_records = len(b1_rows) + len(b2_rows) + len(b3_rows) + len(b4_rows) + len(b5_rows)
    hydrated_cnt = sum(1 for r in (b3_rows + b4_rows) if (r.get("meta") or {}).get("hydrated_from") == "B1")
    unique_runs = total_records - hydrated_cnt
    assert total_records == 1200 and hydrated_cnt == 102 and unique_runs == 1098
    assert len(par_list) == 432

    # Recompute B1_main, B1_per_task, B2..B5, and B5_parasitic_sweep from scratch
    recomp: dict[str, Any] = {}
    methods = sorted({r["variant"] for r in b1_rows})
    by_m: dict[str, dict[str, Any]] = {}
    for m in methods:
        mr = [r for r in b1_rows if r["variant"] == m]
        sa = [r for r in mr if r["suite"] == "suite_a"]
        sb = [r for r in mr if r["suite"] == "suite_b"]
        mc_vals = [r["pelgrom_mc"]["yield_pct"] for r in mr if r.get("pelgrom_mc") and "yield_pct" in r["pelgrom_mc"]]
        close_sims = [r["sims_at_first_close"] if r["sims_at_first_close"] is not None else r["total_charged_sims"] for r in mr]
        certs = [r["final_certificate"] for r in mr if r.get("final_certificate")]
        u_vals = [float(c["prism_u_fpr"]) for c in certs if c.get("prism_u_fpr") is not None]
        fr_vals = [min(1.0, max(0.0, float(c["freedman_u_fpr"]))) for c in certs if c.get("freedman_u_fpr") is not None]
        active_certs = [c for c in certs if int(c.get("n_unescalated_tp", 0)) > 0]
        by_m[m] = {
            "n_runs": len(mr),
            "closure_all_pct": round(100.0 * float(np.mean([r["closed_45pvt"] for r in mr])), 2),
            "closure_suite_a_pct": round(100.0 * float(np.mean([r["closed_45pvt"] for r in sa])), 2) if sa else 0.0,
            "closure_suite_b_pct": round(100.0 * float(np.mean([r["closed_45pvt"] for r in sb])), 2) if sb else 0.0,
            "fom_mean": round(float(np.mean([r["best_fom"] for r in mr])), 4),
            "fom_std": round(float(np.std([r["best_fom"] for r in mr])), 4),
            "fom_suite_a_mean": round(float(np.mean([r["best_fom"] for r in sa])), 4) if sa else 0.0,
            "fom_suite_b_mean": round(float(np.mean([r["best_fom"] for r in sb])), 4) if sb else 0.0,
            "worst_margin_mean": round(float(np.mean([r["best_worst_margin"] for r in mr])), 4),
            "obj_norm_closed_median": round(
                float(np.median([r["best_objective_norm"] for r in mr if r["closed_45pvt"]]))
                if any(r["closed_45pvt"] for r in mr)
                else 20.0,
                4,
            ),
            "sims_at_close_mean": round(float(np.mean(close_sims)), 1),
            "anytime_fom_auc_mean": round(float(np.mean([r["anytime_fom_auc"] for r in mr])), 4),
            "anytime_feas_auc_mean": round(float(np.mean([r["anytime_feas_auc"] for r in mr])), 4),
            "wall_clock_s_mean": round(float(np.mean([r["wall_clock_s"] for r in mr])), 2),
            "spice_s_mean": round(float(np.mean([r["spice_s"] for r in mr])), 2),
            "ngspice_invocations_mean": round(float(np.mean([r["ngspice_invocations"] for r in mr])), 1),
            "pelgrom_yield_pct_mean": round(float(np.mean(mc_vals)), 2) if mc_vals else 0.0,
            "prism_u_fpr_mean": round(float(np.mean(u_vals)), 4) if u_vals else None,
            "freedman_u_fpr_mean": round(float(np.mean(fr_vals)), 4) if fr_vals else None,
            "active_gate_n_runs": len(active_certs),
            "active_prism_u_fpr_mean": round(float(np.mean([float(c["prism_u_fpr"]) for c in active_certs])), 4) if active_certs else None,
            "active_freedman_u_fpr_mean": round(
                float(np.mean([min(1.0, max(0.0, float(c["freedman_u_fpr"]))) for c in active_certs])), 4
            ) if active_certs else None,
        }

    prism_map = {(r["task_name"], r["seed"]): r["best_fom"] for r in b1_rows if r["variant"] == "PRISM"}
    all_tasks = sorted({r["task_name"] for r in b1_rows})
    prism_task_mean = {
        t: float(np.mean([r["best_fom"] for r in b1_rows if r["variant"] == "PRISM" and r["task_name"] == t]))
        for t in all_tasks
    }
    raw_pair_pvals: list[tuple[str, float]] = []
    raw_task_pvals: list[tuple[str, float]] = []
    rng_boot = np.random.default_rng(202701)

    for m in methods:
        if m == "PRISM":
            continue
        m_map = {(r["task_name"], r["seed"]): r["best_fom"] for r in b1_rows if r["variant"] == m}
        keys = sorted(set(prism_map) & set(m_map))
        assert len(keys) == 45
        diffs = np.array([prism_map[k] - m_map[k] for k in keys], dtype=float)
        _, pv = wilcoxon(diffs, alternative="greater")
        raw_pair_pvals.append((m, float(pv)))

        m_task_mean = {
            t: float(np.mean([r["best_fom"] for r in b1_rows if r["variant"] == m and r["task_name"] == t]))
            for t in all_tasks
        }
        t_diffs = np.array([prism_task_mean[t] - m_task_mean[t] for t in sorted(all_tasks)], dtype=float)
        _, tpv = wilcoxon(t_diffs, alternative="greater")
        raw_task_pvals.append((m, float(tpv)))

        boot_idx = rng_boot.integers(0, len(t_diffs), size=(10000, len(t_diffs)))
        boot_means = np.mean(t_diffs[boot_idx], axis=1)
        by_m[m]["fom_diff_vs_prism_mean"] = round(float(np.mean(t_diffs)), 4)
        by_m[m]["fom_diff_cluster_ci95"] = [round(float(np.percentile(boot_means, 2.5)), 4), round(float(np.percentile(boot_means, 97.5)), 4)]

    def _holm(p_list: list[tuple[str, float]]) -> dict[str, float]:
        s_list = sorted(p_list, key=lambda kv: kv[1])
        out_h: dict[str, float] = {}
        rmax = 0.0
        cnt = len(s_list)
        for idx_r, (mn, pvr) in enumerate(s_list):
            rmax = max(rmax, min(1.0, pvr * (cnt - idx_r)))
            out_h[mn] = float(rmax)
        return out_h

    hp, ht = _holm(raw_pair_pvals), _holm(raw_task_pvals)
    for m, hm_p in hp.items():
        by_m[m]["p_holm_vs_prism"] = hm_p
        by_m[m]["p_holm_task_cluster_vs_prism"] = ht.get(m, 1.0)
    recomp["B1_main"] = by_m

    recomp["B1_per_task"] = {
        t: {
            m: {
                "closure_pct": round(100.0 * float(np.mean([r["closed_45pvt"] for r in sub])), 2),
                "fom_mean": round(float(np.mean([r["best_fom"] for r in sub])), 4),
                "worst_margin_mean": round(float(np.mean([r["best_worst_margin"] for r in sub])), 4),
            }
            for m in methods
            for sub in [[r for r in b1_rows if r["task_name"] == t and r["variant"] == m]]
            if sub
        }
        for t in all_tasks
    }
    recomp["B2_ablations"] = _summarize_variant_group(b2_rows)
    recomp["B3_backbones"] = _summarize_variant_group(b3_rows)
    recomp["B4_scaling_transfer"] = _summarize_variant_group(b4_rows)
    recomp["B5_cross_pdk"] = _summarize_variant_group(b5_rows)
    recomp["B5_parasitic_sweep"] = {
        m: {
            f"{c_ff:g}fF": {
                "closure_pct": round(100.0 * float(np.mean([p["closed_45pvt"] for p in sub])), 2),
                "worst_margin_mean": round(float(np.mean([p["worst_margin"] for p in sub])), 4),
            }
            for c_ff in sorted({p["c_par_ff"] for p in par_list})
            for sub in [[p for p in par_list if p["method"] == m and p["c_par_ff"] == c_ff]]
        }
        for m in sorted({p["method"] for p in par_list})
    }

    scalars_checked = _assert_trees_match(recomp, tracked_summary)
    return {
        "total_evaluation_records": total_records,
        "unique_closed_loop_runs": unique_runs,
        "hydrated_b1_reference_records": hydrated_cnt,
        "parasitic_sweep_records": len(par_list),
        "summary_scalars_reconciled": scalars_checked,
        "discrepancies": 0,
        "prism_b1_closure_pct": recomp["B1_main"]["PRISM"]["closure_all_pct"],
        "prism_suite_b_closure_pct": recomp["B1_main"]["PRISM"]["closure_suite_b_pct"],
        "prism_b5_cross_pdk_closure_pct": recomp["B5_cross_pdk"]["PRISM"]["closure_pct"],
    }


def stage3_mathematical_and_algorithmic_invariants(with_spice: bool = False) -> dict[str, Any]:
    import numpy as np
    from libs.prism.benchmarks import ALL_TASK_NAMES, get_task
    from libs.prism.cokriging import PrismCoKrigingSurrogate, ShiftRow, compute_optimistic_lcb_objective
    from libs.prism.llm_subspace import synthesize_prism_subspace
    from libs.prism.martingale_gate import MartingaleGateConfig, PrismMartingaleController

    # 3a. Exact idempotent & symmetric projector Pi_O across all 18 tasks
    assert len(ALL_TASK_NAMES) == 18
    for tname in ALL_TASK_NAMES:
        t = get_task(tname)
        grid = t.grid()
        assert len(grid) == 45 and grid[0].proc == "tt" and abs(grid[0].temp - 27.0) < 1e-6
        pi = t.symmetry_projector()
        assert np.allclose(pi.T, pi, atol=1e-12) and np.allclose(pi @ pi, pi, atol=1e-12)
        assert t.orbit_dim == int(round(float(np.trace(pi))))

    # 3b. Proposition 1 in 0-LLM CPU mode: orthonormality, orbit invariance, 1:1 MOSFET matching, and K_XX > 0
    fc = get_task("folded_cascode")
    rng = np.random.default_rng(42)
    pi_fc = fc.symmetry_projector()
    anchor = pi_fc @ rng.uniform(0.2, 0.8, size=fc.dim)
    state = synthesize_prism_subspace(
        task=fc,
        epoch=0,
        anchor_x=anchor,
        anchor_op_telemetry=None,
        corner_margins={},
        history_x=[pi_fc @ rng.uniform(0, 1, size=fc.dim) for _ in range(8)],
        history_fitness=rng.uniform(1.0, 20.0, size=8).tolist(),
        prior_summaries=[],
        llm_client=None,
        ledger=None,
        rng=rng,
        r_target=5,
        gamma_perp=0.18,
    )
    assert np.allclose(state.basis_u.T @ state.basis_u, np.eye(state.r_eff), atol=1e-12)
    assert np.allclose(pi_fc @ state.basis_u, state.basis_u, atol=1e-12)

    pts_xo = []
    for _ in range(25):
        u = rng.uniform(-1.0, 1.0, size=state.r_eff)
        u_perp = rng.uniform(-1.0, 1.0, size=fc.dim)
        x_c = state.map_to_x(u, u_perp)
        assert np.allclose(pi_fc @ x_c, x_c, atol=1e-12)
        pts_xo.append(x_c)
        dec = fc.decode(x_c)
        for orb in fc.symmetry_orbits:
            vals = [float(dec[fc.variables[idx].name]) for idx in orb]
            assert all(abs(v / vals[0] - 1.0) < 1e-12 for v in vals[1:])

    # Additive Matern-5/2 kernel strict positive definiteness on X_O (Proposition 1 Part iii)
    X_mat = np.stack(pts_xo, axis=0)
    U_proj = (X_mat - state.center_x) @ state.basis_u
    P_perp = pi_fc @ (np.eye(fc.dim) - state.basis_u @ state.basis_u.T)
    W_perp = (X_mat - state.center_x) @ P_perp.T

    def _matern52(Z: np.ndarray, ell: float = 0.35) -> np.ndarray:
        diff = Z[:, None, :] - Z[None, :, :]
        r = np.sqrt(np.sum(diff * diff, axis=-1)) / ell
        return (1.0 + math.sqrt(5.0) * r + (5.0 / 3.0) * r * r) * np.exp(-math.sqrt(5.0) * r)

    K_xx = _matern52(U_proj) + (state.gamma_perp ** 2) * _matern52(W_perp)
    min_eig_k = float(np.min(np.linalg.eigvalsh(K_xx)))
    assert min_eig_k > 1e-8, f"Additive Matern-5/2 kernel not strictly PD: min_eig={min_eig_k}"

    # 3c. PrismCoKrigingSurrogate OOF Ridge+XGBoost + shrunk PSD Sigma^(m) conditioning & optimistic LCB
    sur = PrismCoKrigingSurrogate(n_specs=4, n_conditions=10, seed=7)
    cond_feats = np.stack([c.features() for c in fc.grid()[:10]], axis=0)
    shift_rows: list[ShiftRow] = []
    for did in range(12):
        xd = pi_fc @ rng.uniform(0.15, 0.85, size=fc.dim)
        g0 = rng.normal(0.5, 0.3, size=4)
        opv = rng.normal(0.2, 0.1, size=12)
        f0 = float(0.8 + 0.2 * rng.random())
        for k_idx in range(1, 10):
            shift = -0.15 * k_idx / 9.0 + 0.05 * cond_feats[k_idx, 0] + rng.normal(0.0, 0.03, size=4)
            shift_rows.append(
                ShiftRow(
                    design_id=did,
                    x=xd,
                    g0=g0,
                    op_vec=opv,
                    cond_feat=cond_feats[k_idx],
                    target_g=g0 + shift,
                    f0_norm=f0,
                    target_f_norm=f0 + 0.05 * k_idx / 9.0,
                    k=k_idx,
                )
            )
    sur.fit_and_oof(shift_rows)
    assert sur.ready and sur.n_designs == 12 and sur.corr is not None
    min_corr_eig = min(float(np.min(np.linalg.eigvalsh(cmat))) for cmat in sur.corr)
    assert min_corr_eig > 0.0, "Co-kriging correlation matrix not PSD!"
    gh, gs, fh, fs = sur.predict_all(shift_rows[0].x, shift_rows[0].g0, shift_rows[0].f0_norm, shift_rows[0].op_vec, cond_feats)
    gr, gsr, fr, fsr = sur.condition(gh, gs, fh, fs, {1: shift_rows[0].target_g, 2: shift_rows[1].target_g}, {1: shift_rows[0].target_f_norm}, list(range(3, 10)))
    assert np.all(gsr <= gs[3:] + 1e-12), "Conditioning failed to contract posterior std!"
    j_lcb = compute_optimistic_lcb_objective({0: 0.75, 1: 0.78}, fr, fsr, kappa_inc=2.5)
    assert math.isfinite(j_lcb) and j_lcb < 1.25  # triggers pre-coin incumbent escalation against f_inc* = 1.25

    # 3d. Theorem 1b 600-trial adversarial non-stationary Monte Carlo + B2 certificate_trace audit + StrongARM waveforms
    n_trials = 600
    breaches = 0
    for r_i in range(n_trials):
        ctrl = PrismMartingaleController(MartingaleGateConfig(alpha=0.05, delta=0.05, pi_min=0.08, pi_max=0.35), seed=r_i + 1000)
        rng_m = np.random.default_rng(r_i + 5000)
        true_k, true_n0, breached = 0, 0, False
        for t_step in range(1, 121):
            if t_step % 3 != 0:
                feas = bool(t_step > 80 and rng_m.random() < 0.5)
                if not feas:
                    true_n0 += 1
                snap = ctrl.record_exact(feas)
            else:
                sc = float(ctrl.q_t + (0.05 if t_step < 45 else 1.8))
                pi_t = ctrl.predictable_propensity(sc)
                true_feas = False if (t_step < 36 and t_step % 6 == 0) else True
                aud = ctrl.draw_audit_coin(pi_t)
                if not true_feas:
                    true_k += 1
                snap = ctrl.record_trust_pass(pi_t, aud, audit_true_feasible=true_feas if aud else None)
            denom = true_n0 + true_k
            tfpr = (true_k / denom) if denom > 0 else 0.0
            if true_k > snap.knapsack_u_k or tfpr > snap.prism_u_fpr + 1e-9:
                breached = True
        if breached:
            breaches += 1
    emp_breach_rate = breaches / n_trials
    assert emp_breach_rate <= 0.05, f"Theorem 1b coverage violated: {emp_breach_rate:.4f} > 0.05"
    assert snap.prism_u_fpr < snap.freedman_u_fpr

    # Replay & audit recorded B2 certificate_trace logs
    b2_rows = _load_jsonl(ROOT / "outputs/prism/b2_ablations/runs.jsonl")
    traces_audited = 0
    active_tighter = 0
    for rec in b2_rows:
        ctrace = rec.get("certificate_trace") or []
        fcert = rec.get("final_certificate") or {}
        if ctrace and fcert:
            traces_audited += 1
            last = ctrace[-1]
            assert last["step_t"] == fcert["step_t"] and abs(float(last["prism_u_fpr"]) - float(fcert["prism_u_fpr"])) < 1e-9
            for pt in ctrace:
                assert 0.0 <= float(pt["prism_u_fpr"]) <= 1.0
                n_ex0 = int(pt["n_exact_infeasible"])
                u_k = int(pt["knapsack_u_k"])
                exp_ufpr = (u_k / (n_ex0 + u_k)) if (n_ex0 + u_k) > 0 else 0.0
                assert abs(exp_ufpr - float(pt["prism_u_fpr"])) < 1e-6
            if int(fcert.get("n_unescalated_tp", 0)) > 0:
                assert float(fcert["prism_u_fpr"]) < min(1.0, float(fcert["freedman_u_fpr"])) + 1e-9
                active_tighter += 1
    assert traces_audited > 0 and active_tighter > 0, f"Expected gated traces, got {traces_audited}, {active_tighter}"

    # StrongARM +-5mV latch regeneration check across corners in waveforms.json
    wf = json.loads((ROOT / "outputs/prism/b5_cross_pdk_parasitics/waveforms.json").read_text(encoding="utf-8"))
    comp_opt = wf["comparator"]["prism_opt"]
    for corner in ("tt_v1.800_t27", "ss_v1.656_t-40", "ff_v1.944_t125"):
        vdiff = comp_opt[corner]["waveforms"]["vdiff_v"]
        assert max(vdiff) > 0.5 and min(vdiff) < -0.5, f"Comparator failed +-5mV regeneration at {corner}"

    live_spice_checked = False
    if with_spice:
        from libs.prism.spice_batch import ConditionLedger, simulate_conditions

        smc = get_task("smc")
        x_t = np.full(smc.dim, 0.52)
        c_sub = smc.grid()[:4]
        out_f = simulate_conditions(smc, x_t, c_sub, ledger=ConditionLedger(100), deck_kind="full", single_deck=False)
        out_b = simulate_conditions(smc, x_t, c_sub, ledger=ConditionLedger(100), deck_kind="active_bin", single_deck=True, extract_op_nominal=True)
        for c in c_sub:
            for mk, mv in out_f[c.key].metrics.items():
                assert abs(mv - out_b[c.key].metrics[mk]) / max(abs(mv), 1e-9) < 1e-4
        live_spice_checked = True

    return {
        "tasks_projector_verified": len(ALL_TASK_NAMES),
        "matern52_min_eigenvalue": round(min_eig_k, 6),
        "cokriging_min_corr_eigenvalue": round(min_corr_eig, 6),
        "martingale_mc_trials": n_trials,
        "martingale_empirical_breach_rate": round(emp_breach_rate, 4),
        "b2_certificate_traces_replayed": traces_audited,
        "active_gate_runs_tighter_than_freedman": active_tighter,
        "strongarm_corners_verified": 3,
        "live_spice_bit_exactness_checked": live_spice_checked,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Standalone pure-CPU verifier for PRISM-Anonymous-Artifact")
    ap.add_argument("--with-spice", action="store_true", help="Also run live ngspice active-bin bit-exactness check")
    args = ap.parse_args()

    t0 = time.perf_counter()
    report = {
        "artifact": "PRISM-Anonymous-Artifact",
        "stage1_integrity_and_zero_leakage": stage1_integrity_and_zero_leakage(),
        "stage2_raw_jsonl_to_table_exactness": stage2_jsonl_to_table_exactness(),
        "stage3_mathematical_and_algorithmic_invariants": stage3_mathematical_and_algorithmic_invariants(args.with_spice),
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "status": "ALL_CHECKS_PASSED",
    }
    print(json.dumps(report, indent=2))
    print("ALL_CHECKS_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
