#!/usr/bin/env python3
"""Resumable Parallel Live-SPICE & Frontier-API Experimental Campaign Runner for PRISM.

Executes all 5 pre-registered experiment blocks (1,098 unique runs / 1,200 records):
- ``B1``: Main 15 SKY130 tasks (9 Suite A + 6 Suite B) x 9 methods x 3 seeds + 100-trial Pelgrom MC (N=405)
- ``B2``: Cumulative (A0--A5) + Leave-One-Out (LOO) ablations + Shadow-Oracle Certificate Tightness (N=252)
- ``B3``: 5-Tier Frontier API Backbone Scaling (0-LLM, Haiku-4.5, Sonnet-5, Opus-5.5, GPT-6.2-Sol; N=90)
- ``B4``: Budget Scaling (450..1800), PVT Grid Scaling (K=9..45), and Host Orthogonality (TuRBO/CMA-ES/KDE-TPE; N=348)
- ``B5``: Zero-LUT Cross-PDK Scaling (PTM 45nm & PTM 22nm LP, 5 seeds, N=105), Parasitic C_par Sweep, and Waveforms
"""

from __future__ import annotations

import os

for _thr_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_thr_var, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from libs.prism.baselines import BASELINE_METHODS, run_baseline
from libs.prism.benchmarks import (
    SUITE_A_NAMES,
    SUITE_B_NAMES,
    SUITE_C_NAMES,
    get_task,
)
from libs.prism.optimizer import PrismConfig, run_prism_optimization
from libs.prism.spice_batch import evaluate_pelgrom_mc, simulate_conditions

OUT_ROOT = REPO_ROOT / "outputs" / "prism"


def _job_key(rec: dict[str, Any]) -> str:
    return f"{rec.get('block')}|{rec.get('variant', rec.get('method'))}|{rec.get('task_name')}|s{rec.get('seed')}"


def _load_done_keys(jsonl_path: Path) -> set[str]:
    done: set[str] = set()
    if not jsonl_path.is_file():
        return done
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            done.add(_job_key(obj))
        except Exception:
            pass
    return done


def _append_record(jsonl_path: Path, obj: dict[str, Any]) -> None:
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj, sort_keys=True) + "\n")
        fh.flush()


# ---------------------------------------------------------------------------
# Worker Task Specification
# ---------------------------------------------------------------------------
def _execute_single_job(job: dict[str, Any]) -> dict[str, Any]:
    block = job["block"]
    variant = job["variant"]
    task_name = job["task_name"]
    seed = int(job["seed"])
    mc_trials = int(job.get("mc_trials", 0))
    task = get_task(task_name)

    if job["runner"] == "prism":
        cfg = PrismConfig(**job["prism_cfg"])
        res = run_prism_optimization(
            task=task,
            cfg=cfg,
            seed=seed,
            method_label=variant,
            run_pelgrom_mc_trials=mc_trials,
        )
    else:
        res = run_baseline(
            method=job["baseline_method"],
            task=task,
            budget_sims=int(job.get("budget_sims", 675)),
            budget_llm=int(job.get("budget_llm", 6)),
            llm_model=str(job.get("llm_model", "claude-sonnet-5")),
            seed=seed,
            k_subgrid=job.get("k_subgrid"),
            c_par_ff=float(job.get("c_par_ff", 0.0)),
            run_pelgrom_mc_trials=mc_trials,
        )

    rec = asdict(res)
    rec["block"] = block
    rec["variant"] = variant
    rec["meta"] = job.get("meta") or {}
    # Subsample trajectory to <= 50 points to keep tracked JSONL compact & fast
    traj = rec.get("trajectory") or []
    if len(traj) > 50:
        stride = max(1, len(traj) // 48)
        kept = traj[::stride]
        if kept[-1] != traj[-1]:
            kept.append(traj[-1])
        rec["trajectory"] = kept
    return rec


# ---------------------------------------------------------------------------
# Block Builders
# ---------------------------------------------------------------------------
def build_b1_jobs(
    seeds: list[int],
    budget_sims: int = 675,
    budget_llm: int = 6,
    mc_trials: int = 100,
) -> list[dict[str, Any]]:
    tasks = list(SUITE_A_NAMES) + list(SUITE_B_NAMES)
    methods = ("PRISM",) + BASELINE_METHODS
    jobs: list[dict[str, Any]] = []
    for tname in tasks:
        for m in methods:
            for s in seeds:
                if m == "PRISM":
                    jobs.append(
                        {
                            "block": "B1",
                            "variant": "PRISM",
                            "runner": "prism",
                            "task_name": tname,
                            "seed": s,
                            "mc_trials": mc_trials,
                            "prism_cfg": asdict(
                                PrismConfig(budget_sims=budget_sims, budget_llm=budget_llm, llm_model="claude-sonnet-5")
                            ),
                        }
                    )
                else:
                    jobs.append(
                        {
                            "block": "B1",
                            "variant": m,
                            "runner": "baseline",
                            "baseline_method": m,
                            "task_name": tname,
                            "seed": s,
                            "budget_sims": budget_sims,
                            "budget_llm": budget_llm,
                            "llm_model": "claude-sonnet-5",
                            "mc_trials": mc_trials,
                        }
                    )
    return jobs


def build_b2_jobs(seeds: list[int], budget_sims: int = 675, budget_llm: int = 6) -> list[dict[str, Any]]:
    rep_tasks = ["smc", "nmcf", "dfcfc1", "folded_cascode", "miller_ota", "comparator"]
    variants: dict[str, PrismConfig] = {
        # Cumulative ladder A0 -> A5
        "A0_Base_TuRBO_PerCorner": PrismConfig(
            budget_sims=budget_sims, budget_llm=0, deck_kind="trimmed", single_deck=False, use_symmetry=False,
            use_llm_subspace=False, use_cokriging_gate=False, use_martingale_gate=False,
        ),
        "A1_Plus_SingleDeck_Batch": PrismConfig(
            budget_sims=budget_sims, budget_llm=0, single_deck=True, use_symmetry=False,
            use_llm_subspace=False, use_cokriging_gate=False, use_martingale_gate=False,
        ),
        "A2_Plus_Symmetry_Orbits": PrismConfig(
            budget_sims=budget_sims, budget_llm=0, single_deck=True, use_symmetry=True,
            use_llm_subspace=False, use_cokriging_gate=False, use_martingale_gate=False,
        ),
        "A3_Plus_PRISM_Subspace": PrismConfig(
            budget_sims=budget_sims, budget_llm=budget_llm, single_deck=True, use_symmetry=True,
            use_llm_subspace=True, use_cokriging_gate=False, use_martingale_gate=False,
        ),
        "A4_Plus_CoKrig_Order_LCB": PrismConfig(
            budget_sims=budget_sims, budget_llm=budget_llm, single_deck=True, use_symmetry=True,
            use_llm_subspace=True, use_cokriging_gate=True, use_martingale_gate=False,
        ),
        "A5_Full_PRISM": PrismConfig(
            budget_sims=budget_sims, budget_llm=budget_llm, single_deck=True, use_symmetry=True,
            use_llm_subspace=True, use_cokriging_gate=True, use_martingale_gate=True,
            shadow_oracle=True,
        ),
        # Leave-One-Out (LOO) ablations
        "LOO_AxisBox_Instead_Of_Lie": PrismConfig(
            budget_sims=budget_sims, budget_llm=budget_llm, use_llm_subspace=False, axis_box_instead=True,
        ),
        "LOO_No_OP_Telemetry": PrismConfig(
            budget_sims=budget_sims, budget_llm=budget_llm, use_op_telemetry=False,
        ),
        "LOO_No_Orthogonal_Escape": PrismConfig(
            budget_sims=budget_sims, budget_llm=budget_llm, gamma_perp_init=0.0, gamma_perp_final=0.0,
        ),
        "LOO_No_Symmetry_Proj": PrismConfig(
            budget_sims=budget_sims, budget_llm=budget_llm, use_symmetry=False,
        ),
        "LOO_No_CoKriging_Cond": PrismConfig(
            budget_sims=budget_sims, budget_llm=budget_llm, use_residual_cond=False,
        ),
        "LOO_No_Optimistic_LCB": PrismConfig(
            budget_sims=budget_sims, budget_llm=budget_llm, kappa_inc=0.0,
        ),
        "LOO_Uniform_Audit_Pi012": PrismConfig(
            budget_sims=budget_sims, budget_llm=budget_llm, boundary_importance=False, shadow_oracle=True,
        ),
        "LOO_Static_Threshold_q2": PrismConfig(
            budget_sims=budget_sims, budget_llm=budget_llm, static_q=1.65, shadow_oracle=True,
        ),
    }
    jobs = []
    for tname in rep_tasks:
        for vname, cfg in variants.items():
            for s in seeds:
                jobs.append(
                    {
                        "block": "B2",
                        "variant": vname,
                        "runner": "prism",
                        "task_name": tname,
                        "seed": s,
                        "mc_trials": 50 if vname.startswith("LOO_") or vname in ("A0_Base_TuRBO_PerCorner", "A5_Full_PRISM") else 0,
                        "prism_cfg": asdict(cfg),
                    }
                )
    return jobs


def build_b3_jobs(seeds: list[int], budget_sims: int = 675, budget_llm: int = 6) -> list[dict[str, Any]]:
    rep_tasks = ["smc", "dfcfc1", "folded_cascode", "miller_ota", "bandgap", "comparator"]
    models = [
        ("0-LLM_Subspace", "zero_llm"),
        ("Haiku-4.5", "claude-haiku-4-5-20251001"),
        ("Sonnet-5", "claude-sonnet-5"),
        ("Opus-5.5", "claude-opus-5-5"),
        ("GPT-6.2-Sol", "gpt-6.2-sol"),
    ]
    jobs = []
    for tname in rep_tasks:
        for label, m_id in models:
            for s in seeds:
                b_llm = 0 if m_id == "zero_llm" else budget_llm
                jobs.append(
                    {
                        "block": "B3",
                        "variant": label,
                        "runner": "prism",
                        "task_name": tname,
                        "seed": s,
                        "mc_trials": 50,
                        "prism_cfg": asdict(PrismConfig(budget_sims=budget_sims, budget_llm=b_llm, llm_model=m_id)),
                        "meta": {"llm_model": m_id},
                    }
                )
    return jobs


def build_b4_jobs(seeds: list[int], base_budget: int = 675, base_llm: int = 6) -> list[dict[str, Any]]:
    sweep_tasks = ["smc", "dfcfc1", "folded_cascode", "miller_ota"]
    jobs: list[dict[str, Any]] = []

    # 4a. Simulation budget scaling B_sim in {450, 675, 1125, 1800} (10K, 15K, 25K, 40K)
    for b_sim in (450, 675, 1125, 1800):
        b_llm = max(4, min(8, round(b_sim / 112.5)))
        for tname in sweep_tasks:
            for s in seeds:
                jobs.append(
                    {
                        "block": "B4_budget",
                        "variant": f"PRISM_B{b_sim}",
                        "runner": "prism",
                        "task_name": tname,
                        "seed": s,
                        "prism_cfg": asdict(PrismConfig(budget_sims=b_sim, budget_llm=b_llm)),
                        "meta": {"budget_sims": b_sim, "base_method": "PRISM"},
                    }
                )
                for bm in ("AutoSizer", "TuRBO-SoF"):
                    jobs.append(
                        {
                            "block": "B4_budget",
                            "variant": f"{bm}_B{b_sim}",
                            "runner": "baseline",
                            "baseline_method": bm,
                            "task_name": tname,
                            "seed": s,
                            "budget_sims": b_sim,
                            "budget_llm": b_llm,
                            "meta": {"budget_sims": b_sim, "base_method": bm},
                        }
                    )

    # 4b. PVT corner grid scaling K in {9, 15, 27, 45}
    for k_grid in (9, 15, 27, 45):
        b_scaled = max(180, int(round(base_budget * (k_grid / 45.0))))
        for tname in sweep_tasks:
            for s in seeds:
                jobs.append(
                    {
                        "block": "B4_kgrid",
                        "variant": f"PRISM_K{k_grid}",
                        "runner": "prism",
                        "task_name": tname,
                        "seed": s,
                        "prism_cfg": asdict(PrismConfig(budget_sims=b_scaled, budget_llm=base_llm, k_subgrid=k_grid)),
                        "meta": {"k_grid": k_grid, "base_method": "PRISM"},
                    }
                )
                jobs.append(
                    {
                        "block": "B4_kgrid",
                        "variant": f"TuRBO-SoF_K{k_grid}",
                        "runner": "baseline",
                        "baseline_method": "TuRBO-SoF",
                        "task_name": tname,
                        "seed": s,
                        "budget_sims": b_scaled,
                        "k_subgrid": k_grid,
                        "meta": {"k_grid": k_grid, "base_method": "TuRBO-SoF"},
                    }
                )

    # 4c. Plug-and-play host orthogonality (TuRBO, CMA-ES, TPE)
    for host_k in ("turbo", "cmaes", "tpe"):
        for tname in sweep_tasks:
            for s in seeds:
                jobs.append(
                    {
                        "block": "B4_host",
                        "variant": f"{host_k.upper()}_Standalone",
                        "runner": "prism",
                        "task_name": tname,
                        "seed": s,
                        "prism_cfg": asdict(
                            PrismConfig(
                                budget_sims=base_budget, budget_llm=0, host=host_k, single_deck=False,
                                use_symmetry=False, use_llm_subspace=False, use_cokriging_gate=False, use_martingale_gate=False,
                            )
                        ),
                        "meta": {"host": host_k, "tier": "standalone"},
                    }
                )
                jobs.append(
                    {
                        "block": "B4_host",
                        "variant": f"{host_k.upper()}_Plus_Gate",
                        "runner": "prism",
                        "task_name": tname,
                        "seed": s,
                        "prism_cfg": asdict(
                            PrismConfig(
                                budget_sims=base_budget, budget_llm=0, host=host_k, single_deck=True,
                                use_symmetry=True, use_llm_subspace=False, use_cokriging_gate=True, use_martingale_gate=True,
                            )
                        ),
                        "meta": {"host": host_k, "tier": "plus_gate"},
                    }
                )
                jobs.append(
                    {
                        "block": "B4_host",
                        "variant": f"{host_k.upper()}_Full_PRISM",
                        "runner": "prism",
                        "task_name": tname,
                        "seed": s,
                        "prism_cfg": asdict(PrismConfig(budget_sims=base_budget, budget_llm=base_llm, host=host_k)),
                        "meta": {"host": host_k, "tier": "full_prism"},
                    }
                )
    return jobs


def build_b5_jobs(seeds: list[int], budget_sims: int = 675, budget_llm: int = 6) -> list[dict[str, Any]]:
    methods = ("PRISM", "AutoSizer", "LEDRO", "ADO-LLM", "PVTSizing-2.0-Adviser", "TuRBO-SoF", "CMA-ES-PPAAS")
    jobs = []
    for tname in SUITE_C_NAMES:
        for m in methods:
            for s in seeds:
                if m == "PRISM":
                    jobs.append(
                        {
                            "block": "B5",
                            "variant": "PRISM",
                            "runner": "prism",
                            "task_name": tname,
                            "seed": s,
                            "mc_trials": 100,
                            "prism_cfg": asdict(PrismConfig(budget_sims=budget_sims, budget_llm=budget_llm)),
                        }
                    )
                else:
                    jobs.append(
                        {
                            "block": "B5",
                            "variant": m,
                            "runner": "baseline",
                            "baseline_method": m,
                            "task_name": tname,
                            "seed": s,
                            "budget_sims": budget_sims,
                            "budget_llm": budget_llm,
                            "mc_trials": 100,
                        }
                    )
    return jobs


def run_job_batch(jobs: list[dict[str, Any]], out_jsonl: Path, workers: int = 2) -> None:
    done = _load_done_keys(out_jsonl)
    pending = [j for j in jobs if _job_key(j) not in done]
    print(f"[{out_jsonl.parent.name}/{out_jsonl.name}] total={len(jobs)}, already_done={len(jobs)-len(pending)}, pending={len(pending)}", flush=True)
    if not pending:
        return

    t0 = time.perf_counter()
    completed = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        fut_map = {pool.submit(_execute_single_job, j): j for j in pending}
        for fut in as_completed(fut_map):
            rec = fut.result()
            _append_record(out_jsonl, rec)
            completed += 1
            if completed % 5 == 0 or completed == len(pending):
                elapsed = time.perf_counter() - t0
                rate = completed / max(elapsed, 1e-3)
                eta_min = (len(pending) - completed) / max(rate, 1e-6) / 60.0
                print(
                    f"  [{completed}/{len(pending)}] {rec['block']} {rec['variant']} on {rec['task_name']} s{rec['seed']}: "
                    f"closed={rec['closed_45pvt']} fom={rec['best_fom']:.3f} sims={rec['total_charged_sims']} "
                    f"wall={rec['wall_clock_s']:.1f}s (ETA {eta_min:.1f}m)",
                    flush=True,
                )


def _eval_parasitic_point(args_tuple: tuple[str, str, int, list[float], float]) -> dict[str, Any]:
    tname, method, seed, x_list, c_ff = args_tuple
    task = get_task(tname)
    conds = task.grid()
    x = np.asarray(x_list, dtype=float)
    rmap = simulate_conditions(task, x, conds, single_deck=True, c_par_ff=c_ff)
    G = np.vstack(
        [
            task.margins(rmap[c.key].metrics) if rmap[c.key].ok else np.full(len(task.specs), -50.0)
            for c in conds
        ]
    )
    return {
        "task_name": tname,
        "method": method,
        "seed": seed,
        "c_par_ff": c_ff,
        "closed_45pvt": bool(np.all(G >= 0.0)),
        "worst_margin": round(float(np.min(G)), 4),
    }


def run_b5_parasitic_and_waveform_forensics(b1_jsonl: Path, out_dir: Path) -> None:
    """Evaluate post-layout lumped parasitic sweep C_par in {0, 5, 10, 25, 50, 100} fF
    and export real SPICE Bode/transient waveforms for paper figures!
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    if not b1_jsonl.is_file():
        return
    rows = [json.loads(l) for l in b1_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    target_tasks = ("smc", "dfcfc1", "folded_cascode", "miller_ota", "comparator", "biquad_filter")
    target_methods = ("PRISM", "AutoSizer", "LEDRO", "TuRBO-SoF")
    c_grid = (0.0, 5.0, 10.0, 25.0, 50.0, 100.0)

    par_file = out_dir / "parasitic_sweep.json"
    if not par_file.is_file():
        work_items: list[tuple[str, str, int, list[float], float]] = []
        for tname in target_tasks:
            for m in target_methods:
                sub = [r for r in rows if r["task_name"] == tname and r["variant"] == m]
                for r in sub:
                    for c_ff in c_grid:
                        work_items.append((tname, m, int(r["seed"]), r["best_x"], float(c_ff)))
        with ProcessPoolExecutor(max_workers=2) as pool:
            par_records = list(pool.map(_eval_parasitic_point, work_items))
        par_file.write_text(json.dumps(par_records, indent=2), encoding="utf-8")

    wf_file = out_dir / "waveforms.json"
    existing_wf: dict[str, Any] = {}
    if wf_file.is_file():
        try:
            existing_wf = json.loads(wf_file.read_text(encoding="utf-8"))
        except Exception:
            existing_wf = {}
    if not wf_file.is_file() or "comparator" not in existing_wf:
        wf_bundle: dict[str, Any] = dict(existing_wf)
        for tname in ("nmcf", "folded_cascode", "ldo", "comparator"):
            if tname in wf_bundle and tname != "comparator":
                continue
            task = get_task(tname)
            conds = task.grid()
            key_conds = [
                conds[0],
                next(c for c in conds if c.proc == "ss" and c.temp < 0 and c.vdd < task.vdd_nom),
                next(c for c in conds if c.proc == "ff" and c.temp > 80 and c.vdd > task.vdd_nom),
            ]
            prism_runs = [r for r in rows if r["task_name"] == tname and r["variant"] == "PRISM"]
            if not prism_runs:
                continue
            best_r = max(prism_runs, key=lambda r: r["best_fom"])
            x_init = np.full(task.dim, 0.5)
            x_opt = np.asarray(best_r["best_x"], dtype=float)
            init_out = simulate_conditions(task, x_init, key_conds, single_deck=False, export_waveforms=True)
            opt_out = simulate_conditions(task, x_opt, key_conds, single_deck=False, export_waveforms=True)
            entry_wf: dict[str, Any] = {
                "initial": {ck: {"metrics": v.metrics, "waveforms": v.waveforms} for ck, v in init_out.items()},
                "prism_opt": {ck: {"metrics": v.metrics, "waveforms": v.waveforms} for ck, v in opt_out.items()},
            }
            turbo_runs = [r for r in rows if r["task_name"] == tname and r["variant"] == "TuRBO-SoF"]
            if turbo_runs:
                best_tb = max(turbo_runs, key=lambda r: r["best_fom"])
                tb_out = simulate_conditions(
                    task, np.asarray(best_tb["best_x"], dtype=float), key_conds, single_deck=False, export_waveforms=True
                )
                entry_wf["turbo_sof"] = {ck: {"metrics": v.metrics, "waveforms": v.waveforms} for ck, v in tb_out.items()}
            wf_bundle[tname] = entry_wf
        wf_file.write_text(json.dumps(wf_bundle, indent=2), encoding="utf-8")


def _summarize_variant_group(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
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
                entry["active_prism_u_fpr_mean"] = round(
                    float(np.mean([float(c["prism_u_fpr"]) for c in active_certs])), 4
                )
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


def compute_summary_statistics(out_root: Path) -> dict[str, Any]:
    """Compute publication-grade summary tables & Holm-Bonferroni significance tests across B1--B5."""
    summary: dict[str, Any] = {}
    b1_file = out_root / "b1_main" / "runs.jsonl"
    if b1_file.is_file():
        rows = [json.loads(l) for l in b1_file.read_text(encoding="utf-8").splitlines() if l.strip()]
        methods = sorted({r["variant"] for r in rows})
        by_m: dict[str, dict[str, Any]] = {}
        for m in methods:
            mr = [r for r in rows if r["variant"] == m]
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
                "active_prism_u_fpr_mean": round(
                    float(np.mean([float(c["prism_u_fpr"]) for c in active_certs])), 4
                )
                if active_certs
                else None,
                "active_freedman_u_fpr_mean": round(
                    float(np.mean([min(1.0, max(0.0, float(c["freedman_u_fpr"]))) for c in active_certs])), 4
                )
                if active_certs
                else None,
            }

        prism_map = {(r["task_name"], r["seed"]): r["best_fom"] for r in rows if r["variant"] == "PRISM"}
        all_tasks = sorted({r["task_name"] for r in rows})
        prism_task_mean = {
            t: float(np.mean([r["best_fom"] for r in rows if r["variant"] == "PRISM" and r["task_name"] == t]))
            for t in all_tasks
            if any(r["variant"] == "PRISM" and r["task_name"] == t for r in rows)
        }
        raw_pair_pvals: list[tuple[str, float]] = []
        raw_task_pvals: list[tuple[str, float]] = []
        rng_boot = np.random.default_rng(202701)

        for m in methods:
            if m == "PRISM":
                continue
            m_map = {(r["task_name"], r["seed"]): r["best_fom"] for r in rows if r["variant"] == m}
            keys = sorted(set(prism_map) & set(m_map))
            diffs = np.array([prism_map[k] - m_map[k] for k in keys], dtype=float)
            if len(diffs) >= 5 and np.any(np.abs(diffs) > 1e-9):
                _, pv = wilcoxon(diffs, alternative="greater")
                raw_pair_pvals.append((m, float(pv)))
            else:
                raw_pair_pvals.append((m, 1.0))

            m_task_mean = {
                t: float(np.mean([r["best_fom"] for r in rows if r["variant"] == m and r["task_name"] == t]))
                for t in all_tasks
                if any(r["variant"] == m and r["task_name"] == t for r in rows)
            }
            t_keys = sorted(set(prism_task_mean) & set(m_task_mean))
            t_diffs = np.array([prism_task_mean[t] - m_task_mean[t] for t in t_keys], dtype=float)
            if len(t_diffs) >= 5 and np.any(np.abs(t_diffs) > 1e-9):
                _, tpv = wilcoxon(t_diffs, alternative="greater")
                raw_task_pvals.append((m, float(tpv)))
            else:
                raw_task_pvals.append((m, 1.0))

            if len(t_diffs) >= 2:
                boot_idx = rng_boot.integers(0, len(t_diffs), size=(10000, len(t_diffs)))
                boot_means = np.mean(t_diffs[boot_idx], axis=1)
                ci_lo, ci_hi = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))
                by_m[m]["fom_diff_vs_prism_mean"] = round(float(np.mean(t_diffs)), 4)
                by_m[m]["fom_diff_cluster_ci95"] = [round(ci_lo, 4), round(ci_hi, 4)]

        def _holm_stepdown(p_list: list[tuple[str, float]]) -> dict[str, float]:
            s_list = sorted(p_list, key=lambda kv: kv[1])
            out_h: dict[str, float] = {}
            run_max = 0.0
            cnt = len(s_list)
            for idx_r, (m_name, pv_raw) in enumerate(s_list):
                adj = min(1.0, pv_raw * (cnt - idx_r))
                run_max = max(run_max, adj)
                out_h[m_name] = float(run_max)
            return out_h

        holm_pair = _holm_stepdown(raw_pair_pvals)
        holm_task = _holm_stepdown(raw_task_pvals)
        for m, hm_p in holm_pair.items():
            by_m[m]["p_holm_vs_prism"] = hm_p
            by_m[m]["p_holm_task_cluster_vs_prism"] = holm_task.get(m, 1.0)
        summary["B1_main"] = by_m

        # Per-task breakdown for B1
        per_task_b1: dict[str, dict[str, Any]] = {}
        for t in all_tasks:
            per_task_b1[t] = {}
            for m in methods:
                sub = [r for r in rows if r["task_name"] == t and r["variant"] == m]
                if sub:
                    per_task_b1[t][m] = {
                        "closure_pct": round(100.0 * float(np.mean([r["closed_45pvt"] for r in sub])), 2),
                        "fom_mean": round(float(np.mean([r["best_fom"] for r in sub])), 4),
                        "worst_margin_mean": round(float(np.mean([r["best_worst_margin"] for r in sub])), 4),
                    }
        summary["B1_per_task"] = per_task_b1

    for key_name, rel_dir in (
        ("B2_ablations", "b2_ablations"),
        ("B3_backbones", "b3_backbones"),
        ("B4_scaling_transfer", "b4_scaling_transfer"),
        ("B5_cross_pdk", "b5_cross_pdk_parasitics"),
    ):
        jf = out_root / rel_dir / "runs.jsonl"
        if jf.is_file():
            rlist = [json.loads(l) for l in jf.read_text(encoding="utf-8").splitlines() if l.strip()]
            summary[key_name] = _summarize_variant_group(rlist)

    par_f = out_root / "b5_cross_pdk_parasitics" / "parasitic_sweep.json"
    if par_f.is_file():
        plist = json.loads(par_f.read_text(encoding="utf-8"))
        par_sum: dict[str, dict[str, Any]] = {}
        for m in sorted({p["method"] for p in plist}):
            par_sum[m] = {}
            for c_ff in sorted({p["c_par_ff"] for p in plist}):
                sub = [p for p in plist if p["method"] == m and p["c_par_ff"] == c_ff]
                par_sum[m][f"{c_ff:g}fF"] = {
                    "closure_pct": round(100.0 * float(np.mean([p["closed_45pvt"] for p in sub])), 2),
                    "worst_margin_mean": round(float(np.mean([p["worst_margin"] for p in sub])), 4),
                }
        summary["B5_parasitic_sweep"] = par_sum

    out_file = out_root / "summary_tables.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return summary


def hydrate_identical_from_b1(
    b1_jsonl: Path,
    b3_jsonl: Path,
    b4_jsonl: Path,
    seeds: list[int],
    base_budget: int,
) -> None:
    """Hydrate B3/B4 entries whose exact (task, method/PrismConfig, seed) already ran in B1."""
    if not b1_jsonl.is_file():
        return
    b1_rows = [json.loads(l) for l in b1_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    b1_idx = {(r["task_name"], r["variant"], int(r["seed"])): r for r in b1_rows}
    seed_set = set(seeds)

    # 1. B3 Sonnet-5 on ("smc", "dfcfc1", "folded_cascode", "miller_ota", "bandgap", "comparator")
    b3_done = _load_done_keys(b3_jsonl)
    for tname in ("smc", "dfcfc1", "folded_cascode", "miller_ota", "bandgap", "comparator"):
        for s in sorted(seed_set):
            src = b1_idx.get((tname, "PRISM", s))
            if src is not None:
                cp = dict(src)
                cp["block"] = "B3"
                cp["variant"] = "Sonnet-5"
                cp["method"] = "Sonnet-5"
                cp["meta"] = {"llm_model": "claude-sonnet-5", "hydrated_from": "B1"}
                if _job_key(cp) not in b3_done:
                    _append_record(b3_jsonl, cp)
                    b3_done.add(_job_key(cp))

    # 2. B4_budget at base_budget, B4_kgrid at K=45, and B4_host TURBO_Standalone / TURBO_Full_PRISM
    b4_done = _load_done_keys(b4_jsonl)
    for tname in ("smc", "dfcfc1", "folded_cascode", "miller_ota"):
        for s in sorted(seed_set):
            for bm in ("PRISM", "AutoSizer", "TuRBO-SoF"):
                src = b1_idx.get((tname, bm, s))
                if src is not None:
                    cp = dict(src)
                    cp["block"] = "B4_budget"
                    cp["variant"] = f"{bm}_B{base_budget}"
                    cp["method"] = cp["variant"]
                    cp["meta"] = {"budget_sims": base_budget, "base_method": bm, "hydrated_from": "B1"}
                    if _job_key(cp) not in b4_done:
                        _append_record(b4_jsonl, cp)
                        b4_done.add(_job_key(cp))
            for bm in ("PRISM", "TuRBO-SoF"):
                src = b1_idx.get((tname, bm, s))
                if src is not None:
                    cp = dict(src)
                    cp["block"] = "B4_kgrid"
                    cp["variant"] = f"{bm}_K45"
                    cp["method"] = cp["variant"]
                    cp["meta"] = {"k_grid": 45, "base_method": bm, "hydrated_from": "B1"}
                    if _job_key(cp) not in b4_done:
                        _append_record(b4_jsonl, cp)
                        b4_done.add(_job_key(cp))
            for bm, hvar, tier in (
                ("TuRBO-SoF", "TURBO_Standalone", "standalone"),
                ("PRISM", "TURBO_Full_PRISM", "full_prism"),
            ):
                src = b1_idx.get((tname, bm, s))
                if src is not None:
                    cp = dict(src)
                    cp["block"] = "B4_host"
                    cp["variant"] = hvar
                    cp["method"] = hvar
                    cp["meta"] = {"host": "turbo", "tier": tier, "hydrated_from": "B1"}
                    if _job_key(cp) not in b4_done:
                        _append_record(b4_jsonl, cp)
                        b4_done.add(_job_key(cp))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PRISM Live-SPICE + Frontier-API Experimental Campaign")
    parser.add_argument("--blocks", type=str, default="B1,B2,B3,B4,B5", help="Comma-separated block list")
    parser.add_argument("--seeds", type=str, default="0,1,2", help="Paired seeds for SKY130 blocks B1--B4")
    parser.add_argument("--suite-c-seeds", type=str, default="0,1,2,3,4", help="Paired seeds for Suite C cross-PDK B5")
    parser.add_argument("--budget", type=int, default=675, help="Main charged SPICE condition-unit budget (15x K)")
    parser.add_argument("--llm-budget", type=int, default=6, help="Main frontier LLM API call budget")
    parser.add_argument("--workers", type=int, default=5, help="Parallel worker processes (overlaps LLM HTTP wait)")
    parser.add_argument("--cpu-slots", type=int, default=2, help="Physical CPU core slots for ngspice execution")
    parser.add_argument("--mc-trials", type=int, default=100, help="Pelgrom mismatch MC trials per run")
    args = parser.parse_args()

    os.environ["PRISM_CPU_SLOTS"] = str(args.cpu_slots)
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    sc_seeds = [int(x) for x in args.suite_c_seeds.split(",") if x.strip()]
    blocks = {b.strip().upper() for b in args.blocks.split(",") if b.strip()}

    b1_path = OUT_ROOT / "b1_main" / "runs.jsonl"
    b2_path = OUT_ROOT / "b2_ablations" / "runs.jsonl"
    b3_path = OUT_ROOT / "b3_backbones" / "runs.jsonl"
    b4_path = OUT_ROOT / "b4_scaling_transfer" / "runs.jsonl"
    b5_path = OUT_ROOT / "b5_cross_pdk_parasitics" / "runs.jsonl"

    if "B1" in blocks:
        run_job_batch(build_b1_jobs(seeds, args.budget, args.llm_budget, args.mc_trials), b1_path, args.workers)
    if b1_path.is_file():
        hydrate_identical_from_b1(b1_path, b3_path, b4_path, seeds, args.budget)
    if "B2" in blocks:
        run_job_batch(build_b2_jobs(seeds, args.budget, args.llm_budget), b2_path, args.workers)
    if "B3" in blocks:
        run_job_batch(build_b3_jobs(seeds, args.budget, args.llm_budget), b3_path, args.workers)
    if "B4" in blocks:
        run_job_batch(build_b4_jobs(seeds, args.budget, args.llm_budget), b4_path, args.workers)
    if "B5" in blocks:
        run_job_batch(build_b5_jobs(sc_seeds, args.budget, args.llm_budget), b5_path, args.workers)
        run_b5_parasitic_and_waveform_forensics(b1_path, OUT_ROOT / "b5_cross_pdk_parasitics")

    compute_summary_statistics(OUT_ROOT)
    print("Campaign execution & summary aggregation complete.", flush=True)


if __name__ == "__main__":
    main()
