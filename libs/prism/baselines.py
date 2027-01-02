"""All 8 External Top-Venue SOTA Baselines
under Strict ConditionLedger, SoF-Order, and Active-Bin Parity.

Baselines implemented:
1. ``ADO-LLM`` (Yin et al., ICCAD'24)
2. ``LEDRO`` (Kochar et al., 2025)
3. ``AutoSizer`` (Yu et al., ICML'26)
4. ``PVTSizing-2.0-Adviser`` (Kong et al., 2026)
5. ``TuRBO-SoF`` (Eriksson et al., NeurIPS'19 + SoF-Order)
6. ``CMA-ES-PPAAS`` (Hansen 2016 + Kim et al., DAC'25/ICCAD'25)
7. ``Critical-Corner-BO`` (Kong et al., DAC'24 / Shi et al., MLCAD'22)
8. ``MACE-TPE`` (Multi-acquisition / TPE + SoF-Order)
"""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
from scipy.stats import qmc
from sklearn.cluster import KMeans

from libs.prism.benchmarks import Condition, PrismTask
from libs.prism.cokriging import PrismCoKrigingSurrogate, ShiftRow
from libs.prism.llm_subspace import FrontierLLMClient
from libs.prism.optimizer import (
    OptimizationRunResult,
    PrismConfig,
    SubspaceHostOptimizer,
    compute_anytime_aucs,
    compute_candidate_fitness_and_fom,
    query_llm_axis_box,
    run_prism_optimization,
)
from libs.prism.spice_batch import ConditionLedger, SimOutcome, simulate_conditions


BASELINE_METHODS: tuple[str, ...] = (
    "ADO-LLM",
    "LEDRO",
    "AutoSizer",
    "PVTSizing-2.0-Adviser",
    "TuRBO-SoF",
    "CMA-ES-PPAAS",
    "Critical-Corner-BO",
    "MACE-TPE",
)


# ---------------------------------------------------------------------------
# Shared Exact SoF-Order Evaluator for Non-Gate Baselines
# ---------------------------------------------------------------------------
class ExactSoFEvaluator:
    """Evaluates candidates with nominal-first Skip-on-Fail + failure-ranked corner order."""

    def __init__(
        self,
        task: PrismTask,
        conds: list[Condition],
        ledger: ConditionLedger,
        single_deck: bool = False,
        c_par_ff: float = 0.0,
    ) -> None:
        self.task = task
        self.conds = conds
        self.K = len(conds)
        self.ledger = ledger
        self.single_deck = single_deck
        self.c_par_ff = c_par_ff
        self.fail_counts = np.zeros(self.K, dtype=float)
        self.test_counts = np.zeros(self.K, dtype=float)
        self.margin_sums = np.zeros(self.K, dtype=float)
        self.last_obs_f: dict[int, float] = {}

    def _record(self, k: int, g: np.ndarray) -> None:
        self.test_counts[k] += 1.0
        if np.any(g < 0.0):
            self.fail_counts[k] += 1.0
        self.margin_sums[k] += float(np.min(np.clip(g, -50.0, 50.0)))

    def order_remaining(self, rem: list[int]) -> list[int]:
        rate = (self.fail_counts + 1.0) / (self.test_counts + 2.0)
        mm = self.margin_sums / np.maximum(self.test_counts, 1.0)
        return sorted(rem, key=lambda k: (-rate[k], mm[k], k))

    def eval_candidate(
        self,
        x: np.ndarray,
        force_full: bool = False,
    ) -> tuple[bool, float, float, float, float, dict[int, np.ndarray]]:
        """Return ``(closed_all_k, fitness, fom, worst_margin, worst_obj_raw, obs_g)``."""
        nom_map = simulate_conditions(
            task=self.task,
            x=x,
            conditions=[self.conds[0]],
            ledger=self.ledger,
            deck_kind="active_bin",
            single_deck=self.single_deck,
            c_par_ff=self.c_par_ff,
        )
        nom = nom_map[self.conds[0].key]
        g0 = self.task.margins(nom.metrics) if nom.ok else np.full(len(self.task.specs), -50.0)
        f0 = self.task.objective_value(nom.metrics) if nom.ok else np.inf
        self._record(0, g0)
        obs_g: dict[int, np.ndarray] = {0: g0}
        obs_f: list[float] = [f0]
        self.last_obs_f = {0: f0}

        if not force_full and (not bool(np.all(g0 >= 0.0)) or self.ledger.exhausted):
            fit, fom, wm, wo = compute_candidate_fitness_and_fom(
                self.task, g0[None, :], obs_f, False
            )
            return False, fit, fom, wm, wo, obs_g

        order = self.order_remaining(list(range(1, self.K)))
        all_ok = bool(np.all(g0 >= 0.0))
        for k_i in order:
            if self.ledger.exhausted:
                all_ok = False
                break
            rmap = simulate_conditions(
                task=self.task,
                x=x,
                conditions=[self.conds[k_i]],
                ledger=self.ledger,
                deck_kind="active_bin",
                single_deck=self.single_deck,
                c_par_ff=self.c_par_ff,
            )
            ro = rmap[self.conds[k_i].key]
            gk = self.task.margins(ro.metrics) if ro.ok else np.full(len(self.task.specs), -50.0)
            fk = self.task.objective_value(ro.metrics) if ro.ok else np.inf
            obs_g[k_i] = gk
            obs_f.append(fk)
            self.last_obs_f[k_i] = fk
            self._record(k_i, gk)
            if np.any(gk < 0.0):
                all_ok = False
                if not force_full:
                    break

        complete = len(obs_g) == self.K
        feas = all_ok and complete
        G_mat = np.vstack([obs_g[k] for k in sorted(obs_g)])
        fit, fom, wm, wo = compute_candidate_fitness_and_fom(self.task, G_mat, obs_f, feas)
        return feas, fit, fom, wm, wo, obs_g


def _finalize_baseline_result(
    method: str,
    task: PrismTask,
    conds: list[Condition],
    seed: int,
    t_wall0: float,
    ledger: ConditionLedger,
    inc_closed: bool,
    inc_x: np.ndarray,
    inc_wm: float,
    inc_obj_raw: float,
    inc_fom: float,
    best_any_x: np.ndarray,
    sims_at_close: int | None,
    trace: list[dict[str, Any]],
    c_par_ff: float = 0.0,
    run_pelgrom_mc_trials: int = 0,
    final_cert: dict[str, Any] | None = None,
    cert_trace: list[dict[str, Any]] | None = None,
) -> OptimizationRunResult:
    # Record closed-loop wall-clock BEFORE any out-of-loop diagnostic check or Pelgrom MC!
    wall_s = max(0.0, (time.perf_counter() - t_wall0) - ledger.excluded_seconds)
    final_x = inc_x if inc_closed else best_any_x
    if not inc_closed:
        chk_map = simulate_conditions(
            task=task,
            x=final_x,
            conditions=conds,
            ledger=None,
            deck_kind="active_bin",
            single_deck=True,
            c_par_ff=c_par_ff,
        )
        G_chk = np.vstack(
            [
                task.margins(chk_map[c.key].metrics) if chk_map[c.key].ok else np.full(len(task.specs), -50.0)
                for c in conds
            ]
        )
        f_chk = [task.objective_value(chk_map[c.key].metrics) if chk_map[c.key].ok else np.inf for c in conds]
        # NEVER promote inc_closed=True or award feasible FoM (>0.85) outside budget_sims!
        _, rep_fom, inc_wm, inc_obj_raw = compute_candidate_fitness_and_fom(task, G_chk, f_chk, False)
        inc_fom = min(rep_fom, 0.85)

    fom_auc, feas_auc = compute_anytime_aucs(trace, ledger.budget)

    mc_res: dict[str, Any] = {}
    if run_pelgrom_mc_trials > 0:
        from libs.prism.spice_batch import evaluate_pelgrom_mc

        mc_res = evaluate_pelgrom_mc(
            task=task,
            x=final_x,
            n_trials=run_pelgrom_mc_trials,
            seed=seed + 500,
            c_par_ff=c_par_ff,
        )

    inc_norm = inc_obj_raw / task.objective_scale if np.isfinite(inc_obj_raw) else 20.0
    return OptimizationRunResult(
        method=method,
        task_name=task.name,
        suite=task.suite,
        pdk=task.pdk,
        seed=seed,
        closed_45pvt=inc_closed,
        best_x=[round(float(v), 6) for v in final_x],
        best_worst_margin=round(float(inc_wm), 4),
        best_objective_raw=float(inc_obj_raw),
        best_objective_norm=round(float(inc_norm), 5),
        best_fom=round(float(inc_fom), 4),
        sims_at_first_close=sims_at_close,
        anytime_fom_auc=fom_auc,
        anytime_feas_auc=feas_auc,
        total_charged_sims=ledger.charged_sims,
        audit_sims=ledger.audit_sims,
        incumbent_sims=ledger.incumbent_sims,
        ngspice_invocations=ledger.ngspice_invocations,
        wall_clock_s=round(wall_s, 3),
        spice_s=round(ledger.spice_seconds, 3),
        surrogate_s=round(ledger.surrogate_seconds, 3),
        llm_s=round(ledger.llm_seconds, 3),
        llm_calls=ledger.llm_calls,
        llm_prompt_tokens=ledger.llm_prompt_tokens,
        llm_completion_tokens=ledger.llm_completion_tokens,
        final_certificate=final_cert or {},
        certificate_trace=cert_trace or [],
        trajectory=trace,
        pelgrom_mc=mc_res,
    )


# ---------------------------------------------------------------------------
# Prompts for LLM-Guided External Baselines
# ---------------------------------------------------------------------------
ADO_LLM_PROMPT = """You are ADO-LLM, an analog circuit sizing agent proposing normalized design vectors x in [0, 1]^d alongside Bayesian Optimization.
Given top-performing historical designs and their PVT margins, propose 4 diverse promising candidate points in [0, 1]^d.
Return ONLY valid JSON:
{"candidates": [{"<var_name>": <float in [0, 1]>, ...}, ...]}"""

AUTOSIZER_PROMPT = """You are AutoSizer, a two-loop reflective analog sizing agent.
Given optimization progress and PVT bottlenecks, refine axis-aligned bounds [lo_i, hi_i] in [0, 1]^d, select GP exploration beta_lcb in [0.5, 3.0], and propose 2 restart points.
Return ONLY valid JSON:
{
  "beta_lcb": <float>,
  "bounds": {"<var_name>": [lo, hi], ...},
  "restarts": [{"<var_name>": <float in [0, 1]>, ...}]
}"""

PVTSIZING2_PROMPT = """You are the PVTSizing-2.0 LLM Adviser. Given conflicting PVT corner margins at the current best design, output up to 2 coordinate adjustment directions in [-0.3, 0.3]^d.
Return ONLY valid JSON:
{"directions": [{"<var_name>": <float in [-0.3, 0.3]>, ...}]}"""


def _dict_to_point(d_map: dict[str, Any], task: PrismTask, fallback: np.ndarray) -> np.ndarray:
    x = fallback.copy()
    low_map = {v.name.lower(): i for i, v in enumerate(task.variables)}
    for k, val in (d_map or {}).items():
        idx = low_map.get(str(k).lower())
        if idx is not None:
            try:
                x[idx] = float(np.clip(float(val), 0.0, 1.0))
            except (TypeError, ValueError):
                pass
    return x


# ---------------------------------------------------------------------------
# Public Baseline Dispatcher
# ---------------------------------------------------------------------------
def run_baseline(
    method: str,
    task: PrismTask,
    budget_sims: int = 1800,
    budget_llm: int = 8,
    llm_model: str = "claude-sonnet-5",
    seed: int = 0,
    k_subgrid: int | None = None,
    c_par_ff: float = 0.0,
    run_pelgrom_mc_trials: int = 0,
) -> OptimizationRunResult:
    """Run any of the 8 published baselines under identical ConditionLedger & Active-Bin rules."""
    # Direct configuration mappings for pure numerical / LEDRO baselines
    if method == "TuRBO-SoF":
        return run_prism_optimization(
            task=task,
            cfg=PrismConfig(
                budget_sims=budget_sims,
                budget_llm=0,
                host="turbo",
                deck_kind="active_bin",
                single_deck=False,
                use_symmetry=False,
                use_llm_subspace=False,
                use_cokriging_gate=False,
                use_martingale_gate=False,
                k_subgrid=k_subgrid,
                c_par_ff=c_par_ff,
            ),
            seed=seed,
            method_label=method,
            run_pelgrom_mc_trials=run_pelgrom_mc_trials,
        )

    if method == "CMA-ES-PPAAS":
        return run_prism_optimization(
            task=task,
            cfg=PrismConfig(
                budget_sims=budget_sims,
                budget_llm=0,
                host="cmaes",
                deck_kind="active_bin",
                single_deck=False,
                use_symmetry=False,
                use_llm_subspace=False,
                use_cokriging_gate=False,
                use_martingale_gate=False,
                k_subgrid=k_subgrid,
                c_par_ff=c_par_ff,
            ),
            seed=seed,
            method_label=method,
            run_pelgrom_mc_trials=run_pelgrom_mc_trials,
        )

    if method == "MACE-TPE":
        return run_prism_optimization(
            task=task,
            cfg=PrismConfig(
                budget_sims=budget_sims,
                budget_llm=0,
                host="tpe",
                deck_kind="active_bin",
                single_deck=False,
                use_symmetry=False,
                use_llm_subspace=False,
                use_cokriging_gate=False,
                use_martingale_gate=False,
                k_subgrid=k_subgrid,
                c_par_ff=c_par_ff,
            ),
            seed=seed,
            method_label=method,
            run_pelgrom_mc_trials=run_pelgrom_mc_trials,
        )

    if method == "LEDRO":
        return run_prism_optimization(
            task=task,
            cfg=PrismConfig(
                budget_sims=budget_sims,
                budget_llm=budget_llm,
                llm_model=llm_model,
                host="turbo",
                deck_kind="active_bin",
                single_deck=False,
                use_symmetry=False,
                use_llm_subspace=False,
                axis_box_instead=True,
                use_cokriging_gate=False,
                use_martingale_gate=False,
                k_subgrid=k_subgrid,
                c_par_ff=c_par_ff,
            ),
            seed=seed,
            method_label=method,
            run_pelgrom_mc_trials=run_pelgrom_mc_trials,
        )

    if method == "ADO-LLM":
        return _run_ado_llm(
            task, budget_sims, budget_llm, llm_model, seed, k_subgrid, c_par_ff, run_pelgrom_mc_trials
        )
    if method == "AutoSizer":
        return _run_autosizer(
            task, budget_sims, budget_llm, llm_model, seed, k_subgrid, c_par_ff, run_pelgrom_mc_trials
        )
    if method == "PVTSizing-2.0-Adviser":
        return _run_pvtsizing2(
            task, budget_sims, budget_llm, llm_model, seed, k_subgrid, c_par_ff, run_pelgrom_mc_trials
        )
    if method == "Critical-Corner-BO":
        return _run_critical_corner_bo(
            task, budget_sims, seed, k_subgrid, c_par_ff, run_pelgrom_mc_trials
        )
    raise KeyError(f"unknown baseline {method!r}")


def _run_ado_llm(
    task: PrismTask,
    budget_sims: int,
    budget_llm: int,
    llm_model: str,
    seed: int,
    k_subgrid: int | None,
    c_par_ff: float,
    mc_trials: int,
) -> OptimizationRunResult:
    t0 = time.perf_counter()
    conds = task.grid(k_sub=k_subgrid)
    ledger = ConditionLedger(budget=budget_sims)
    ev = ExactSoFEvaluator(task, conds, ledger, single_deck=False, c_par_ff=c_par_ff)
    host = SubspaceHostOptimizer(dim=task.dim, pi_orbit=np.eye(task.dim), host_kind="turbo", seed=seed)
    llm = FrontierLLMClient(model=llm_model)

    sobol = qmc.Sobol(d=task.dim, scramble=True, seed=seed + 101)
    queue: list[np.ndarray] = list(sobol.random(16))
    llm_triggers = [int(round(budget_sims * f)) for f in np.linspace(0.10, 0.85, budget_llm)] if budget_llm > 0 else []
    llm_done = 0

    inc_closed = False
    inc_x = np.full(task.dim, 0.5)
    inc_wm, inc_obj, inc_fom = -50.0, np.inf, 0.0
    best_any_x, best_any_fit = inc_x.copy(), np.inf
    best_margins_summary: dict[str, Any] = {}
    sims_close: int | None = None
    trace: list[dict[str, Any]] = []
    did = 0

    while not ledger.exhausted:
        if did >= 16 and llm_done < len(llm_triggers) and ledger.charged_sims >= llm_triggers[llm_done]:
            order = np.argsort(host.Y)[:4]
            elites = [
                {
                    "fitness": round(float(host.Y[i]), 3),
                    "x": {v.name: round(float(host.X[i][vi]), 3) for vi, v in enumerate(task.variables)},
                }
                for i in order
            ]
            res = llm.chat_json(
                ADO_LLM_PROMPT,
                json.dumps({"task": task.name, "topology": task.topology_summary, "top_designs": elites, "worst_margins": best_margins_summary}),
                ledger=ledger,
                cache_salt=f"adollm_{task.name}_ep{llm_done}_s{seed}",
            )
            if res.ok and isinstance(res.parsed.get("candidates"), list):
                for item in res.parsed["candidates"][:3]:
                    if isinstance(item, dict):
                        queue.append(_dict_to_point(item, task, best_any_x))
            llm_done += 1

        x_cand = queue.pop(0) if queue else host.suggest()
        s_prev = ledger.charged_sims
        feas, fit, fom, wm, wo, obs_g = ev.eval_candidate(x_cand)
        host.observe(x_cand, fit)
        if fit < best_any_fit:
            best_any_fit = fit
            best_any_x = x_cand.copy()
            wk = min(obs_g, key=lambda ki: float(np.min(obs_g[ki])))
            best_margins_summary = {s.metric: round(float(obs_g[wk][mi]), 3) for mi, s in enumerate(task.specs)}
        if feas:
            if not inc_closed:
                sims_close = ledger.charged_sims
            if (not inc_closed) or (wo < inc_obj):
                inc_closed, inc_x, inc_wm, inc_obj, inc_fom = True, x_cand.copy(), wm, wo, fom

        prev_best_fom = trace[-1]["best_fom"] if trace else 0.0
        trace.append(
            {
                "design_id": did,
                "sims": ledger.charged_sims,
                "sims_step": ledger.charged_sims - s_prev,
                "wall_s": round(max(0.0, (time.perf_counter() - t0) - ledger.excluded_seconds), 3),
                "decision": "exact_pass" if feas else "sof_fail",
                "closed": inc_closed,
                "best_fom": round(inc_fom if inc_closed else max(prev_best_fom, min(fom, 0.85)), 4),
            }
        )
        did += 1

    return _finalize_baseline_result(
        "ADO-LLM", task, conds, seed, t0, ledger, inc_closed, inc_x, inc_wm, inc_obj, inc_fom, best_any_x, sims_close, trace, c_par_ff, mc_trials
    )


def _run_autosizer(
    task: PrismTask,
    budget_sims: int,
    budget_llm: int,
    llm_model: str,
    seed: int,
    k_subgrid: int | None,
    c_par_ff: float,
    mc_trials: int,
) -> OptimizationRunResult:
    t0 = time.perf_counter()
    conds = task.grid(k_sub=k_subgrid)
    ledger = ConditionLedger(budget=budget_sims)
    ev = ExactSoFEvaluator(task, conds, ledger, single_deck=False, c_par_ff=c_par_ff)
    host = SubspaceHostOptimizer(dim=task.dim, pi_orbit=np.eye(task.dim), host_kind="turbo", seed=seed)
    llm = FrontierLLMClient(model=llm_model)

    sobol = qmc.Sobol(d=task.dim, scramble=True, seed=seed + 101)
    queue: list[np.ndarray] = list(sobol.random(16))
    llm_triggers = [int(round(budget_sims * f)) for f in np.linspace(0.10, 0.85, budget_llm)] if budget_llm > 0 else []
    llm_done = 0
    axis_box: tuple[np.ndarray, np.ndarray] | None = None
    beta_lcb: float | None = None

    inc_closed = False
    inc_x = np.full(task.dim, 0.5)
    inc_wm, inc_obj, inc_fom = -50.0, np.inf, 0.0
    best_any_x, best_any_fit = inc_x.copy(), np.inf
    best_margins_summary: dict[str, Any] = {}
    sims_close: int | None = None
    trace: list[dict[str, Any]] = []
    did = 0

    while not ledger.exhausted:
        if did >= 16 and llm_done < len(llm_triggers) and ledger.charged_sims >= llm_triggers[llm_done]:
            res = llm.chat_json(
                AUTOSIZER_PROMPT,
                json.dumps(
                    {
                        "task": task.name,
                        "epoch": llm_done,
                        "best_x": {v.name: round(float(best_any_x[i]), 3) for i, v in enumerate(task.variables)},
                        "worst_margins": best_margins_summary,
                    }
                ),
                ledger=ledger,
                cache_salt=f"autosizer_{task.name}_ep{llm_done}_s{seed}",
            )
            if res.ok and res.parsed:
                raw_beta = res.parsed.get("beta_lcb")
                if raw_beta is not None:
                    try:
                        beta_lcb = float(np.clip(float(raw_beta), 0.5, 3.0))
                    except (TypeError, ValueError):
                        pass
                bmap = res.parsed.get("bounds")
                if isinstance(bmap, dict):
                    lo = np.zeros(task.dim)
                    hi = np.ones(task.dim)
                    low_idx = {v.name.lower(): i for i, v in enumerate(task.variables)}
                    for k, pair in bmap.items():
                        idx = low_idx.get(str(k).lower())
                        if idx is not None and isinstance(pair, (list, tuple)) and len(pair) == 2:
                            try:
                                a, b = float(pair[0]), float(pair[1])
                                lo[idx] = float(np.clip(min(a, best_any_x[idx] - 0.08), 0.0, 0.90))
                                hi[idx] = float(np.clip(max(b, lo[idx] + 0.12, best_any_x[idx] + 0.08), 0.10, 1.0))
                            except (TypeError, ValueError):
                                pass
                    axis_box = (lo, hi)
                for rpt in (res.parsed.get("restarts") or [])[:2]:
                    if isinstance(rpt, dict):
                        queue.append(_dict_to_point(rpt, task, best_any_x))
            llm_done += 1

        x_cand = queue.pop(0) if queue else host.suggest(axis_box=axis_box, beta_override=beta_lcb)
        s_prev = ledger.charged_sims
        feas, fit, fom, wm, wo, obs_g = ev.eval_candidate(x_cand)
        host.observe(x_cand, fit)
        if fit < best_any_fit:
            best_any_fit = fit
            best_any_x = x_cand.copy()
            wk = min(obs_g, key=lambda ki: float(np.min(obs_g[ki])))
            best_margins_summary = {s.metric: round(float(obs_g[wk][mi]), 3) for mi, s in enumerate(task.specs)}
        if feas:
            if not inc_closed:
                sims_close = ledger.charged_sims
            if (not inc_closed) or (wo < inc_obj):
                inc_closed, inc_x, inc_wm, inc_obj, inc_fom = True, x_cand.copy(), wm, wo, fom

        prev_best_fom = trace[-1]["best_fom"] if trace else 0.0
        trace.append(
            {
                "design_id": did,
                "sims": ledger.charged_sims,
                "sims_step": ledger.charged_sims - s_prev,
                "wall_s": round(max(0.0, (time.perf_counter() - t0) - ledger.excluded_seconds), 3),
                "decision": "exact_pass" if feas else "sof_fail",
                "closed": inc_closed,
                "best_fom": round(inc_fom if inc_closed else max(prev_best_fom, min(fom, 0.85)), 4),
            }
        )
        did += 1

    return _finalize_baseline_result(
        "AutoSizer", task, conds, seed, t0, ledger, inc_closed, inc_x, inc_wm, inc_obj, inc_fom, best_any_x, sims_close, trace, c_par_ff, mc_trials
    )


def _run_pvtsizing2(
    task: PrismTask,
    budget_sims: int,
    budget_llm: int,
    llm_model: str,
    seed: int,
    k_subgrid: int | None,
    c_par_ff: float,
    mc_trials: int,
) -> OptimizationRunResult:
    t0 = time.perf_counter()
    conds = task.grid(k_sub=k_subgrid)
    ledger = ConditionLedger(budget=budget_sims)
    ev = ExactSoFEvaluator(task, conds, ledger, single_deck=False, c_par_ff=c_par_ff)
    host = SubspaceHostOptimizer(dim=task.dim, pi_orbit=np.eye(task.dim), host_kind="turbo", seed=seed)
    llm = FrontierLLMClient(model=llm_model)

    sobol = qmc.Sobol(d=task.dim, scramble=True, seed=seed + 101)
    queue: list[np.ndarray] = list(sobol.random(16))
    llm_done = 0
    stall_steps = 0

    inc_closed = False
    inc_x = np.full(task.dim, 0.5)
    inc_wm, inc_obj, inc_fom = -50.0, np.inf, 0.0
    best_any_x, best_any_fit = inc_x.copy(), np.inf
    best_margins_summary: dict[str, Any] = {}
    sims_close: int | None = None
    trace: list[dict[str, Any]] = []
    did = 0

    while not ledger.exhausted:
        if did >= 16 and stall_steps >= 5 and llm_done < budget_llm and not queue:
            res = llm.chat_json(
                PVTSIZING2_PROMPT,
                json.dumps(
                    {
                        "task": task.name,
                        "best_x": {v.name: round(float(best_any_x[i]), 3) for i, v in enumerate(task.variables)},
                        "conflicting_margins": best_margins_summary,
                    }
                ),
                ledger=ledger,
                cache_salt=f"pvts2_{task.name}_ep{llm_done}_s{seed}",
            )
            if res.ok and isinstance(res.parsed.get("directions"), list):
                low_idx = {v.name.lower(): i for i, v in enumerate(task.variables)}
                for d_item in res.parsed["directions"][:2]:
                    if isinstance(d_item, dict):
                        step_v = np.zeros(task.dim)
                        for k, val in d_item.items():
                            idx = low_idx.get(str(k).lower())
                            if idx is not None:
                                try:
                                    step_v[idx] = float(np.clip(float(val), -0.30, 0.30))
                                except (TypeError, ValueError):
                                    pass
                        queue.append(np.clip(best_any_x + step_v, 0.0, 1.0))
            llm_done += 1
            stall_steps = 0

        x_cand = queue.pop(0) if queue else host.suggest()
        s_prev = ledger.charged_sims
        feas, fit, fom, wm, wo, obs_g = ev.eval_candidate(x_cand)
        host.observe(x_cand, fit)
        if fit < best_any_fit - 1e-4:
            best_any_fit = fit
            best_any_x = x_cand.copy()
            stall_steps = 0
            sorted_k = sorted(obs_g, key=lambda ki: float(np.min(obs_g[ki])))[:2]
            best_margins_summary = {
                conds[ki].key: {s.metric: round(float(obs_g[ki][mi]), 3) for mi, s in enumerate(task.specs)}
                for ki in sorted_k
            }
        else:
            stall_steps += 1
        if feas:
            if not inc_closed:
                sims_close = ledger.charged_sims
            if (not inc_closed) or (wo < inc_obj):
                inc_closed, inc_x, inc_wm, inc_obj, inc_fom = True, x_cand.copy(), wm, wo, fom

        prev_best_fom = trace[-1]["best_fom"] if trace else 0.0
        trace.append(
            {
                "design_id": did,
                "sims": ledger.charged_sims,
                "sims_step": ledger.charged_sims - s_prev,
                "wall_s": round(max(0.0, (time.perf_counter() - t0) - ledger.excluded_seconds), 3),
                "decision": "exact_pass" if feas else "sof_fail",
                "closed": inc_closed,
                "best_fom": round(inc_fom if inc_closed else max(prev_best_fom, min(fom, 0.85)), 4),
            }
        )
        did += 1

    return _finalize_baseline_result(
        "PVTSizing-2.0-Adviser", task, conds, seed, t0, ledger, inc_closed, inc_x, inc_wm, inc_obj, inc_fom, best_any_x, sims_close, trace, c_par_ff, mc_trials
    )


def _run_critical_corner_bo(
    task: PrismTask,
    budget_sims: int,
    seed: int,
    k_subgrid: int | None,
    c_par_ff: float,
    mc_trials: int,
) -> OptimizationRunResult:
    """K-Means 6-critical-corner search + full-PVT verification on incumbent candidates."""
    t0 = time.perf_counter()
    conds = task.grid(k_sub=k_subgrid)
    K = len(conds)
    ledger = ConditionLedger(budget=budget_sims)
    ev = ExactSoFEvaluator(task, conds, ledger, single_deck=False, c_par_ff=c_par_ff)
    host = SubspaceHostOptimizer(dim=task.dim, pi_orbit=np.eye(task.dim), host_kind="turbo", seed=seed)

    sobol = qmc.Sobol(d=task.dim, scramble=True, seed=seed + 101)
    init_pts = list(sobol.random(16))
    warm_profiles: list[np.ndarray] = []

    inc_closed = False
    inc_x = np.full(task.dim, 0.5)
    inc_wm, inc_obj, inc_fom = -50.0, np.inf, 0.0
    best_any_x, best_any_fit = inc_x.copy(), np.inf
    sims_close: int | None = None
    trace: list[dict[str, Any]] = []
    crit_indices: list[int] = list(range(1, min(7, K)))
    did = 0

    while not ledger.exhausted:
        s_prev = ledger.charged_sims
        if did < len(init_pts) and ledger.remaining >= K:
            x_cand = init_pts[did]
            feas, fit, fom, wm, wo, obs_g = ev.eval_candidate(x_cand, force_full=(did < 3))
            if len(obs_g) == K:
                prof = np.array([float(np.min(obs_g[k])) for k in range(1, K)], dtype=float)
                warm_profiles.append(prof)
                if len(warm_profiles) >= 3 and K > 7:
                    V = np.stack(warm_profiles, axis=1)
                    V = (V - np.mean(V, axis=1, keepdims=True)) / (np.std(V, axis=1, keepdims=True) + 1e-6)
                    n_cl = min(6, K - 1)
                    labels = KMeans(n_clusters=n_cl, n_init=5, random_state=seed).fit_predict(V)
                    mean_m = np.mean(np.stack(warm_profiles, axis=0), axis=0)
                    crit = []
                    for cl in range(n_cl):
                        mem = np.nonzero(labels == cl)[0]
                        if len(mem):
                            crit.append(int(mem[np.argmin(mean_m[mem])]) + 1)
                    crit_indices = sorted(crit)
        else:
            x_cand = host.suggest()
            # Simulate nominal + critical corners only; if all pass and beat inc_obj, verify full grid!
            nom_map = simulate_conditions(task, x_cand, [conds[0]], ledger=ledger, deck_kind="active_bin", single_deck=False, c_par_ff=c_par_ff)
            nom = nom_map[conds[0].key]
            g0 = task.margins(nom.metrics) if nom.ok else np.full(len(task.specs), -50.0)
            f0 = task.objective_value(nom.metrics) if nom.ok else np.inf
            obs_g = {0: g0}
            obs_f = [f0]
            crit_ok = bool(np.all(g0 >= 0.0))
            if crit_ok:
                for ck in crit_indices:
                    if ledger.exhausted:
                        crit_ok = False
                        break
                    rm = simulate_conditions(task, x_cand, [conds[ck]], ledger=ledger, deck_kind="active_bin", single_deck=False, c_par_ff=c_par_ff)[conds[ck].key]
                    gk = task.margins(rm.metrics) if rm.ok else np.full(len(task.specs), -50.0)
                    obs_g[ck] = gk
                    obs_f.append(task.objective_value(rm.metrics) if rm.ok else np.inf)
                    if np.any(gk < 0.0):
                        crit_ok = False
                        break
            feas = False
            if crit_ok and max(obs_f) < inc_obj and ledger.remaining > 0:
                # Verify remaining corners for exact incumbent honesty
                all_ok = True
                for rk in range(1, K):
                    if rk in obs_g:
                        continue
                    if ledger.exhausted:
                        all_ok = False
                        break
                    rm = simulate_conditions(task, x_cand, [conds[rk]], ledger=ledger, charge_kind="incumbent", deck_kind="active_bin", single_deck=False, c_par_ff=c_par_ff)[conds[rk].key]
                    gk = task.margins(rm.metrics) if rm.ok else np.full(len(task.specs), -50.0)
                    obs_g[rk] = gk
                    obs_f.append(task.objective_value(rm.metrics) if rm.ok else np.inf)
                    if np.any(gk < 0.0):
                        all_ok = False
                        break
                feas = all_ok and (len(obs_g) == K)
            G_mat = np.vstack([obs_g[k] for k in sorted(obs_g)])
            # Note: Critical-Corner BO treats crit_ok (unescalated) as believed feasible for GP!
            fit, fom, wm, wo = compute_candidate_fitness_and_fom(task, G_mat, obs_f, feas or (crit_ok and max(obs_f) >= inc_obj))

        host.observe(x_cand, fit)
        if fit < best_any_fit:
            best_any_fit = fit
            best_any_x = x_cand.copy()
        if feas:
            if not inc_closed:
                sims_close = ledger.charged_sims
            if (not inc_closed) or (wo < inc_obj):
                inc_closed, inc_x, inc_wm, inc_obj, inc_fom = True, x_cand.copy(), wm, wo, fom

        prev_best_fom = trace[-1]["best_fom"] if trace else 0.0
        trace.append(
            {
                "design_id": did,
                "sims": ledger.charged_sims,
                "sims_step": ledger.charged_sims - s_prev,
                "wall_s": round(max(0.0, (time.perf_counter() - t0) - ledger.excluded_seconds), 3),
                "decision": "exact_pass" if feas else "crit_eval",
                "closed": inc_closed,
                "best_fom": round(inc_fom if inc_closed else max(prev_best_fom, min(fom, 0.85)), 4),
            }
        )
        did += 1

    return _finalize_baseline_result(
        "Critical-Corner-BO", task, conds, seed, t0, ledger, inc_closed, inc_x, inc_wm, inc_obj, inc_fom, best_any_x, sims_close, trace, c_par_ff, mc_trials
    )

