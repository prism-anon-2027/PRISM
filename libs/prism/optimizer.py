"""Unified PRISM Closed-Loop Sizing Optimizer, Plug-and-Play Host Adapters,
and Ablation Engine (A0--A5 + Leave-One-Out).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import time
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from scipy.stats import qmc

from libs.prism.benchmarks import Condition, PrismTask
from libs.prism.cokriging import (
    PrismCoKrigingSurrogate,
    ShiftRow,
    compute_optimistic_lcb_objective,
)
from libs.prism.llm_subspace import (
    FrontierLLMClient,
    LieSubspaceState,
    synthesize_prism_subspace,
)
from libs.prism.martingale_gate import (
    CertificateSnapshot,
    MartingaleGateConfig,
    PrismMartingaleController,
)
from libs.prism.spice_batch import (
    ConditionLedger,
    SimOutcome,
    simulate_conditions,
)


@dataclass
class PrismConfig:
    """Configuration for Full PRISM and its cumulative / leave-one-out ablations."""

    budget_sims: int = 1800
    budget_llm: int = 8
    llm_model: str = "claude-sonnet-5"
    host: str = "turbo"               # "turbo" | "cmaes" | "tpe"
    n_init_sobol: int = 16            # Initial Sobol warm-start points (SoF-Order)
    n_full_anchors: int = 1
    r_subspace: int = 5
    gamma_perp_init: float = 0.18
    gamma_perp_final: float = 0.06

    # Module / Ablation Switches
    deck_kind: str = "active_bin"     # "active_bin" | "trimmed" | "full"
    single_deck: bool = True          # True (PRISM A1+) | False (A0 per-condition ngspice spawn)
    use_symmetry: bool = True         # Pi_O netlist symmetry projection (A2+)
    use_llm_subspace: bool = True     # PRISM-Subspace LLM Lie basis (A3+)
    axis_box_instead: bool = False    # LOO: replace Lie subspace with LLM axis-aligned box
    use_op_telemetry: bool = True     # Inject BSIM4 .op telemetry into LLM + CoKriging
    use_cokriging_gate: bool = True   # Enable selective gate vs exact SoF-Order (A4+/A5)
    use_residual_cond: bool = True    # Shrunk PSD residual conditioning across corners
    use_martingale_gate: bool = True  # Enable online Trust-Pass + Knapsack CS (A5) vs exact-only CoKrig order (A4)
    kappa_inc: float = 2.5            # Pre-coin Optimistic LCB factor (0.0 = point incumbent LOO)
    boundary_importance: bool = True  # Exponential boundary propensity vs uniform_pi=0.12
    static_q: float | None = None     # Uncalibrated static threshold LOO
    batch_size: int = 3               # Conditions per sequential verification round
    refit_every: int = 10             # Surrogate refit cadence (nominal-passing candidates)
    k_subgrid: int | None = None      # Optional PVT sub-grid size K in {9, 15, 27, 45}
    c_par_ff: float = 0.0             # Optional lumped parasitic capacitance (fF)
    shadow_oracle: bool = False       # Out-of-budget exact shadow oracle for certificate tightness plots


@dataclass
class CandidateRecord:
    """Per-candidate evaluation trace."""

    design_id: int
    x: list[float]
    decision: str                     # fail_nominal | exact_fail | exact_pass | escalated_pass | escalated_fail | trust_pass | audited_pass | audited_fail
    exact_verified_all_k: bool
    believed_feasible: bool
    charged_sims_cum: int
    charged_sims_step: int
    wall_seconds_cum: float
    worst_margin: float               # >= 0 iff feasible across evaluated/conditioned corners
    objective_raw: float              # raw worst-corner objective (e.g. W, ppm/C, J)
    objective_norm: float             # objective_raw / objective_scale
    fitness: float                    # scalar minimized by host optimizer
    composite_fom: float              # higher is better
    q_t: float | None = None
    audit_pi: float | None = None
    audited: bool = False
    prism_u_fpr: float | None = None


@dataclass
class OptimizationRunResult:
    """Complete summary and trajectory of one sizing run."""

    method: str
    task_name: str
    suite: str
    pdk: str
    seed: int
    closed_45pvt: bool
    best_x: list[float]
    best_worst_margin: float
    best_objective_raw: float
    best_objective_norm: float
    best_fom: float
    sims_at_first_close: int | None
    anytime_fom_auc: float
    anytime_feas_auc: float
    total_charged_sims: int
    audit_sims: int
    incumbent_sims: int
    ngspice_invocations: int
    wall_clock_s: float
    spice_s: float
    surrogate_s: float
    llm_s: float
    llm_calls: int
    llm_prompt_tokens: int
    llm_completion_tokens: int
    final_certificate: dict[str, Any] = field(default_factory=dict)
    certificate_trace: list[dict[str, Any]] = field(default_factory=list)
    trajectory: list[dict[str, Any]] = field(default_factory=list)
    pelgrom_mc: dict[str, Any] = field(default_factory=dict)


def compute_candidate_fitness_and_fom(
    task: PrismTask,
    margins_matrix: np.ndarray,
    obj_values: list[float],
    feasible: bool,
) -> tuple[float, float, float, float]:
    """Return ``(fitness_to_minimize, composite_fom, worst_margin, worst_obj_raw)``.

    Enforces strict 3-tier lexicographic monotonicity under Skip-on-Fail (shared across PRISM and all baselines):
    - Tier 1 (K-corner feasible, ``fitness < 9.5``): minimizes normalized worst-corner objective.
    - Tier 2 (nominal-passing ``G[0] >= 0``, corner-infeasible, ``fitness in [10.0, 29.5)``):
      monotonically rewards surviving more PVT corners and smaller worst-corner violations,
      strictly dominating nominal-failing candidates that were never evaluated on hard corners.
    - Tier 3 (nominal-failing ``any(G[0] < 0)``, ``fitness >= 30.0``): smoothly penalizes nominal
      multi-spec violations toward the nominal-feasibility boundary.
    """
    G = np.clip(margins_matrix, -50.0, 50.0)
    per_spec_worst = np.min(G, axis=0)
    worst_margin = float(np.min(per_spec_worst))
    valid_objs = [v for v in obj_values if np.isfinite(v)]
    worst_obj_raw = float(max(valid_objs)) if valid_objs else np.inf
    worst_obj_norm = worst_obj_raw / task.objective_scale if np.isfinite(worst_obj_raw) else 20.0

    if feasible and worst_margin >= 0.0:
        fitness = float(min(worst_obj_norm, 9.5) - 0.04 * min(worst_margin, 2.5))
        fom = float(1.0 + 1.0 / (0.25 + max(worst_obj_norm, 0.02)) + 0.08 * min(worst_margin, 2.5))
    else:
        nom_row = G[0]
        if bool(np.all(nom_row >= 0.0)):
            viol_sum = float(np.sum(np.maximum(0.0, -per_spec_worst)))
            corner_viol = viol_sum + 2.0 * max(0.0, -worst_margin)
            n_pass = int(np.sum(np.all(G >= 0.0, axis=1)))
            surv_frac = min(float(n_pass) / 45.0, 1.0)
            fitness = float(10.0 + 16.5 * (1.0 - math.exp(-0.25 * corner_viol)) + 3.0 * (1.0 - surv_frac))
        else:
            nom_viol = float(np.sum(np.maximum(0.0, -nom_row))) + 2.0 * max(0.0, -float(np.min(nom_row)))
            fitness = float(30.0 + nom_viol)
        fom = float(0.85 * math.exp(max(worst_margin, -8.0)))
    return fitness, fom, worst_margin, worst_obj_raw


def compute_anytime_aucs(
    trace: list[dict[str, Any]],
    budget: int,
) -> tuple[float, float]:
    """Integrate running-best ``composite_fom`` and ``closed_45pvt`` over ``[0, budget]``."""
    if not trace or budget <= 0:
        return 0.0, 0.0
    fom_area = 0.0
    feas_area = 0.0
    prev_s = 0
    cur_fom = 0.0
    cur_feas = 0.0
    for pt in trace:
        s = min(int(pt["sims"]), budget)
        if s > prev_s:
            fom_area += (s - prev_s) * cur_fom
            feas_area += (s - prev_s) * cur_feas
            prev_s = s
        cur_fom = max(cur_fom, float(pt["best_fom"]))
        cur_feas = max(cur_feas, 1.0 if pt["closed"] else 0.0)
    if prev_s < budget:
        fom_area += (budget - prev_s) * cur_fom
        feas_area += (budget - prev_s) * cur_feas
    return round(fom_area / budget, 4), round(feas_area / budget, 4)


# ---------------------------------------------------------------------------
# Subspace-Aware Host Proposal Generators (TuRBO-1, CMA-ES, Optuna-TPE)
# ---------------------------------------------------------------------------
class SubspaceHostOptimizer:
    """Proposes candidates inside PRISM's Lie subspace (or full box when subspace disabled)."""

    def __init__(
        self,
        dim: int,
        pi_orbit: np.ndarray,
        host_kind: str = "turbo",
        seed: int = 0,
    ) -> None:
        self.dim = dim
        self.pi_orbit = pi_orbit
        self.host_kind = host_kind
        self.rng = np.random.default_rng(seed + 31337)
        self.X: list[np.ndarray] = []
        self.Y: list[float] = []
        self.tr_length: float = 0.75
        self.tr_min: float = 0.14
        self.tr_max: float = 1.00
        self.n_succ: int = 0
        self.n_fail: int = 0
        self.best_y: float = np.inf
        self._cma_es = None
        self._cma_epoch: int = -1

    def observe(self, x: np.ndarray, y_fitness: float) -> None:
        self.X.append(np.asarray(x, dtype=float).copy())
        self.Y.append(float(y_fitness))
        if y_fitness < self.best_y - 1e-4 * max(1.0, abs(self.best_y)):
            self.best_y = float(y_fitness)
            self.n_succ += 1
            self.n_fail = 0
        else:
            self.n_fail += 1
            self.n_succ = 0
        if self.n_succ >= 3:
            self.tr_length = min(self.tr_max, 1.5 * self.tr_length)
            self.n_succ = 0
        elif self.n_fail >= 14:
            self.tr_length = max(self.tr_min, 0.65 * self.tr_length)
            self.n_fail = 0
            if self.tr_length <= self.tr_min + 1e-9:
                self.tr_length = 0.75  # TuRBO restart

    def best_anchor(self) -> np.ndarray:
        if not self.X:
            return np.clip(self.pi_orbit @ np.full(self.dim, 0.5), 0.0, 1.0)
        idx = int(np.argmin(self.Y))
        return np.clip(self.pi_orbit @ self.X[idx], 0.0, 1.0)

    def suggest(
        self,
        subspace: LieSubspaceState | None = None,
        axis_box: tuple[np.ndarray, np.ndarray] | None = None,
        beta_override: float | None = None,
    ) -> np.ndarray:
        if len(self.X) < 4:
            raw = self.rng.uniform(0.05, 0.95, size=self.dim)
            return np.clip(self.pi_orbit @ raw, 0.0, 1.0)

        if self.host_kind == "cmaes":
            return self._suggest_cmaes(subspace, axis_box)
        if self.host_kind == "tpe":
            return self._suggest_tpe(subspace, axis_box)
        # When operating inside a synthesized Lie subspace, interleave 1/3 density-ratio TPE step for multi-modal elite capture
        if subspace is not None and beta_override is None and (len(self.X) % 3 == 2):
            return self._suggest_tpe(subspace, axis_box)
        return self._suggest_turbo_gp(subspace, axis_box, beta_override=beta_override)

    @staticmethod
    def _matern52(A: np.ndarray, B: np.ndarray, length_scale: float = 0.35) -> np.ndarray:
        r = (math.sqrt(5.0) / max(length_scale, 1e-6)) * cdist(A, B, metric="euclidean")
        return (1.0 + r + (r * r) / 3.0) * np.exp(-r)

    def _elite_and_recent_dataset(self, max_elites: int = 85, max_recent: int = 65) -> tuple[np.ndarray, np.ndarray]:
        all_y = np.asarray(self.Y, dtype=float)
        n = len(all_y)
        if n <= max_elites + max_recent:
            return np.stack(self.X, axis=0), all_y
        elite_idx = np.argsort(all_y)[:max_elites].tolist()
        recent_idx = list(range(max(0, n - max_recent), n))
        keep = sorted(set(elite_idx + recent_idx))
        return np.stack([self.X[i] for i in keep], axis=0), all_y[keep]

    def _empirical_ard_inv_scales(self, X_arr: np.ndarray, y_norm: np.ndarray) -> np.ndarray:
        """Fast O(N d) empirical ARD inverse-lengthscale weights ``w_j`` with ``mean(w_j^2) = 1``."""
        n, d = X_arr.shape
        if n < 10 or float(np.std(y_norm)) < 1e-8:
            return np.ones(d, dtype=float)
        Xc = X_arr - np.mean(X_arr, axis=0, keepdims=True)
        sx = np.std(Xc, axis=0)
        yc = y_norm - float(np.mean(y_norm))
        sy = float(np.std(yc)) + 1e-9
        corr = np.where(sx > 1e-8, np.abs(np.mean(Xc * yc[:, None], axis=0)) / (np.maximum(sx, 1e-8) * sy), 0.0)
        w = 0.35 + np.clip(corr, 0.0, 1.0)
        w = self.pi_orbit @ w
        rms = float(np.sqrt(np.mean(w * w)))
        return (w / rms) if rms > 1e-8 else np.ones(d, dtype=float)

    def _suggest_turbo_gp(
        self,
        subspace: LieSubspaceState | None,
        axis_box: tuple[np.ndarray, np.ndarray] | None,
        beta_override: float | None = None,
    ) -> np.ndarray:
        X_arr, y_arr = self._elite_and_recent_dataset()
        # Smooth log1p magnitude-preserving warping: sharp gradient near feasibility, logarithmic compression of rail outliers
        y_min = float(np.min(y_arr))
        y_warp = np.log1p(np.maximum(0.0, y_arr - y_min))
        y_mean, y_std = float(np.mean(y_warp)), float(np.std(y_warp)) + 1e-6
        y_norm = (y_warp - y_mean) / y_std
        ard_inv = self._empirical_ard_inv_scales(X_arr, y_norm)

        elites_order = np.argsort(y_arr)
        n_el = min(6, max(2, len(elites_order) // 6))
        top_elites = X_arr[elites_order[:n_el]]

        n_cand = 320
        if subspace is not None:
            # Exact Proposition 1(3) additive subspace + ARD-weighted orthogonal kernel:
            # K(x, x') = K_Matern52(U_e^T (x - c_e); ls_sub) + gamma_perp^2 * K_Matern52(w_ard * P_{O cap U_e^perp}(x - c_e); ls_perp)
            ls_sub = 0.65 * math.sqrt(max(subspace.r_eff, 1))
            ls_perp = 0.65 * math.sqrt(max(self.dim - subspace.r_eff, 1))

            def _decomp(M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                dX = (M - subspace.center_x[None, :]) @ self.pi_orbit
                z_sub = dX @ subspace.basis_u
                z_perp = (dX - z_sub @ subspace.basis_u.T) * ard_inv[None, :]
                return z_sub, z_perp

            X_sub, X_perp = _decomp(X_arr)
            n_tr = int(0.42 * n_cand)
            n_wide = int(0.20 * n_cand)
            n_el_c = int(0.23 * n_cand)
            n_esc = n_cand - n_tr - n_wide - n_el_c

            u_tr = self.rng.uniform(-self.tr_length, self.tr_length, size=(n_tr, subspace.r_eff))
            up_tr = self.rng.uniform(-self.tr_length, self.tr_length, size=(n_tr, self.dim))
            cand_tr = np.stack([subspace.map_to_x(u_tr[i], up_tr[i]) for i in range(n_tr)], axis=0)

            u_wide = self.rng.uniform(-1.0, 1.0, size=(n_wide, subspace.r_eff))
            up_wide = self.rng.uniform(-1.0, 1.0, size=(n_wide, self.dim))
            cand_wide = np.stack([subspace.map_to_x(u_wide[i], up_wide[i]) for i in range(n_wide)], axis=0)

            # Subspace perturbations anchored at top historical elites
            cand_el_list = []
            for i in range(n_el_c):
                el_x = np.clip(self.pi_orbit @ top_elites[i % len(top_elites)], 0.0, 1.0)
                st_el = LieSubspaceState(
                    epoch=subspace.epoch,
                    anchor_x=el_x,
                    repair_shift=np.zeros(self.dim),
                    center_x=el_x,
                    basis_u=subspace.basis_u,
                    step_scales=subspace.step_scales,
                    gamma_perp=subspace.gamma_perp,
                    pi_orbit=self.pi_orbit,
                )
                u_e = self.rng.normal(0.0, 0.45 * self.tr_length, size=subspace.r_eff)
                up_e = self.rng.normal(0.0, 0.45 * self.tr_length, size=self.dim)
                cand_el_list.append(st_el.map_to_x(u_e, up_e))
            cand_el = np.stack(cand_el_list, axis=0)

            if self.best_y >= 10.0 and subspace.gamma_perp > 0.0:
                # While still infeasible and orthogonal escape enabled, include broad multi-elite + global escape
                el_pick = top_elites[self.rng.integers(0, len(top_elites), size=n_esc)]
                kde_pert = el_pick + self.rng.normal(0.0, 0.22, size=(n_esc, self.dim))
                glob_u = self.rng.uniform(0.0, 1.0, size=(n_esc, self.dim))
                mix_esc = np.where(self.rng.random((n_esc, 1)) < 0.65, kde_pert, glob_u)
                cand_esc = np.clip(mix_esc @ self.pi_orbit, 0.0, 1.0)
            else:
                best_x = self.best_anchor()
                st_loc = LieSubspaceState(
                    epoch=subspace.epoch,
                    anchor_x=best_x,
                    repair_shift=np.zeros(self.dim),
                    center_x=best_x,
                    basis_u=subspace.basis_u,
                    step_scales=subspace.step_scales,
                    gamma_perp=subspace.gamma_perp,
                    pi_orbit=self.pi_orbit,
                )
                u_l = self.rng.normal(0.0, 0.22 * self.tr_length, size=(n_esc, subspace.r_eff))
                up_l = self.rng.normal(0.0, 0.22 * self.tr_length, size=(n_esc, self.dim))
                cand_esc = np.stack([st_loc.map_to_x(u_l[i], up_l[i]) for i in range(n_esc)], axis=0)

            cand_x = np.vstack([cand_tr, cand_wide, cand_el, cand_esc])
            C_sub, C_perp = _decomp(cand_x)
            gp2 = float(subspace.gamma_perp) ** 2
            K_XX = self._matern52(X_sub, X_sub, ls_sub) + gp2 * self._matern52(X_perp, X_perp, ls_perp)
            K_CX = self._matern52(C_sub, X_sub, ls_sub) + gp2 * self._matern52(C_perp, X_perp, ls_perp)
            k_diag = 1.0 + gp2
        else:
            ls_full = 0.65 * math.sqrt(max(self.dim, 1))
            lo, hi = axis_box if axis_box is not None else (np.zeros(self.dim), np.ones(self.dim))
            center = np.clip(self.best_anchor(), lo, hi)
            # Eriksson et al. (2019) ARD-shaped trust-region box: narrower along steeper (high ard_inv) axes
            ard_box_w = np.clip(1.0 / np.maximum(ard_inv, 0.35), 0.55, 1.65)
            ard_box_w = ard_box_w / max(float(np.mean(ard_box_w)), 1e-8)
            span = np.maximum(hi - lo, 0.04) * ard_box_w
            box_lo = np.maximum(lo, center - 0.5 * self.tr_length * span)
            box_hi = np.minimum(hi, center + 0.5 * self.tr_length * span)
            n_tr = int(0.65 * n_cand)
            n_el_c = int(0.20 * n_cand)
            n_gl = n_cand - n_tr - n_el_c
            raw_pool = self.rng.uniform(box_lo, box_hi, size=(n_tr, self.dim))
            prob_pert = min(1.0, 12.0 / self.dim)
            mask = self.rng.random((n_tr, self.dim)) < prob_pert
            mask[np.arange(n_tr), self.rng.integers(0, self.dim, size=n_tr)] = True
            cand_tr = np.clip(np.where(mask, raw_pool, center[None, :]) @ self.pi_orbit, lo, hi)
            el_pick = top_elites[self.rng.integers(0, len(top_elites), size=n_el_c)]
            cand_el = np.clip((el_pick + self.rng.normal(0.0, 0.18 * self.tr_length, size=(n_el_c, self.dim))) @ self.pi_orbit, lo, hi)
            cand_gl = np.clip(self.rng.uniform(lo, hi, size=(n_gl, self.dim)) @ self.pi_orbit, lo, hi)
            cand_x = np.vstack([cand_tr, cand_el, cand_gl])
            X_w = X_arr * ard_inv[None, :]
            C_w = cand_x * ard_inv[None, :]
            K_XX = self._matern52(X_w, X_w, ls_full)
            K_CX = self._matern52(C_w, X_w, ls_full)
            k_diag = 1.0

        try:
            K_reg = K_XX + 0.02 * np.eye(len(X_arr), dtype=float)
            L_cho = cho_factor(K_reg, lower=True)
            alpha = cho_solve(L_cho, y_norm)
            mu = K_CX @ alpha
            v_mat = cho_solve(L_cho, K_CX.T)
            var = np.maximum(1e-9, k_diag - np.sum(K_CX * v_mat.T, axis=1))
            std = np.sqrt(var)
            beta = float(beta_override) if beta_override is not None else float(self.rng.uniform(0.7, 2.1))
            acq = mu - beta * std
            dists = np.min(cdist(cand_x, X_arr, metric="euclidean"), axis=1)
            acq = np.where(dists < 1e-3, acq + 10.0, acq)
            best_i = int(np.argmin(acq))
            return cand_x[best_i]
        except Exception:
            return cand_x[0]

    def _suggest_cmaes(
        self,
        subspace: LieSubspaceState | None,
        axis_box: tuple[np.ndarray, np.ndarray] | None,
    ) -> np.ndarray:
        import cma

        if subspace is not None:
            if self._cma_es is None or self._cma_epoch != subspace.epoch:
                r = subspace.r_eff
                self._cma_es = cma.CMAEvolutionStrategy(
                    np.zeros(r).tolist(),
                    0.45,
                    {"bounds": [-1.0, 1.0], "seed": int(self.rng.integers(1, 100000)), "verbose": -9, "popsize": max(6, 4 + int(3 * math.log(r + 1)))},
                )
                self._cma_epoch = subspace.epoch
                self._cma_pending: list[tuple[list[float], np.ndarray]] = []
                self._cma_told_u: list[list[float]] = []
                self._cma_told_y: list[float] = []
                self._last_cma_u = None
            if getattr(self, "_last_cma_u", None) is not None and len(self.Y) > 0 and len(self._cma_told_u) < self._cma_es.popsize:
                self._cma_told_u.append(self._last_cma_u)
                self._cma_told_y.append(self.Y[-1])
            if not self._cma_pending:
                if len(self._cma_told_u) == self._cma_es.popsize:
                    self._cma_es.tell(self._cma_told_u, self._cma_told_y)
                    self._cma_told_u, self._cma_told_y = [], []
                for u_vec in self._cma_es.ask():
                    up = self.rng.uniform(-0.5, 0.5, size=self.dim)
                    self._cma_pending.append((u_vec, subspace.map_to_x(np.asarray(u_vec), up)))
            u_vec, x_cand = self._cma_pending.pop(0)
            self._last_cma_u = u_vec
            return x_cand

        lo, hi = axis_box if axis_box is not None else (np.zeros(self.dim), np.ones(self.dim))
        if self._cma_es is None or self._cma_epoch != -1:
            x0 = np.clip(self.best_anchor(), lo + 0.05, hi - 0.05)
            self._cma_es = cma.CMAEvolutionStrategy(
                x0.tolist(),
                0.22,
                {"bounds": [lo.tolist(), hi.tolist()], "seed": int(self.rng.integers(1, 100000)), "verbose": -9},
            )
            self._cma_epoch = -1
            self._cma_pending = []
            self._cma_told_u = []
            self._cma_told_y = []
            self._last_cma_u = None
        if getattr(self, "_last_cma_u", None) is not None and len(self.Y) > 0 and len(self._cma_told_u) < self._cma_es.popsize:
            self._cma_told_u.append(self._last_cma_u)
            self._cma_told_y.append(self.Y[-1])
        if not self._cma_pending:
            if len(self._cma_told_u) == self._cma_es.popsize:
                self._cma_es.tell(self._cma_told_u, self._cma_told_y)
                self._cma_told_u, self._cma_told_y = [], []
            for v in self._cma_es.ask():
                self._cma_pending.append((v, np.clip(self.pi_orbit @ np.asarray(v, dtype=float), lo, hi)))
        v, x_cand = self._cma_pending.pop(0)
        self._last_cma_u = v
        return x_cand

    def _suggest_tpe(
        self,
        subspace: LieSubspaceState | None,
        axis_box: tuple[np.ndarray, np.ndarray] | None,
    ) -> np.ndarray:
        """Tree-structured Parzen Estimator (KDE ratio l(x)/g(x)) over subspace or box."""
        X_arr = np.stack(self.X, axis=0)
        y_arr = np.asarray(self.Y, dtype=float)
        n = len(y_arr)
        n_good = max(2, int(math.ceil(0.25 * n)))
        order = np.argsort(y_arr)
        good_X = X_arr[order[:n_good]]
        bad_X = X_arr[order[n_good:]] if n > n_good else X_arr

        n_cand = 240
        if subspace is not None:
            n_sub = n_cand // 2
            u_pool = self.rng.uniform(-1.0, 1.0, size=(n_sub, subspace.r_eff))
            up_pool = self.rng.uniform(-1.0, 1.0, size=(n_sub, self.dim))
            cand_sub = np.stack([subspace.map_to_x(u_pool[i], up_pool[i]) for i in range(n_sub)], axis=0)
            idx_g = self.rng.integers(0, len(good_X), size=n_cand - n_sub)
            cand_el = []
            for j in idx_g:
                el_x = np.clip(self.pi_orbit @ good_X[j], 0.0, 1.0)
                st_el = LieSubspaceState(
                    epoch=subspace.epoch,
                    anchor_x=el_x,
                    repair_shift=np.zeros(self.dim),
                    center_x=el_x,
                    basis_u=subspace.basis_u,
                    step_scales=subspace.step_scales,
                    gamma_perp=subspace.gamma_perp,
                    pi_orbit=self.pi_orbit,
                )
                cand_el.append(st_el.map_to_x(self.rng.normal(0.0, 0.45, size=subspace.r_eff), self.rng.normal(0.0, 0.45, size=self.dim)))
            cand_x = np.vstack([cand_sub, np.stack(cand_el, axis=0)])
        else:
            lo, hi = axis_box if axis_box is not None else (np.zeros(self.dim), np.ones(self.dim))
            idx_g = self.rng.integers(0, len(good_X), size=n_cand)
            bw = max(0.05, 0.35 * (n ** (-1.0 / (self.dim + 4))))
            raw = good_X[idx_g] + self.rng.normal(0.0, bw, size=(n_cand, self.dim))
            unif = self.rng.uniform(lo, hi, size=(n_cand, self.dim))
            mix = np.where(self.rng.random((n_cand, 1)) < 0.75, raw, unif)
            cand_x = np.clip(mix @ self.pi_orbit, lo, hi)

        # Evaluate log l(x) - log g(x) with dimension-scaled Gaussian KDE bandwidth
        bw2 = 2.0 * (0.20 ** 2) * max(1, self.dim)
        d_good = np.sum((cand_x[:, None, :] - good_X[None, :, :]) ** 2, axis=2)
        d_bad = np.sum((cand_x[:, None, :] - bad_X[None, :, :]) ** 2, axis=2)
        l_score = np.mean(np.exp(-d_good / bw2), axis=1) + 1e-12
        g_score = np.mean(np.exp(-d_bad / bw2), axis=1) + 1e-12
        best_i = int(np.argmax(l_score / g_score))
        return cand_x[best_i]


# ---------------------------------------------------------------------------
# LLM Axis-Aligned Box Helper (for LOO w/o Lie-Subspace & LEDRO/AutoSizer)
# ---------------------------------------------------------------------------
AXIS_BOX_SYSTEM_PROMPT = """You are an analog IC sizing agent refining axis-aligned search bounds [lo_i, hi_i] subset of [0, 1]^d.
Given the circuit parameters, current best point x_best, and PVT specification margins, output ONLY valid JSON:
{
  "diagnosis": "1 sentence summary",
  "bounds": {"<var_name>": [lo_float, hi_float], ...}
}
Keep 0.0 <= lo_float < hi_float <= 1.0 with width >= 0.12."""


def query_llm_axis_box(
    task: PrismTask,
    epoch: int,
    anchor_x: np.ndarray,
    corner_margins: dict[str, dict[str, float]],
    llm_client: FrontierLLMClient,
    ledger: ConditionLedger,
    seed_tag: str = "",
) -> tuple[np.ndarray, np.ndarray]:
    d = task.dim
    lo = np.zeros(d, dtype=float)
    hi = np.ones(d, dtype=float)
    decoded = task.decode(anchor_x)
    payload = {
        "task": task.name,
        "family": task.family,
        "epoch": epoch,
        "best_x": {v.name: round(float(anchor_x[i]), 3) for i, v in enumerate(task.variables)},
        "best_phys": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in decoded.items()},
        "pvt_corner_margins": corner_margins,
    }
    res = llm_client.chat_json(
        AXIS_BOX_SYSTEM_PROMPT,
        json.dumps(payload, indent=1),
        ledger=ledger,
        cache_salt=f"axisbox_{task.name}_ep{epoch}_{seed_tag}",
    )
    if res.ok and isinstance(res.parsed.get("bounds"), dict):
        bmap = res.parsed["bounds"]
        name_to_idx = {v.name.lower(): i for i, v in enumerate(task.variables)}
        for k, pair in bmap.items():
            idx = name_to_idx.get(str(k).lower())
            if idx is not None and isinstance(pair, (list, tuple)) and len(pair) == 2:
                try:
                    a, b = float(pair[0]), float(pair[1])
                    a = float(np.clip(a, 0.0, 0.92))
                    b = float(np.clip(max(b, a + 0.10), 0.08, 1.0))
                    # Ensure current anchor stays inside or near box
                    lo[idx] = min(a, max(0.0, float(anchor_x[idx]) - 0.08))
                    hi[idx] = max(b, min(1.0, float(anchor_x[idx]) + 0.08))
                except (TypeError, ValueError):
                    pass
    return lo, hi


# ---------------------------------------------------------------------------
# Main PRISM Execution Loop
# ---------------------------------------------------------------------------
def run_prism_optimization(
    task: PrismTask,
    cfg: PrismConfig,
    seed: int = 0,
    method_label: str = "PRISM",
    run_pelgrom_mc_trials: int = 0,
) -> OptimizationRunResult:
    """Execute closed-loop PRISM sizing on ``task`` with seed ``seed``."""
    t_wall0 = time.perf_counter()
    conds = task.grid(k_sub=cfg.k_subgrid)
    K = len(conds)
    cond_feats = np.stack([c.features() for c in conds], axis=0)
    pi_orbit = task.symmetry_projector() if cfg.use_symmetry else np.eye(task.dim, dtype=float)

    ledger = ConditionLedger(budget=cfg.budget_sims)
    rng = np.random.default_rng(seed + 9001)
    llm_client = (
        FrontierLLMClient(model=cfg.llm_model)
        if (cfg.use_llm_subspace or cfg.axis_box_instead) and cfg.budget_llm > 0
        else None
    )

    surrogate = PrismCoKrigingSurrogate(
        n_specs=len(task.specs),
        n_conditions=K,
        seed=seed,
        use_op_features=cfg.use_op_telemetry,
        use_cokriging=cfg.use_residual_cond,
    )
    gate_cfg = MartingaleGateConfig(
        alpha=0.05,
        delta=0.05,
        pi_min=0.08,
        pi_max=0.35,
        boundary_importance=cfg.boundary_importance,
        uniform_pi=0.12,
        static_q=cfg.static_q,
        batch_size=cfg.batch_size,
        kappa_inc=cfg.kappa_inc,
        shadow_oracle=cfg.shadow_oracle,
    )
    controller = PrismMartingaleController(gate_cfg, seed=seed)
    host = SubspaceHostOptimizer(dim=task.dim, pi_orbit=pi_orbit, host_kind=cfg.host, seed=seed)

    # Corner failure history for model-free SoF-Order fallback before surrogate ready
    fail_counts = np.zeros(K, dtype=float)
    test_counts = np.zeros(K, dtype=float)
    margin_sums = np.zeros(K, dtype=float)

    def _record_hist(k_idx: int, g_vec: np.ndarray) -> None:
        test_counts[k_idx] += 1.0
        if np.any(g_vec < 0.0):
            fail_counts[k_idx] += 1.0
        margin_sums[k_idx] += float(np.min(np.clip(g_vec, -50.0, 50.0)))

    def _sof_history_order(rem: list[int]) -> list[int]:
        rate = (fail_counts + 1.0) / (test_counts + 2.0)
        mm = margin_sums / np.maximum(test_counts, 1.0)
        return sorted(rem, key=lambda k: (-rate[k], mm[k], k))

    shift_rows: list[ShiftRow] = []
    nom_pass_since_refit = 0
    any_nom_pass = False

    # Verified K-corner incumbent state (ONLY updated when all K corners are SPICE-verified!)
    inc_closed = False
    inc_x = np.clip(pi_orbit @ np.full(task.dim, 0.5), 0.0, 1.0)
    inc_obj_norm = np.inf
    inc_obj_raw = np.inf
    inc_worst_margin = -50.0
    inc_fom = 0.0
    best_any_x = inc_x.copy()
    best_any_fitness = np.inf
    best_any_op: dict[str, Any] | None = None
    best_any_corner_margins: dict[str, dict[str, float]] = {}
    sims_at_first_close: int | None = None

    trace: list[dict[str, Any]] = []
    subspace_state: LieSubspaceState | None = None
    axis_box_state: tuple[np.ndarray, np.ndarray] | None = None
    prior_epoch_notes: list[str] = []

    # Generate paired Sobol warm-start queue
    sobol = qmc.Sobol(d=task.dim, scramble=True, seed=seed + 101)
    init_pts = [np.clip(pi_orbit @ pt, 0.0, 1.0) for pt in sobol.random(cfg.n_init_sobol)]

    # Schedule LLM reflection epochs across budget after warm-start
    llm_epochs_done = 0
    if cfg.budget_llm > 0 and (cfg.use_llm_subspace or cfg.axis_box_instead):
        llm_trigger_sims = [
            int(round(cfg.budget_sims * frac))
            for frac in np.linspace(0.06, 0.84, cfg.budget_llm)
        ]
    else:
        llm_trigger_sims = []

    design_id = 0
    full_anchors_done = 0
    epoch_repair_queue: list[np.ndarray] = []

    while not ledger.exhausted:
        # Check if we should trigger an outer LLM reflection epoch
        if (
            design_id >= cfg.n_init_sobol
            and llm_epochs_done < len(llm_trigger_sims)
            and ledger.charged_sims >= llm_trigger_sims[llm_epochs_done]
        ):
            frac_ep = llm_epochs_done / max(1, cfg.budget_llm - 1)
            if cfg.gamma_perp_init <= 0.0:
                gp_cur = 0.0
            elif not inc_closed:
                gp_cur = max(cfg.gamma_perp_init, 0.35)
            else:
                gp_cur = cfg.gamma_perp_init + frac_ep * (cfg.gamma_perp_final - cfg.gamma_perp_init)
            anchor = inc_x.copy() if inc_closed else best_any_x.copy()
            if cfg.axis_box_instead and llm_client is not None:
                axis_box_state = query_llm_axis_box(
                    task=task,
                    epoch=llm_epochs_done,
                    anchor_x=anchor,
                    corner_margins=best_any_corner_margins,
                    llm_client=llm_client,
                    ledger=ledger,
                    seed_tag=f"s{seed}",
                )
            elif cfg.use_llm_subspace:
                subspace_state = synthesize_prism_subspace(
                    task=task,
                    epoch=llm_epochs_done,
                    anchor_x=anchor,
                    anchor_op_telemetry=best_any_op,
                    corner_margins=best_any_corner_margins,
                    history_x=host.X,
                    history_fitness=host.Y,
                    prior_summaries=prior_epoch_notes,
                    llm_client=llm_client,
                    ledger=ledger,
                    rng=rng,
                    r_target=cfg.r_subspace,
                    gamma_perp=gp_cur,
                    use_symmetry=cfg.use_symmetry,
                    use_op_telemetry=cfg.use_op_telemetry,
                    seed_tag=f"s{seed}",
                )
                proposed_c = subspace_state.center_x.copy()
                # Pin active subspace origin to SPICE-verified best point until proposed_c proves superior in SPICE!
                subspace_state.center_x = anchor.copy()
                if np.linalg.norm(proposed_c - anchor) > 1e-4:
                    epoch_repair_queue.append(proposed_c)
                    epoch_repair_queue.append(np.clip(pi_orbit @ (0.5 * (anchor + proposed_c)), 0.0, 1.0))
                if subspace_state.alt_center_x is not None and np.linalg.norm(subspace_state.alt_center_x - anchor) > 1e-4:
                    epoch_repair_queue.append(subspace_state.alt_center_x.copy())
                prior_epoch_notes.append(
                    f"ep{llm_epochs_done}: closed={inc_closed}, best_fit={best_any_fitness:.3f}, diag={subspace_state.diagnosis[:80]}"
                )
            llm_epochs_done += 1

        if subspace_state is not None:
            subspace_state.center_x = inc_x.copy() if inc_closed else best_any_x.copy()

        if design_id < len(init_pts):
            x_cand = init_pts[design_id]
        elif epoch_repair_queue:
            x_cand = epoch_repair_queue.pop(0)
        else:
            x_cand = host.suggest(subspace=subspace_state, axis_box=axis_box_state)

        sims_before = ledger.charged_sims
        # 1. Always evaluate nominal condition c_0 first (1 condition-unit)
        nom_map = simulate_conditions(
            task=task,
            x=x_cand,
            conditions=[conds[0]],
            ledger=ledger,
            charge_kind="main",
            deck_kind=cfg.deck_kind,
            single_deck=cfg.single_deck,
            extract_op_nominal=True,
            c_par_ff=cfg.c_par_ff,
        )
        nom_out = nom_map[conds[0].key]
        g0 = task.margins(nom_out.metrics) if nom_out.ok else np.full(len(task.specs), -50.0)
        if bool(np.all(g0 >= 0.0)):
            any_nom_pass = True
        f0_raw = task.objective_value(nom_out.metrics) if nom_out.ok else np.inf
        f0_norm = f0_raw / task.objective_scale if np.isfinite(f0_raw) else 20.0
        op_vec = nom_out.op_features if nom_out.op_features is not None else np.zeros(12, dtype=float)
        _record_hist(0, g0)

        sim_results: dict[int, SimOutcome] = {0: nom_out}
        obs_g: dict[int, np.ndarray] = {0: g0}
        obs_f_norm: dict[int, float] = {0: f0_norm}

        # Only seed a full-corner shift anchor after warm-start if natural nominal-passing walks haven't yet gathered 20 shift rows
        force_full_anchor = (
            cfg.use_cokriging_gate
            and design_id >= cfg.n_init_sobol
            and len(shift_rows) < 20
            and full_anchors_done < cfg.n_full_anchors
            and nom_out.ok
            and float(np.min(g0)) >= -0.15
            and ledger.remaining >= (K - 1)
        )

        decision = "fail_nominal"
        exact_all_k = False
        believed_feas = False
        audited_flag = False
        pi_used: float | None = None

        if force_full_anchor:
            # Evaluate remaining K-1 corners to seed multi-corner shift surrogate even if nominal had partial violations
            rem_take = conds[1 : 1 + min(K - 1, ledger.remaining)]
            rem_map = simulate_conditions(
                task=task,
                x=x_cand,
                conditions=rem_take,
                ledger=ledger,
                charge_kind="main",
                deck_kind=cfg.deck_kind,
                single_deck=cfg.single_deck,
                c_par_ff=cfg.c_par_ff,
            )
            for k_i in range(1, 1 + len(rem_take)):
                ro = rem_map[conds[k_i].key]
                sim_results[k_i] = ro
                gk = task.margins(ro.metrics) if ro.ok else np.full(len(task.specs), -50.0)
                obs_g[k_i] = gk
                fk_raw = task.objective_value(ro.metrics) if ro.ok else np.inf
                obs_f_norm[k_i] = fk_raw / task.objective_scale if np.isfinite(fk_raw) else 20.0
                _record_hist(k_i, gk)
            full_anchors_done += 1
            exact_all_k = len(obs_g) == K
            believed_feas = exact_all_k and all(bool(np.all(gv >= 0.0)) for gv in obs_g.values())
            decision = "exact_pass" if believed_feas else "exact_fail"
            if bool(np.all(g0 >= 0.0)) and exact_all_k:
                controller.record_exact(believed_feas)

        elif not bool(np.all(g0 >= 0.0)) or ledger.exhausted:
            # Nominal failed -> Skip-on-Fail stops at 1 simulation!
            decision = "fail_nominal"
            exact_all_k = False
            believed_feas = False

        elif not cfg.use_cokriging_gate or not surrogate.ready:
            # Exact SoF-Order walk: probe top-3 hardest corners one-by-one first; batch remaining by process corner
            order = _sof_history_order(list(range(1, K)))
            if cfg.single_deck:
                n_probe = min(3, len(order))
                chunks: list[list[int]] = [[k] for k in order[:n_probe]]
                rem_set = list(order[n_probe:])
                while rem_set:
                    k_lead = rem_set[0]
                    p_lead = conds[k_lead].proc
                    same_p = [k for k in rem_set if conds[k].proc == p_lead][: cfg.batch_size]
                    chunks.append(same_p)
                    rem_set = [k for k in rem_set if k not in set(same_p)]
            else:
                chunks = [[k] for k in order]
            spec_failed = False
            for raw_chunk in chunks:
                if ledger.exhausted:
                    break
                chunk_k = raw_chunk[: ledger.remaining]
                rmap = simulate_conditions(
                    task=task,
                    x=x_cand,
                    conditions=[conds[k] for k in chunk_k],
                    ledger=ledger,
                    charge_kind="main",
                    deck_kind=cfg.deck_kind,
                    single_deck=(cfg.single_deck and len(chunk_k) > 1),
                    c_par_ff=cfg.c_par_ff,
                )
                for k_i in chunk_k:
                    ro = rmap[conds[k_i].key]
                    sim_results[k_i] = ro
                    gk = task.margins(ro.metrics) if ro.ok else np.full(len(task.specs), -50.0)
                    obs_g[k_i] = gk
                    fk_raw = task.objective_value(ro.metrics) if ro.ok else np.inf
                    obs_f_norm[k_i] = fk_raw / task.objective_scale if np.isfinite(fk_raw) else 20.0
                    _record_hist(k_i, gk)
                    if np.any(gk < 0.0):
                        spec_failed = True
                if spec_failed:
                    break
            exact_all_k = (not spec_failed) and (len(obs_g) == K)
            believed_feas = exact_all_k
            if exact_all_k:
                decision = "exact_pass"
                controller.record_exact(True)
            elif spec_failed:
                decision = "exact_fail"
                controller.record_exact(False)
            else:
                decision = "incomplete_budget"

        else:
            # Surrogate-guided sequential co-kriging walk + Pre-Coin Optimistic LCB + Martingale Gate
            t_s0 = time.perf_counter()
            ghat, gsig, fhat, fsig = surrogate.predict_all(x_cand, g0, f0_norm, op_vec, cond_feats)
            ledger.surrogate_seconds += time.perf_counter() - t_s0

            remaining = list(range(1, K))
            walk_failed = False
            trusted_now = False
            s_stop = 0.0
            g_rem_final = None
            f_rem_final = None
            fs_rem_final = None

            while remaining and not ledger.exhausted:
                t_c0 = time.perf_counter()
                g_r, gs_r, f_r, fs_r = surrogate.condition(
                    ghat, gsig, fhat, fsig, obs_g, obs_f_norm, remaining
                )
                ledger.surrogate_seconds += time.perf_counter() - t_c0
                z_r = np.min(g_r / gs_r, axis=1)
                s_min = float(np.min(z_r))

                if cfg.use_martingale_gate and s_min >= controller.q_t:
                    j_lcb_probe = compute_optimistic_lcb_objective(
                        obs_f_norm, f_r, fs_r, kappa_inc=cfg.kappa_inc
                    )
                    # Only issue an unescalated Trust-Pass if budget can cover a full K-corner audit if coin lands heads
                    if j_lcb_probe < inc_obj_norm or ledger.remaining >= len(remaining):
                        trusted_now = True
                        s_stop = s_min
                        g_rem_final, f_rem_final, fs_rem_final = g_r, f_r, fs_r
                        break

                # Probe single worst corner first when risky (s_min < 0.60) or <3 non-nominal corners verified
                high_conf_batch = cfg.single_deck and len(obs_g) >= 4 and s_min >= 0.60
                b_take = min(cfg.batch_size if high_conf_batch else 1, len(remaining), ledger.remaining)
                ranked_local = np.argsort(z_r, kind="stable").tolist()
                lead_local = ranked_local[0]
                if high_conf_batch and b_take > 1:
                    lead_proc = conds[remaining[lead_local]].proc
                    same_proc_local = [i for i in ranked_local if conds[remaining[i]].proc == lead_proc]
                    other_local = [i for i in ranked_local if conds[remaining[i]].proc != lead_proc]
                    pick_local = sorted((same_proc_local + other_local)[:b_take])
                else:
                    pick_local = [lead_local]
                ks_batch = [remaining[i] for i in pick_local]
                remaining = [k for idx_r, k in enumerate(remaining) if idx_r not in set(pick_local)]

                rmap = simulate_conditions(
                    task=task,
                    x=x_cand,
                    conditions=[conds[k] for k in ks_batch],
                    ledger=ledger,
                    charge_kind="main",
                    deck_kind=cfg.deck_kind,
                    single_deck=(cfg.single_deck and len(ks_batch) > 1),
                    c_par_ff=cfg.c_par_ff,
                )
                for k_i in ks_batch:
                    ro = rmap[conds[k_i].key]
                    sim_results[k_i] = ro
                    gk = task.margins(ro.metrics) if ro.ok else np.full(len(task.specs), -50.0)
                    obs_g[k_i] = gk
                    fk_raw = task.objective_value(ro.metrics) if ro.ok else np.inf
                    obs_f_norm[k_i] = fk_raw / task.objective_scale if np.isfinite(fk_raw) else 20.0
                    _record_hist(k_i, gk)
                    if np.any(gk < 0.0):
                        walk_failed = True
                if walk_failed:
                    break

            def _proc_ordered_groups(rem_ks: list[int], g_pred: np.ndarray) -> list[list[int]]:
                s_order = [rem_ks[i] for i in np.argsort(np.min(g_pred, axis=1))]
                if not cfg.single_deck:
                    return [[k] for k in s_order]
                n_peel = min(max(0, 3 - (len(obs_g) - 1)), len(s_order))
                out_grps: list[list[int]] = [[k] for k in s_order[:n_peel]]
                seen_p: list[str] = []
                by_p: dict[str, list[int]] = {}
                for k in s_order[n_peel:]:
                    pr = conds[k].proc
                    if pr not in by_p:
                        seen_p.append(pr)
                        by_p[pr] = []
                    by_p[pr].append(k)
                out_grps.extend(by_p[pr] for pr in seen_p)
                return out_grps

            if walk_failed or not remaining:
                exact_all_k = (not walk_failed) and (len(obs_g) == K)
                believed_feas = exact_all_k
                if exact_all_k:
                    decision = "exact_pass"
                    controller.record_exact(True)
                elif walk_failed:
                    decision = "exact_fail"
                    controller.record_exact(False)
                else:
                    decision = "incomplete_budget"
            elif trusted_now and g_rem_final is not None:
                # Module 2.3: Pre-Coin Optimistic LCB Incumbent Check!
                j_lcb = compute_optimistic_lcb_objective(
                    obs_f_norm, f_rem_final, fs_rem_final, kappa_inc=cfg.kappa_inc
                )
                if j_lcb < inc_obj_norm:
                    # Deterministically escalate BEFORE flipping any audit coin (H_t = Exact)!
                    esc_spec_fail = False
                    for grp in _proc_ordered_groups(remaining, g_rem_final):
                        if ledger.exhausted:
                            break
                        ck = grp[: ledger.remaining]
                        rmap = simulate_conditions(
                            task=task,
                            x=x_cand,
                            conditions=[conds[k] for k in ck],
                            ledger=ledger,
                            charge_kind="incumbent",
                            deck_kind=cfg.deck_kind,
                            single_deck=(cfg.single_deck and len(ck) > 1),
                            c_par_ff=cfg.c_par_ff,
                        )
                        for k_i in ck:
                            ro = rmap[conds[k_i].key]
                            sim_results[k_i] = ro
                            gk = task.margins(ro.metrics) if ro.ok else np.full(len(task.specs), -50.0)
                            obs_g[k_i] = gk
                            fk_raw = task.objective_value(ro.metrics) if ro.ok else np.inf
                            obs_f_norm[k_i] = fk_raw / task.objective_scale if np.isfinite(fk_raw) else 20.0
                            _record_hist(k_i, gk)
                            if np.any(gk < 0.0):
                                esc_spec_fail = True
                        if esc_spec_fail:
                            break
                    exact_all_k = (not esc_spec_fail) and (len(obs_g) == K)
                    believed_feas = exact_all_k
                    if exact_all_k:
                        decision = "escalated_pass"
                        controller.record_exact(True)
                    elif esc_spec_fail:
                        decision = "escalated_fail"
                        controller.record_exact(False)
                    else:
                        decision = "incomplete_budget"
                else:
                    # Unescalated Trust-Pass (t in U_T) -> Boundary-Importance Audit Coin!
                    # Guaranteed ledger.remaining >= len(remaining) from gate check above.
                    pi_used = controller.predictable_propensity(s_stop)
                    audited_flag = controller.draw_audit_coin(pi_used)
                    if audited_flag:
                        aud_spec_fail = False
                        for grp in _proc_ordered_groups(remaining, g_rem_final):
                            if ledger.exhausted:
                                break
                            ck = grp[: ledger.remaining]
                            rmap = simulate_conditions(
                                task=task,
                                x=x_cand,
                                conditions=[conds[k] for k in ck],
                                ledger=ledger,
                                charge_kind="audit",
                                deck_kind=cfg.deck_kind,
                                single_deck=(cfg.single_deck and len(ck) > 1),
                                c_par_ff=cfg.c_par_ff,
                            )
                            for k_i in ck:
                                ro = rmap[conds[k_i].key]
                                sim_results[k_i] = ro
                                gk = task.margins(ro.metrics) if ro.ok else np.full(len(task.specs), -50.0)
                                obs_g[k_i] = gk
                                fk_raw = task.objective_value(ro.metrics) if ro.ok else np.inf
                                obs_f_norm[k_i] = fk_raw / task.objective_scale if np.isfinite(fk_raw) else 20.0
                                _record_hist(k_i, gk)
                                if np.any(gk < 0.0):
                                    aud_spec_fail = True
                            if aud_spec_fail:
                                break
                        exact_all_k = (not aud_spec_fail) and (len(obs_g) == K)
                        believed_feas = exact_all_k
                        if exact_all_k or aud_spec_fail:
                            decision = "audited_pass" if believed_feas else "audited_fail"
                            controller.record_trust_pass(
                                pi_t=pi_used, audited=True, audit_true_feasible=believed_feas
                            )
                        else:
                            decision = "incomplete_budget"
                    else:
                        shadow_feas = None
                        if cfg.shadow_oracle:
                            sh_map = simulate_conditions(
                                task=task,
                                x=x_cand,
                                conditions=[conds[k] for k in remaining],
                                ledger=ledger,
                                charge_kind="shadow",
                                deck_kind=cfg.deck_kind,
                                single_deck=True,
                                c_par_ff=cfg.c_par_ff,
                            )
                            shadow_feas = all(
                                sh_map[conds[k].key].ok and bool(np.all(task.margins(sh_map[conds[k].key].metrics) >= 0.0))
                                for k in remaining
                            )
                        believed_feas = True
                        exact_all_k = False
                        decision = "trust_pass"
                        controller.record_trust_pass(
                            pi_t=pi_used,
                            audited=False,
                            shadow_true_feasible=shadow_feas,
                        )
            else:
                # Budget exhausted mid-walk without failure
                exact_all_k = False
                believed_feas = False
                decision = "incomplete_budget"

        # Assemble margin matrix & objective values for optimizer feedback
        if decision == "trust_pass" and g_rem_final is not None and f_rem_final is not None:
            G_mat = np.vstack([obs_g[k] for k in sorted(obs_g)] + [g_rem_final])
            f_list = [obs_f_norm[k] * task.objective_scale for k in obs_f_norm] + (
                f_rem_final * task.objective_scale
            ).tolist()
        else:
            G_mat = np.vstack([obs_g[k] for k in sorted(obs_g)])
            f_list = [obs_f_norm[k] * task.objective_scale for k in obs_f_norm]

        fitness, fom, worst_m, worst_obj_raw = compute_candidate_fitness_and_fom(
            task, G_mat, f_list, believed_feas
        )
        if decision != "incomplete_budget" or len(obs_g) >= max(2, K // 3):
            host.observe(x_cand, fitness)

        # Store surrogate training rows from all observed non-nominal conditions
        if nom_out.ok and len(obs_g) > 1:
            for k_i, gk in obs_g.items():
                if k_i == 0 or not sim_results[k_i].ok:
                    continue
                shift_rows.append(
                    ShiftRow(
                        design_id=design_id,
                        x=x_cand.copy(),
                        g0=g0.copy(),
                        op_vec=op_vec.copy(),
                        cond_feat=cond_feats[k_i],
                        target_g=gk.copy(),
                        f0_norm=f0_norm,
                        target_f_norm=obs_f_norm[k_i],
                        k=k_i,
                    )
                )
            nom_pass_since_refit += 1
            n_shift_designs = len({r.design_id for r in shift_rows})
            if cfg.use_cokriging_gate and (
                (not surrogate.ready and len(shift_rows) >= 20 and n_shift_designs >= 6)
                or (surrogate.ready and nom_pass_since_refit >= cfg.refit_every)
            ):
                surrogate.fit_and_oof(shift_rows)
                ledger.surrogate_seconds += surrogate.fit_seconds
                nom_pass_since_refit = 0

        # Update best diagnostic anchor for LLM reflection (never pin anchor to unverified trust_pass)
        anchor_cand_fit = fitness if (decision != "trust_pass") else (fitness + 10.0)
        if anchor_cand_fit < best_any_fitness:
            best_any_fitness = anchor_cand_fit
            best_any_x = x_cand.copy()
            if nom_out.op_telemetry is not None:
                best_any_op = nom_out.op_telemetry
            # Summarize nominal + up to 3 worst observed corners for LLM Delta_PVT
            sorted_obs_k = sorted(obs_g.keys(), key=lambda ki: float(np.min(obs_g[ki])))
            picked_k = [0] + [ki for ki in sorted_obs_k if ki != 0][:3]
            best_any_corner_margins = {
                conds[ki].key: {
                    s.metric: round(float(obs_g[ki][mi]), 3) for mi, s in enumerate(task.specs)
                }
                for ki in picked_k
            }

        # Update 100% K-corner SPICE-verified incumbent!
        if exact_all_k and believed_feas:
            if not inc_closed:
                sims_at_first_close = ledger.charged_sims
            w_norm = worst_obj_raw / task.objective_scale
            if (not inc_closed) or (w_norm < inc_obj_norm):
                inc_closed = True
                inc_x = x_cand.copy()
                inc_obj_raw = worst_obj_raw
                inc_obj_norm = w_norm
                inc_worst_margin = worst_m
                inc_fom = fom

        cur_cert = controller.history[-1] if controller.history else None
        cur_wall_s = max(0.0, (time.perf_counter() - t_wall0) - ledger.excluded_seconds)
        trace.append(
            {
                "design_id": design_id,
                "sims": ledger.charged_sims,
                "sims_step": ledger.charged_sims - sims_before,
                "wall_s": round(cur_wall_s, 3),
                "decision": decision,
                "closed": inc_closed,
                "best_fom": round(inc_fom if inc_closed else max((pt.get("best_fom", 0.0) for pt in trace), default=fom if not believed_feas else 0.0), 4),
                "cand_fom": round(fom, 4),
                "best_obj_raw": inc_obj_raw if inc_closed else None,
                "q_t": cur_cert.q_t if cur_cert else None,
                "u_fpr": cur_cert.prism_u_fpr if cur_cert else None,
            }
        )
        # Ensure best_fom tracks best EXACT verified FoM when closed, or best infeasible FoM (<0.85) before closure
        if not inc_closed:
            trace[-1]["best_fom"] = round(
                max(trace[-2]["best_fom"] if len(trace) > 1 else 0.0, min(fom, 0.85)), 4
            )
        design_id += 1

    # Record closed-loop wall-clock BEFORE any out-of-loop diagnostic reporting or Pelgrom MC!
    wall_total = max(0.0, (time.perf_counter() - t_wall0) - ledger.excluded_seconds)

    # If never closed inside budget_sims, evaluate best_any_x out-of-loop ONLY to report true exact worst_margin/infeasible-FoM;
    # NEVER flip inc_closed=True or award feasible FoM (>0.85) outside the simulation budget!
    final_x = inc_x if inc_closed else best_any_x
    if not inc_closed:
        chk_map = simulate_conditions(
            task=task,
            x=final_x,
            conditions=conds,
            ledger=None,
            deck_kind="active_bin",
            single_deck=True,
            c_par_ff=cfg.c_par_ff,
        )
        G_chk = np.vstack(
            [
                task.margins(chk_map[c.key].metrics) if chk_map[c.key].ok else np.full(len(task.specs), -50.0)
                for c in conds
            ]
        )
        f_chk = [task.objective_value(chk_map[c.key].metrics) if chk_map[c.key].ok else np.inf for c in conds]
        _, rep_fom, rep_wm, rep_obj = compute_candidate_fitness_and_fom(task, G_chk, f_chk, False)
        inc_worst_margin = rep_wm
        inc_obj_raw = rep_obj
        inc_obj_norm = rep_obj / task.objective_scale if np.isfinite(rep_obj) else 20.0
        inc_fom = min(rep_fom, 0.85)

    fom_auc, feas_auc = compute_anytime_aucs(trace, cfg.budget_sims)

    mc_res: dict[str, Any] = {}
    if run_pelgrom_mc_trials > 0:
        from libs.prism.spice_batch import evaluate_pelgrom_mc

        mc_res = evaluate_pelgrom_mc(
            task=task,
            x=final_x,
            n_trials=run_pelgrom_mc_trials,
            seed=seed + 500,
            c_par_ff=cfg.c_par_ff,
        )

    final_cert_dict = vars(controller.history[-1]) if controller.history else {}
    cert_trace_dicts = [
        vars(s)
        for idx_s, s in enumerate(controller.history)
        if idx_s % max(1, len(controller.history) // 40) == 0 or idx_s == len(controller.history) - 1
    ]

    return OptimizationRunResult(
        method=method_label,
        task_name=task.name,
        suite=task.suite,
        pdk=task.pdk,
        seed=seed,
        closed_45pvt=inc_closed,
        best_x=[round(float(v), 6) for v in final_x],
        best_worst_margin=round(float(inc_worst_margin), 4),
        best_objective_raw=float(inc_obj_raw),
        best_objective_norm=round(float(inc_obj_norm), 5),
        best_fom=round(float(inc_fom), 4),
        sims_at_first_close=sims_at_first_close,
        anytime_fom_auc=fom_auc,
        anytime_feas_auc=feas_auc,
        total_charged_sims=ledger.charged_sims,
        audit_sims=ledger.audit_sims,
        incumbent_sims=ledger.incumbent_sims,
        ngspice_invocations=ledger.ngspice_invocations,
        wall_clock_s=round(wall_total, 3),
        spice_s=round(ledger.spice_seconds, 3),
        surrogate_s=round(ledger.surrogate_seconds, 3),
        llm_s=round(ledger.llm_seconds, 3),
        llm_calls=ledger.llm_calls,
        llm_prompt_tokens=ledger.llm_prompt_tokens,
        llm_completion_tokens=ledger.llm_completion_tokens,
        final_certificate=final_cert_dict,
        certificate_trace=cert_trace_dicts,
        trajectory=trace,
        pelgrom_mc=mc_res,
    )
