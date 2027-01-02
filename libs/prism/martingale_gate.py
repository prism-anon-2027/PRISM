"""PRISM-Martingale: Boundary-Importance Auditing & Propensity-Exact Knapsack-Martingale
Certification (Module 3, Theorem 1a--1b).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import numpy as np


DEFAULT_GAMMA_GRID: tuple[float, ...] = (0.15, 0.30, 0.45, 0.60, 0.75, 0.85, 0.92, 0.96, 0.99)


@dataclass
class MartingaleGateConfig:
    """Configuration for PRISM-Martingale selective verification & risk certification."""

    alpha: float = 0.05            # Target class-conditional False-Pass Rate (FPR)
    delta: float = 0.05            # Anytime confidence level (1 - delta = 95%)
    q_init: float = 2.15           # Conservative online start threshold (zero burn-in starvation)
    q_min: float = 0.95            # Minimum safety margin floor (in sigma units)
    q_cap: float = 6.50            # Upper threshold cap
    eta: float = 0.12              # Online doubly-robust learning rate
    pi_min: float = 0.08           # Interior minimum audit propensity
    pi_max: float = 0.35           # Boundary maximum audit propensity
    tau_s: float = 0.75            # Exponential boundary decay scale
    boundary_importance: bool = True
    uniform_pi: float = 0.12       # Used only when boundary_importance=False (LOO ablation)
    static_q: float | None = None  # Used only for static-threshold ablation
    batch_size: int = 3            # Conditions simulated per sequential co-kriging round
    kappa_inc: float = 2.5         # Optimistic LCB incumbent escalation factor
    shadow_oracle: bool = False    # Out-of-budget ground-truth shadow check for certificate plots


@dataclass
class CertificateSnapshot:
    """Anytime risk certificate state after ``t`` nominal-passing proposals."""

    step_t: int
    n_exact_infeasible: int        # N_{exact,0}(T)
    n_unescalated_tp: int          # |U_T|
    n_audits: int                  # sum_{s in U_T} A_s
    n_audited_errors: int          # k_T^{aud} = sum_{s in U_T} A_s L_s
    q_t: float
    knapsack_u_k: int              # U_T^K(delta): exact integer upper bound on K_T
    prism_u_fpr: float             # U_T^{FPR}(delta): exact (1-delta) upper CS on FPR_T
    freedman_u_fpr: float          # Classical clipped IPW Freedman-Ville upper bound (Freedman '75)
    shadow_true_fpr: float | None = None


class PrismMartingaleController:
    """Implements Theorem 1(a) online AIPW threshold control and Theorem 1(b) knapsack CS."""

    def __init__(self, cfg: MartingaleGateConfig, seed: int = 0) -> None:
        if not (0.0 < cfg.alpha < 1.0 and 0.0 < cfg.delta < 1.0):
            raise ValueError("alpha and delta must lie in (0, 1)")
        if not (0.0 < cfg.pi_min <= cfg.pi_max <= 1.0):
            raise ValueError("require 0 < pi_min <= pi_max <= 1")
        self.cfg = cfg
        self.rng = np.random.default_rng(seed + 104729)
        self.q_t: float = cfg.static_q if cfg.static_q is not None else cfg.q_init
        self.gamma_grid = np.asarray(DEFAULT_GAMMA_GRID, dtype=float)
        self.weights = np.full(len(self.gamma_grid), 1.0 / len(self.gamma_grid), dtype=float)

        # Exact counters along nominal-passing stream t = 1, ..., T
        self.step_t: int = 0
        self.n_exact_infeasible: int = 0
        self.n_exact_feasible: int = 0
        self.n_unescalated_tp: int = 0
        self.n_audits: int = 0
        self.n_audited_errors: int = 0

        # Records for Theorem 1(b) & Freedman comparison
        self._audited_error_pis: list[float] = []
        self._unaudited_pis: list[float] = []
        self._all_tp_pis: list[float] = []
        self._ipw_losses: list[float] = []       # A_s L_s / pi_s on s in U_T (0 on exact)
        self._min_pi_seen: float = cfg.pi_min
        self._shadow_hidden_errors: int = 0      # Tracked ONLY when shadow_oracle=True

        # Smoothed predictable baseline for AIPW variance reduction: phat = (m*alpha + k_aud)/(m + n_aud)
        self._prior_m: float = 4.0
        self.history: list[CertificateSnapshot] = []

    def predictable_propensity(self, score_s: float) -> float:
        """Compute ``G_{t-1}``-measurable audit propensity ``pi_t`` before flipping ``A_t``."""
        if self.cfg.static_q is not None:
            return self.cfg.pi_min
        if not self.cfg.boundary_importance:
            return float(np.clip(self.cfg.uniform_pi, self.cfg.pi_min, 1.0))
        excess = max(0.0, float(score_s) - self.q_t)
        pi = self.cfg.pi_min + (self.cfg.pi_max - self.cfg.pi_min) * math.exp(-excess / self.cfg.tau_s)
        return float(np.clip(pi, self.cfg.pi_min, self.cfg.pi_max))

    def predictable_dhat(self) -> float:
        """Predictable AIPW baseline ``dhat_t in [0, 1 - alpha]`` fixed before audit coin."""
        phat = (self._prior_m * self.cfg.alpha + self.n_audited_errors) / (self._prior_m + self.n_audits)
        phat = float(np.clip(phat, 0.0, 1.0))
        return (1.0 - self.cfg.alpha) * phat

    def draw_audit_coin(self, pi_t: float) -> bool:
        return bool(self.rng.random() < pi_t)

    def record_exact(self, true_feasible: bool) -> CertificateSnapshot:
        """Update controller on ``H_t == 'exact'`` (early-exit fail, full walk pass, or LCB escalation)."""
        self.step_t += 1
        y_t = 1 if true_feasible else 0
        if y_t == 0:
            self.n_exact_infeasible += 1
        else:
            self.n_exact_feasible += 1

        # Exact decision has L_t = 0 -> xi_t = -alpha * (1 - Y_t)
        xi_t = -self.cfg.alpha * (1 - y_t)
        if self.cfg.static_q is None:
            self.q_t = float(np.clip(self.q_t + self.cfg.eta * xi_t, self.cfg.q_min, self.cfg.q_cap))
        snap = self.current_certificate()
        self.history.append(snap)
        return snap

    def record_trust_pass(
        self,
        pi_t: float,
        audited: bool,
        audit_true_feasible: bool | None = None,
        shadow_true_feasible: bool | None = None,
    ) -> CertificateSnapshot:
        """Update controller and martingale certificate on an unescalated Trust-Pass ``t in U_T``."""
        self.step_t += 1
        self.n_unescalated_tp += 1
        self._min_pi_seen = min(self._min_pi_seen, pi_t)
        self._all_tp_pis.append(pi_t)
        dhat_t = self.predictable_dhat()

        if audited:
            assert audit_true_feasible is not None
            l_t = 0 if audit_true_feasible else 1
            d_t = (1.0 - self.cfg.alpha) * l_t
            xi_t = dhat_t + (d_t - dhat_t) / pi_t
            self.n_audits += 1
            if l_t == 1:
                self.n_audited_errors += 1
                self._audited_error_pis.append(pi_t)
            self._ipw_losses.append(l_t / pi_t)
            if l_t == 1 and self.cfg.shadow_oracle:
                self._shadow_hidden_errors += 1
        else:
            xi_t = dhat_t
            self._unaudited_pis.append(pi_t)
            self._ipw_losses.append(0.0)
            if self.cfg.shadow_oracle and shadow_true_feasible is False:
                self._shadow_hidden_errors += 1

        if self.cfg.static_q is None:
            self.q_t = float(np.clip(self.q_t + self.cfg.eta * xi_t, self.cfg.q_min, self.cfg.q_cap))

        snap = self.current_certificate()
        self.history.append(snap)
        return snap

    def current_certificate(self) -> CertificateSnapshot:
        """Evaluate Theorem 1(b) knapsack-inverted propensity-exact CS and Freedman comparison."""
        delta = self.cfg.delta
        k_aud = self.n_audited_errors
        m_unaud = len(self._unaudited_pis)

        if m_unaud == 0:
            u_k = k_aud
        else:
            sorted_pis = np.sort(np.asarray(self._unaudited_pis, dtype=float))
            err_pis = np.asarray(self._audited_error_pis, dtype=float)
            best_r = m_unaud
            for gamma, w_g in zip(self.gamma_grid, self.weights):
                # B_T(gamma) = log(1/(w_gamma * delta)) - sum_{s in A_T^{err}} log((1 - gamma)/(1 - gamma * pi_s))
                err_pen = float(np.sum(np.log((1.0 - gamma) / (1.0 - gamma * err_pis)))) if len(err_pis) else 0.0
                budget_b = math.log(1.0 / (w_g * delta)) - err_pen
                weights_a = -np.log(1.0 - gamma * sorted_pis)
                csum = np.cumsum(weights_a)
                # Largest r in {0, ..., m_unaud} with sum_{j=1}^r a_(j) < budget_b
                r_max = int(np.searchsorted(csum, budget_b, side="left"))
                if r_max < best_r:
                    best_r = r_max
            u_k = k_aud + best_r

        denom = self.n_exact_infeasible + u_k
        u_fpr = float(u_k / denom) if denom > 0 else 0.0

        # Side-by-side classical IPW Freedman-Ville bound (Freedman 1975) clipped to [0, 1]:
        t_u = self.n_unescalated_tp
        if t_u == 0:
            freedman_fpr = 0.0
        else:
            b_range = 1.0 / max(self._min_pi_seen, 1e-6)
            v_pred = sum((1.0 / p - 1.0) for p in self._all_tp_pis)
            log_term = math.log((t_u * (t_u + 1.0)) / delta)
            ipw_sum = sum(self._ipw_losses)
            u_k_freed = ipw_sum + math.sqrt(2.0 * max(v_pred, 1.0) * log_term) + (2.0 / 3.0) * b_range * log_term
            denom_freed = self.n_exact_infeasible + u_k_freed
            freedman_fpr = float(min(1.0, max(0.0, u_k_freed / max(denom_freed, 1.0))))

        shadow_fpr = None
        if self.cfg.shadow_oracle:
            true_n0 = self.n_exact_infeasible + self._shadow_hidden_errors
            shadow_fpr = float(self._shadow_hidden_errors / true_n0) if true_n0 > 0 else 0.0

        return CertificateSnapshot(
            step_t=self.step_t,
            n_exact_infeasible=self.n_exact_infeasible,
            n_unescalated_tp=self.n_unescalated_tp,
            n_audits=self.n_audits,
            n_audited_errors=k_aud,
            q_t=round(self.q_t, 6),
            knapsack_u_k=int(u_k),
            prism_u_fpr=float(u_fpr),
            freedman_u_fpr=float(freedman_fpr),
            shadow_true_fpr=float(shadow_fpr) if shadow_fpr is not None else None,
        )
