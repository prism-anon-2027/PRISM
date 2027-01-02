"""PRISM-CoKrig: Operating-Point-Conditioned Cross-Corner Shift Co-Kriging
and Pre-Coin Optimistic LCB Incumbent Escalation (Module 2).
"""

from __future__ import annotations

from dataclasses import dataclass
import time
import numpy as np
from sklearn.linear_model import Ridge

MARGIN_CLIP = 50.0
SIGMA_FLOOR = 1e-3
RESID_CLIP = 5.0


def _clip_arr(a: np.ndarray, lim: float = MARGIN_CLIP) -> np.ndarray:
    return np.clip(np.nan_to_num(a, nan=-lim, neginf=-lim, posinf=lim), -lim, lim)


@dataclass
class ShiftRow:
    """Single observed ``(candidate, non-nominal condition)`` training pair."""

    design_id: int
    x: np.ndarray            # (d,) in [0, 1]^d
    g0: np.ndarray           # (M,) nominal normalized margins
    op_vec: np.ndarray       # (12,) BSIM4 .op saturation/inversion telemetry features
    cond_feat: np.ndarray    # (4,) PVT condition descriptor
    target_g: np.ndarray     # (M,) observed normalized margins at condition k
    f0_norm: float           # nominal normalized objective f_0 / scale
    target_f_norm: float     # observed normalized objective f_k / scale at condition k
    k: int                   # condition index in {1, ..., K-1}


class PrismCoKrigingSurrogate:
    """OP-conditioned cross-corner shift predictor + shrunk PSD residual co-kriging."""

    def __init__(
        self,
        n_specs: int,
        n_conditions: int,
        seed: int = 0,
        use_op_features: bool = True,
        use_cokriging: bool = True,
        seq_prior_n: float = 8.0,
        seq_nugget: float = 0.05,
        seq_var_floor: float = 0.05,
    ) -> None:
        self.n_specs = n_specs
        self.n_conditions = n_conditions
        self.seed = seed
        self.use_op_features = use_op_features
        self.use_cokriging = use_cokriging
        self.seq_prior_n = seq_prior_n
        self.seq_nugget = seq_nugget
        self.seq_var_floor = seq_var_floor

        # Predicts M spec shifts + 1 objective shift = (M + 1) targets
        self.n_targets = n_specs + 1
        self._ridge_mean: Ridge | None = None
        self._xgb_mean_bst: Any = None
        self._xgb_scale_bst: Any = None
        self._global_scales: np.ndarray = np.ones(self.n_targets, dtype=float) * 0.5
        self._blend_xgb: float = 0.0
        self.corr: list[np.ndarray] | None = None
        self.ready: bool = False
        self.n_designs: int = 0
        self.fit_seconds: float = 0.0

    def _feat(self, x: np.ndarray, g0: np.ndarray, op_vec: np.ndarray, cond_feat: np.ndarray) -> np.ndarray:
        op_part = op_vec if self.use_op_features else np.zeros_like(op_vec)
        g0_scaled = _clip_arr(g0) / 5.0
        # Include physics-motivated interaction between cond_feat (proc/vdd/temp) and min_vds_margin / g0_min
        min_g0 = float(np.min(g0_scaled))
        min_vm = float(op_part[0]) if len(op_part) > 0 else 0.0
        inter = np.concatenate([cond_feat * min_g0, cond_feat * min_vm])
        return np.concatenate([x, g0_scaled, op_part, cond_feat, inter])

    def _build_matrices(self, rows: list[ShiftRow]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        X = np.stack([self._feat(r.x, r.g0, r.op_vec, r.cond_feat) for r in rows], axis=0)
        dg = np.stack([_clip_arr(r.target_g) - _clip_arr(r.g0) for r in rows], axis=0)
        df = np.array(
            [
                np.clip(r.target_f_norm - r.f0_norm, -20.0, 20.0)
                if (np.isfinite(r.target_f_norm) and np.isfinite(r.f0_norm))
                else 0.0
                for r in rows
            ],
            dtype=float,
        )[:, None]
        D = np.hstack([dg, df])
        groups = np.array([r.design_id for r in rows], dtype=int)
        ks = np.array([r.k for r in rows], dtype=int)
        return X, D, groups, ks

    def fit_and_oof(self, rows: list[ShiftRow], max_rows: int = 3200) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """Fit mean/scale/correlation models and return per-design OOF ``(ghat_oof, sig_oof)``."""
        t0 = time.perf_counter()
        if not rows:
            return {}
        if len(rows) > max_rows:
            by_d: dict[int, list[ShiftRow]] = {}
            for r in rows:
                by_d.setdefault(r.design_id, []).append(r)
            kept: list[ShiftRow] = []
            for did in reversed(sorted(by_d)):
                if len(kept) + len(by_d[did]) > max_rows and len(kept) > 200:
                    break
                kept.extend(by_d[did])
            rows = kept

        X, D, groups, ks = self._build_matrices(rows)
        X32 = np.ascontiguousarray(X, dtype=np.float32)
        D32 = np.ascontiguousarray(D, dtype=np.float32)
        uniq = np.unique(groups)
        self.n_designs = len(uniq)
        if self.n_designs < 2:
            return {}

        n_folds = min(3, self.n_designs)
        rng = np.random.default_rng(self.seed + 13)
        perm = rng.permutation(uniq)
        fold_map = {int(did): int(idx % n_folds) for idx, did in enumerate(perm)}
        folds = np.array([fold_map[int(g)] for g in groups], dtype=int)

        use_trees = self.n_designs >= 8 and len(rows) >= 40 and bool(np.any(np.std(D, axis=0) >= 1e-8))
        if use_trees:
            import xgboost as xgb

            xgb_kw = dict(
                n_estimators=55,
                max_depth=4,
                learning_rate=0.09,
                subsample=0.85,
                colsample_bytree=0.85,
                min_child_weight=2.0,
                max_bin=64,
                tree_method="hist",
                multi_strategy="multi_output_tree",
                n_jobs=1,
                verbosity=0,
            )
            self._blend_xgb = 0.75 if self.n_designs >= 14 else 0.50
        else:
            self._blend_xgb = 0.0

        oof_pred = np.zeros_like(D)
        for f in range(n_folds):
            tr, te = folds != f, folds == f
            if not np.any(tr) or not np.any(te):
                continue
            rm = Ridge(alpha=3.0).fit(X[tr], D[tr])
            pred_te = rm.predict(X[te])
            if use_trees and bool(np.any(np.std(D[tr], axis=0) >= 1e-8)):
                mdl = xgb.XGBRegressor(random_state=self.seed + 31 * f, **xgb_kw)
                mdl.fit(X32[tr], D32[tr])
                tree_te = np.asarray(mdl.get_booster().inplace_predict(X32[te]), dtype=float)
                if tree_te.ndim == 1:
                    tree_te = tree_te[:, None]
                pred_te = (1.0 - self._blend_xgb) * pred_te + self._blend_xgb * tree_te
            oof_pred[te] = pred_te

        resid = D - oof_pred
        abs_resid = np.abs(resid)
        # Global robust scale fallback (1.25 * mean abs OOF residual)
        self._global_scales = np.maximum(1.25 * np.mean(abs_resid, axis=0), 0.05)

        self._ridge_mean = Ridge(alpha=3.0).fit(X, D)
        if use_trees:
            mdl_full = xgb.XGBRegressor(random_state=self.seed + 200, **xgb_kw)
            mdl_full.fit(X32, D32)
            self._xgb_mean_bst = mdl_full.get_booster()
            if bool(np.any(np.std(abs_resid, axis=0) >= 1e-8)):
                smdl = xgb.XGBRegressor(
                    random_state=self.seed + 400,
                    n_estimators=40,
                    max_depth=3,
                    learning_rate=0.09,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    max_bin=64,
                    tree_method="hist",
                    multi_strategy="multi_output_tree",
                    n_jobs=1,
                    verbosity=0,
                )
                smdl.fit(X32, np.ascontiguousarray(abs_resid, dtype=np.float32))
                self._xgb_scale_bst = smdl.get_booster()
            else:
                self._xgb_scale_bst = None
        else:
            self._xgb_mean_bst = None
            self._xgb_scale_bst = None

        if self.use_cokriging:
            self.corr = self._fit_psd_correlations(resid, groups, ks)
        else:
            self.corr = None

        self.ready = True
        self.fit_seconds = time.perf_counter() - t0
        return {}

    def _fit_psd_correlations(self, resid: np.ndarray, groups: np.ndarray, ks: np.ndarray) -> list[np.ndarray]:
        K = self.n_conditions
        uniq, d_idx = np.unique(groups, return_inverse=True)
        out: list[np.ndarray] = []
        for m in range(self.n_targets):
            e = resid[:, m]
            R = np.full((len(uniq), K), np.nan, dtype=float)
            for k in range(1, K):
                sel = ks == k
                if not np.any(sel):
                    continue
                tau = 1.4826 * float(np.median(np.abs(e[sel]))) + 1e-6
                R[d_idx[sel], k] = np.clip(e[sel] / tau, -RESID_CLIP, RESID_CLIP)
            M_obs = (~np.isnan(R)).astype(float)
            R0 = np.nan_to_num(R, nan=0.0)
            n_co = M_obs.T @ M_obs
            sxy = R0.T @ R0
            sq = (R0 ** 2).T @ M_obs
            den = np.sqrt(np.maximum(sq * sq.T, 1e-18))
            rho = np.where(n_co > 1.5, sxy / den, 0.0)
            rho *= n_co / (n_co + self.seq_prior_n)
            rho[0, :] = rho[:, 0] = 0.0
            np.fill_diagonal(rho, 1.0)
            w, V = np.linalg.eigh(rho)
            rho_psd = (V * np.maximum(w, 1e-3)) @ V.T
            diag_rt = np.sqrt(np.maximum(np.diag(rho_psd), 1e-12))
            rho_psd = rho_psd / np.outer(diag_rt, diag_rt)
            rho_psd = (1.0 - self.seq_nugget) * rho_psd + self.seq_nugget * np.eye(K)
            out.append(rho_psd)
        return out

    def predict_all(
        self,
        x: np.ndarray,
        g0: np.ndarray,
        f0_norm: float,
        op_vec: np.ndarray,
        cond_feats: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Predict ``(ghat, gsig, fhat_norm, fsig_norm)`` across all ``K`` conditions."""
        X = np.stack([self._feat(x, g0, op_vec, cf) for cf in cond_feats], axis=0)
        X32 = np.ascontiguousarray(X, dtype=np.float32)
        d_pred = self._ridge_mean.predict(X)
        if self._xgb_mean_bst is not None and self._blend_xgb > 0.0:
            tree_d = np.asarray(self._xgb_mean_bst.inplace_predict(X32), dtype=float)
            if tree_d.ndim == 1:
                tree_d = tree_d[:, None]
            d_pred = (1.0 - self._blend_xgb) * d_pred + self._blend_xgb * tree_d

        sig = np.tile(self._global_scales, (len(cond_feats), 1))
        if self._xgb_scale_bst is not None:
            local_s = np.asarray(self._xgb_scale_bst.inplace_predict(X32), dtype=float)
            if local_s.ndim == 1:
                local_s = local_s[:, None]
            local_s = np.maximum(local_s, SIGMA_FLOOR)
            sig = 0.75 * local_s + 0.25 * self._global_scales[None, :]

        sig = np.maximum(sig, SIGMA_FLOOR)
        base_g = _clip_arr(g0)[None, :]
        ghat = base_g + d_pred[:, : self.n_specs]
        gsig = sig[:, : self.n_specs]
        ghat[0] = g0
        gsig[0] = SIGMA_FLOOR

        fhat = float(f0_norm) + d_pred[:, self.n_specs]
        fsig = sig[:, self.n_specs]
        fhat[0] = float(f0_norm)
        fsig[0] = SIGMA_FLOOR
        return ghat, gsig, fhat, fsig

    def condition(
        self,
        ghat: np.ndarray,
        gsig: np.ndarray,
        fhat: np.ndarray,
        fsig: np.ndarray,
        observed_g: dict[int, np.ndarray],
        observed_f: dict[int, float],
        remaining: list[int],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Condition unobserved corners ``R`` on observed corners ``S`` via shrunk PSD co-kriging."""
        R = list(remaining)
        g_r, gs_r = ghat[R].copy(), gsig[R].copy()
        f_r, fs_r = fhat[R].copy(), fsig[R].copy()
        S = [k for k in observed_g if k > 0]
        if not self.use_cokriging or self.corr is None or not S or not R:
            return g_r, gs_r, f_r, fs_r

        for m in range(self.n_specs):
            rho = self.corr[m]
            r_s = np.clip(
                (np.array([observed_g[k][m] for k in S]) - ghat[S, m]) / gsig[S, m],
                -RESID_CLIP,
                RESID_CLIP,
            )
            r_s = np.nan_to_num(r_s, nan=0.0)
            W = np.linalg.solve(rho[np.ix_(S, S)], rho[np.ix_(S, R)]).T
            mu = np.clip(W @ r_s, -RESID_CLIP, RESID_CLIP)
            var = np.clip(1.0 - np.einsum("ij,ji->i", W, rho[np.ix_(S, R)]), self.seq_var_floor, 1.0)
            g_r[:, m] = ghat[R, m] + gsig[R, m] * mu
            gs_r[:, m] = gsig[R, m] * np.sqrt(var)

        # Also condition objective shifts on observed_f
        S_f = [k for k in observed_f if k > 0 and np.isfinite(observed_f[k])]
        if S_f:
            rho_f = self.corr[self.n_specs]
            rf_s = np.clip(
                (np.array([observed_f[k] for k in S_f]) - fhat[S_f]) / fsig[S_f],
                -RESID_CLIP,
                RESID_CLIP,
            )
            Wf = np.linalg.solve(rho_f[np.ix_(S_f, S_f)], rho_f[np.ix_(S_f, R)]).T
            muf = np.clip(Wf @ rf_s, -RESID_CLIP, RESID_CLIP)
            varf = np.clip(1.0 - np.einsum("ij,ji->i", Wf, rho_f[np.ix_(S_f, R)]), self.seq_var_floor, 1.0)
            f_r = fhat[R] + fsig[R] * muf
            fs_r = fsig[R] * np.sqrt(varf)

        return g_r, gs_r, f_r, fs_r


def compute_optimistic_lcb_objective(
    observed_f_norm: dict[int, float],
    f_rem_mean: np.ndarray,
    f_rem_std: np.ndarray,
    kappa_inc: float = 2.5,
) -> float:
    """Compute ``J_LCB(x | S)`` (normalized by ``objective_scale``) before flipping audit coin."""
    obs_max = max(observed_f_norm.values()) if observed_f_norm else np.inf
    if len(f_rem_mean) == 0:
        return float(obs_max)
    rem_lcb_max = float(np.max(f_rem_mean - kappa_inc * f_rem_std))
    return float(max(obs_max, rem_lcb_max))
