"""Unit, mathematical-invariant, and SPICE bit-exactness tests for PRISM."""

from __future__ import annotations

import numpy as np
import pytest

from libs.prism.benchmarks import ALL_TASK_NAMES, get_task
from libs.prism.llm_subspace import redact_secrets, synthesize_prism_subspace
from libs.prism.martingale_gate import MartingaleGateConfig, PrismMartingaleController
from libs.prism.spice_batch import ConditionLedger, evaluate_pelgrom_mc, simulate_conditions
from libs.prism.pdk_compiler import ngspice_bin, ptm_models_path, sky130_root


def _has_live_sky130() -> bool:
    try:
        return bool(ngspice_bin()) and sky130_root().is_dir()
    except Exception:
        return False


def _has_live_ptm() -> bool:
    try:
        return bool(ngspice_bin()) and ptm_models_path().is_file()
    except Exception:
        return False


def test_env_var_resolution(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setenv("NGSPICE_BIN", "/custom/bin/ngspice")
    assert ngspice_bin() == "/custom/bin/ngspice"

    corners_dir = tmp_path / "sky130A" / "libs.tech" / "ngspice" / "corners"
    corners_dir.mkdir(parents=True)
    monkeypatch.delenv("PRISM_SKY130_ROOT", raising=False)
    monkeypatch.setenv("SKY130_PDK_ROOT", str(tmp_path / "sky130A"))
    assert sky130_root() == (tmp_path / "sky130A").resolve()


def test_secret_redaction() -> None:
    raw = "Failed calling https://fast.example-relay.xyz/v1 with Bearer sk-AbCdEf1234567890XyZ"
    clean = redact_secrets(raw)
    assert "sk-AbCdEf" not in clean
    assert "example-relay" not in clean
    assert "sk-REDACTED" in clean


def test_all_18_tasks_and_symmetry_projectors() -> None:
    assert len(ALL_TASK_NAMES) == 18
    for name in ALL_TASK_NAMES:
        task = get_task(name)
        grid = task.grid()
        assert len(grid) == 45
        assert grid[0].proc == "tt" and abs(grid[0].temp - 27.0) < 1e-6
        pi = task.symmetry_projector()
        assert pi.shape == (task.dim, task.dim)
        assert np.allclose(pi @ pi, pi, atol=1e-12)
        assert np.allclose(pi.T, pi, atol=1e-12)
        assert task.orbit_dim == int(round(np.trace(pi)))


def test_proposition_1_lie_subspace_invariance_and_reachability() -> None:
    task = get_task("folded_cascode")
    rng = np.random.default_rng(42)
    pi = task.symmetry_projector()
    anchor = pi @ rng.uniform(0.2, 0.8, size=task.dim)
    state = synthesize_prism_subspace(
        task=task,
        epoch=0,
        anchor_x=anchor,
        anchor_op_telemetry=None,
        corner_margins={},
        history_x=[pi @ rng.uniform(0, 1, size=task.dim) for _ in range(8)],
        history_fitness=rng.uniform(1.0, 20.0, size=8).tolist(),
        prior_summaries=[],
        llm_client=None,
        ledger=None,
        rng=rng,
        r_target=5,
        gamma_perp=0.20,
    )
    # Check rank-revealing SVD orthonormality and exact range(Pi_O) invariance
    assert np.allclose(state.basis_u.T @ state.basis_u, np.eye(state.r_eff), atol=1e-12)
    assert np.allclose(pi @ state.basis_u, state.basis_u, atol=1e-12)

    # Check Proposition 1(1): exact 1:1 physical ratio invariance for arbitrary (u, u_perp)
    for _ in range(25):
        u = rng.uniform(-1.0, 1.0, size=state.r_eff)
        u_perp = rng.uniform(-1.0, 1.0, size=task.dim)
        x_cand = state.map_to_x(u, u_perp)
        decoded = task.decode(x_cand)
        for orb in task.symmetry_orbits:
            vals = [decoded[task.variables[idx].name] for idx in orb]
            for v in vals[1:]:
                assert abs(float(v) / float(vals[0]) - 1.0) < 1e-12

    # Check Proposition 1(2): exact reachability inside gamma_perp tube
    delta_sym = pi @ rng.uniform(-0.08, 0.08, size=task.dim)
    x_star = np.clip(state.center_x + delta_sym, 0.0, 1.0)
    dx = x_star - state.center_x
    if np.max(np.abs(dx)) <= state.gamma_perp and np.max(np.abs((state.basis_u.T @ dx) / state.step_scales)) <= 1.0:
        u_hit = (state.basis_u.T @ dx) / state.step_scales
        u_perp_hit = dx / state.gamma_perp
        x_rec = state.map_to_x(u_hit, u_perp_hit)
        assert np.allclose(x_rec, x_star, atol=1e-12)


def test_theorem_1b_knapsack_martingale_anytime_coverage() -> None:
    """Adversarial non-stationary Monte Carlo test of Theorem 1(b):
    Verify simultaneous anytime breach probability <= delta = 0.05 under abrupt regime shifts!
    """
    n_runs = 600
    breaches = 0
    for r in range(n_runs):
        ctrl = PrismMartingaleController(
            MartingaleGateConfig(alpha=0.05, delta=0.05, pi_min=0.08, pi_max=0.35),
            seed=r + 1000,
        )
        rng = np.random.default_rng(r + 5000)
        true_k_errors = 0
        true_n_exact0 = 0
        violated_anytime = False
        # Non-stationary adversarial schedule: early high error burst, middle quiet, late boundary drift
        for t in range(1, 121):
            if t % 3 != 0:
                feas = bool(t > 80 and rng.random() < 0.5)
                if not feas:
                    true_n_exact0 += 1
                snap = ctrl.record_exact(feas)
            else:
                score = float(ctrl.q_t + (0.05 if t < 45 else 1.8))
                pi_t = ctrl.predictable_propensity(score)
                # Adversary plants deterministic false passes (L_t = 1) during early burst t < 36
                true_feas = False if (t < 36 and t % 6 == 0) else True
                aud = ctrl.draw_audit_coin(pi_t)
                if not true_feas:
                    true_k_errors += 1
                snap = ctrl.record_trust_pass(pi_t, aud, audit_true_feasible=true_feas if aud else None)

            denom = true_n_exact0 + true_k_errors
            true_fpr = (true_k_errors / denom) if denom > 0 else 0.0
            if true_k_errors > snap.knapsack_u_k or true_fpr > snap.prism_u_fpr + 1e-9:
                violated_anytime = True
        if violated_anytime:
            breaches += 1

    emp_err = breaches / n_runs
    assert emp_err <= 0.05, f"Anytime coverage violated: empirical breach rate {emp_err:.3f} > 0.05"
    assert snap.prism_u_fpr < 0.50
    assert snap.prism_u_fpr < snap.freedman_u_fpr

    # Verify tight single-digit certificate on a clean trajectory (0 audited errors)
    clean_ctrl = PrismMartingaleController(
        MartingaleGateConfig(alpha=0.05, delta=0.05, pi_min=0.08, pi_max=0.35),
        seed=42,
    )
    for t in range(1, 221):
        if t % 4 != 0:
            clean_snap = clean_ctrl.record_exact(False)
        else:
            pi_t = clean_ctrl.predictable_propensity(clean_ctrl.q_t + 0.15)
            aud = clean_ctrl.draw_audit_coin(pi_t)
            clean_snap = clean_ctrl.record_trust_pass(pi_t, aud, audit_true_feasible=True if aud else None)
    assert clean_snap.prism_u_fpr < 0.15
    assert clean_snap.freedman_u_fpr > 0.25
    assert clean_snap.prism_u_fpr < 0.5 * clean_snap.freedman_u_fpr


@pytest.mark.skipif(not _has_live_sky130(), reason="Live ngspice + SKY130 PDK not configured")
def test_active_bin_single_deck_bit_exactness() -> None:
    """Verify Active-Bin + Single-Deck batching matches Full-PDK standalone runs on SKY130."""
    task = get_task("smc")
    x = np.full(task.dim, 0.52)
    conds = task.grid()[:4]  # tt nominal + 3 corners across VDD/Temp
    ledger_a = ConditionLedger(budget=100)
    ledger_b = ConditionLedger(budget=100)

    out_full = simulate_conditions(
        task, x, conds, ledger=ledger_a, deck_kind="full", single_deck=False
    )
    out_batch = simulate_conditions(
        task, x, conds, ledger=ledger_b, deck_kind="active_bin", single_deck=True, extract_op_nominal=True
    )
    assert ledger_a.charged_sims == ledger_b.charged_sims == 4
    assert ledger_b.ngspice_invocations < ledger_a.ngspice_invocations
    assert out_batch[conds[0].key].op_telemetry is not None
    assert out_batch[conds[0].key].op_telemetry["n_devices"] == 24

    for c in conds:
        m1 = out_full[c.key].metrics
        m2 = out_batch[c.key].metrics
        for k in m1:
            rel = abs(m1[k] - m2[k]) / max(abs(m1[k]), 1e-9)
            assert rel < 1e-4, f"Mismatch on {c.key} {k}: {m1[k]} vs {m2[k]}"


@pytest.mark.skipif(not (_has_live_sky130() and _has_live_ptm()), reason="Live ngspice + SKY130/PTM models not configured")
def test_pelgrom_mc_and_ptm_mismatch_spread() -> None:
    task = get_task("comparator")
    x = task.symmetry_projector() @ np.full(task.dim, 0.6)
    mc = evaluate_pelgrom_mc(task, x, n_trials=10, seed=7)
    assert mc["n_trials"] == 10
    assert 0.0 <= mc["yield_pct"] <= 100.0

    # Verify predictive PTM 45nm Pelgrom mismatch switch activates after model include (vos_std_mv > 0)
    ptm_task = get_task("fc_ptm45")
    x_ptm = ptm_task.symmetry_projector() @ np.full(ptm_task.dim, 0.55)
    mc_ptm = evaluate_pelgrom_mc(ptm_task, x_ptm, n_trials=12, seed=11)
    assert mc_ptm["n_trials"] == 12
    assert 0.0 <= mc_ptm["yield_pct"] <= 100.0
    assert float(mc_ptm.get("vos_std_mv", 0.0)) > 0.1


def test_freedman_fpr_clipping_and_comparator_waveforms() -> None:
    from pathlib import Path
    import json

    ctrl = PrismMartingaleController(
        MartingaleGateConfig(alpha=0.05, delta=0.05, pi_min=0.08, pi_max=0.35),
        seed=99,
    )
    pi_t = ctrl.predictable_propensity(ctrl.q_t)
    snap = ctrl.record_trust_pass(pi_t, audited=False, audit_true_feasible=None)
    assert 0.0 <= snap.freedman_u_fpr <= 1.0
    assert 0.0 <= snap.prism_u_fpr <= 1.0

    wf_path = Path(__file__).resolve().parents[2] / "outputs" / "prism" / "b5_cross_pdk_parasitics" / "waveforms.json"
    if wf_path.is_file():
        wf = json.loads(wf_path.read_text(encoding="utf-8"))
        assert "comparator" in wf
        comp_prism = wf["comparator"]["prism_opt"]
        for corner in ("tt_v1.800_t27", "ss_v1.656_t-40", "ff_v1.944_t125"):
            vdiff = comp_prism[corner]["waveforms"]["vdiff_v"]
            assert max(vdiff) > 0.5 and min(vdiff) < -0.5


