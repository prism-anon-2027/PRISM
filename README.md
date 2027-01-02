# PRISM: Physics-Reflected Invariant Subspace and Martingale-Certified Optimization for PVT-Robust Analog Sizing

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Simulator: ngspice 42](https://img.shields.io/badge/Simulator-ngspice%2042-009E73.svg)](https://ngspice.sourceforge.io/)

**Anonymous Reproducibility Artifact** · Repository: <https://github.com/prism-anon-2027/PRISM> · Companion Technical Report: [`PRISM_Technical_Report.pdf`](PRISM_Technical_Report.pdf) · Integrity Manifest: [`SHA256SUMS.txt`](SHA256SUMS.txt)

**PRISM** is a closed-loop analog and mixed-signal (AMS) transistor sizing framework that couples graph-extracted netlist automorphism invariants, BSIM4 operating-point-reflected frontier LLM subspace synthesis, cross-corner residual co-kriging with pre-coin optimistic LCB escalation, and propensity-exact knapsack-martingale risk certification under strict SPICE simulation budgets.

---

## 1-Command Pure-CPU Quickstart (`< 60s`, Zero API Keys, Zero PDK Required)

Verify all cryptographic digests, re-aggregate all `1,200` raw campaign records (`1,098` unique live-SPICE runs + `102` hydrated paired reference records) against `outputs/prism/summary_tables.json` with zero discrepancy, and execute pure-CPU mathematical and algorithmic invariant checks for Proposition 1 and Theorem 1:

```bash
python verify_artifact.py
```

`verify_artifact.py` executes three verification stages on pure CPU:
1. **Integrity, Syntax & Zero-Leakage Check**: Verifies `SHA256SUMS.txt` and CRLF-normalized `DATA_SHA256SUMS.txt` across all `outputs/prism/**` files, `configs/pvtgate/specs.yaml`, and `templates/netlist/analoggym/**`, compiles all staged `.py` files via `py_compile`, and checks `PRISM_Technical_Report.pdf`.
2. **Raw JSONL-to-Table Exactness Audit**: Re-aggregates all `1,200` evaluation records across `b1_main` (`405`), `b2_ablations` (`252`), `b3_backbones` (`90`), `b4_scaling_transfer` (`348`), `b5_cross_pdk_parasitics` (`105`), and `parasitic_sweep.json` (`432` sweeps), recomputing paired Wilcoxon Holm--Bonferroni p-values ($N=45$) and 10,000-resample cluster bootstrap CIs (`seed=202701`) and asserting **0 discrepancies** against `outputs/prism/summary_tables.json`.
3. **CPU Mathematical & Algorithmic Invariants**: Verifies $\Pi_{\mathcal{O}}^\top = \Pi_{\mathcal{O}} = \Pi_{\mathcal{O}}^2$ and $\mathrm{tr}(\Pi_{\mathcal{O}}) = d_{\mathcal{O}}$ across all 18 tasks, verifies Proposition 1 in `0-LLM` CPU mode ($U_e^\top U_e = I$, $\Pi_{\mathcal{O}} U_e = U_e$, exact 1:1 matched MOSFET physical dimensions, strictly positive-definite additive Matérn-5/2 Gram matrix $K_{XX} \succ 0$), runs `PrismCoKrigingSurrogate` OOF Ridge + XGBoost conditioning and optimistic LCB escalation checks, runs a 600-trial adversarial non-stationary Monte Carlo test of `PrismMartingaleController` (confirming empirical breach $\le 0.05$ and $U_T^{\mathrm{FPR}} < U_T^{\mathrm{Freedman}}$), replays recorded `B2` `certificate_trace` logs, and verifies StrongARM $\pm 5\,\mathrm{mV}$ latch regeneration across corners in `waveforms.json` (plus optional `--with-spice` live `ngspice` active-bin bit-exactness check).

---

## Core Architecture (`libs/prism/`)

1. **`PRISM-Subspace` (`libs/prism/benchmarks.py`, `libs/prism/llm_subspace.py`)**
   - Parses raw SPICE subcircuit MOSFET connectivity to build exact orthogonal symmetry-orbit projectors $\Pi_{\mathcal{O}}$ ($\Pi_{\mathcal{O}}^2 = \Pi_{\mathcal{O}}$), enforcing exact physical pair matching across symmetric orbits ($V_{\mathrm{os,sys}} = 0$ on port-symmetric differential topologies and zero geometric dimension-mismatch offset on mirror-loaded stages) without manual variable merging.
   - Extracts zero-extra-cost nominal BSIM4 `.op` transistor telemetry $\Phi_{\mathrm{OP}}$ ($V_{ds}-V_{dsat}$, $V_{gs}-V_{th}$, $g_m/I_D$, operating-region flags) alongside worst-corner margin shifts $\Delta_{\mathrm{PVT}}$ and reflects them through an OpenAI-compatible frontier LLM API to synthesize an oblique rank-$r$ Lie tangent basis $U_e = \mathrm{orth}(\Pi_{\mathcal{O}}\tilde{V}_e)$ via rank-revealing SVD with decaying orthogonal escape $\gamma_{\perp,e}$.
2. **`PRISM-CoKrig` (`libs/prism/pdk_compiler.py`, `libs/prism/spice_batch.py`, `libs/prism/cokriging.py`)**
   - Compiles bit-exact active-bin BSIM4 model decks ($0.00 \times 10^0$ metric error vs. full SKY130 library includes, $2.50\text{--}3.00\times$ faster `ngspice` startup) and executes probe-first adaptive single-deck batching ($b=1$ on risky corners, single-deck $b \le 9$ on high-confidence sweeps).
   - Models cross-corner shifts $g_k(x) = g_0(x) + \delta_k(x, \phi_{\mathrm{OP}}(x), \psi(c_k))$ via OOF-calibrated Ridge + XGBoost ensembles conditioned across observed corners through regularized PSD correlation matrices $\Sigma^{(m)}$, deterministically escalating potential incumbents via pre-coin optimistic LCB ($J_t^{\mathrm{LCB}} < \tilde{f}_{\mathrm{inc}}^\star$) before any audit coin draw.
3. **`PRISM-Martingale` (`libs/prism/martingale_gate.py`, `libs/prism/optimizer.py`)**
   - Audits unescalated trust-passes using an $\mathcal{F}_{t-1}$-predictable boundary-importance propensity $\pi_t(s_t) \in [\pi_{\min}, \pi_{\max}]$ concentrated near $s_t \approx q_t$, inverting a propensity-exact Bernoulli likelihood-ratio mixture martingale via 0-1 knapsack sorting to output non-vacuous anytime upper confidence bounds $U_T^{\mathrm{FPR}}(\delta)$ on selective-gate false-positive rate.

---

## Benchmark Suites & Headline Verified Results

All `1,098` unique closed-loop live-SPICE runs (`1,200` records across Blocks `B1`--`B5`) evaluate BSIM4v4.5 netlists across **$K = 45$ PVT corners** ($5$ process corners $\times$ $3$ supply rails $\times$ $\{-40, 27, 125\}^\circ\mathrm{C}$) plus out-of-loop **100-trial Pelgrom mismatch Monte Carlo** (`mc_mm_switch=1` at nominal `tt`, $27^\circ\mathrm{C}$) and lumped parasitic sweeps $C_{\mathrm{par}} \in \{0, 5, 10, 25, 50, 100\}\,\mathrm{fF}$:

- **Block B1 — 15 SKY130 Benchmarks (`9` Suite A pre-grouped AnalogGym op-amps + `6` Suite B ungrouped AMS blocks, $N = 405$ runs, $B_{\mathrm{sim}} = 675$, $B_{\mathrm{LLM}} = 6$)**:
  - **PRISM** achieves **71.11%** overall 45-PVT closure (**62.96%** Suite A; **83.33%** Suite B vs. **11.11%--27.78%** for all 8 baselines on ungrouped Suite B), **1.75 $\pm$ 1.01** Composite FoM, **383.0** Sims@Close, and **34.62%** Pelgrom mismatch yield ($p_{\mathrm{Holm}} \le 0.0216$ against all 8 published baselines: `PVTSizing-2.0` 46.67%, `CMA-ES+PPAAS` 44.44%, `ADO-LLM` 42.22%, `AutoSizer` 40.00%, `MACE/TPE+SoF` 37.78%, `LEDRO` 37.78%, `TuRBO-1+SoF` 33.33%, `Critical-Corner BO` 26.67%).
- **Block B2 — Module Ablations & Shadow-Oracle Certification ($N = 252$ runs)**:
  - Full **PRISM** reaches **66.67%** closure in **106.55 s** ($3.29\times$ faster than per-corner `TuRBO-1+SoF` at 16.67% / 350.42 s; removing $\Pi_{\mathcal{O}}$ drops closure to 22.22%).
  - Against full-grid shadow-oracle SPICE verification, **PRISM-Martingale** achieves **0.86%** realized $\mathrm{FPR}_T$ under a **9.86%** overall (**16.77%** active-gate vs. **78.75%** clipped Freedman--Ville) 95% anytime upper confidence bound.
- **Blocks B3--B5 — Backbone, Host-Transfer & Zero-LUT 45nm/22nm Cross-Node Scaling**:
  - Scales from **66.67%** (`0-LLM` PCA) to **77.78%** (`Haiku 4.5` / `Sonnet 5`) and **83.33%** (`Opus 5.5`, FoM **1.82**); lifts standalone `TuRBO-1`, `CMA-ES`, and `KDE-TPE` hosts from **16.67%--25.00%** to **66.67%--75.00%**; and reaches **93.33%** 45-PVT closure and **83.13%** Pelgrom yield on zero-LUT predictive ASU PTM 45nm/22nm tasks (`B5`, $N=105$), retaining **55.56%** 45-PVT survival at $C_{\mathrm{par}} = 50\,\mathrm{fF}$ (vs. 16.67% for `TuRBO-1+SoF`).

---

## Repository Structure

```text
├── PRISM_Technical_Report.pdf        # Anonymous technical report: complete proofs, 18 circuit specs & extended matrices
├── verify_artifact.py                # Standalone <60s cross-platform pure-CPU verification script
├── SHA256SUMS.txt                    # Full repository SHA-256 manifest
├── DATA_SHA256SUMS.txt               # LF-normalized SHA-256 manifest for outputs/prism/**
├── DATA_PROVENANCE.md                # Campaign data & external SKY130/PTM/ngspice provenance
├── libs/prism/                       # Core PRISM library (9 modules)
│   ├── benchmarks.py                 # 18 BSIM4 tasks (Suites A, B, C) & graph automorphism projector Pi_O
│   ├── pdk_compiler.py               # Bit-exact active-bin SKY130 & predictive PTM BSIM4 deck compiler
│   ├── spice_batch.py                # Probe-first single-deck ngspice engine, .op extractor & ConditionLedger
│   ├── llm_subspace.py               # OP-reflected frontier LLM oblique Lie basis & SVD orthonormalization
│   ├── cokriging.py                  # OOF Ridge + XGBoost shift model, PSD co-kriging & pre-coin optimistic LCB
│   ├── martingale_gate.py            # Boundary-importance AIPW controller & 0-1 knapsack martingale certificate
│   ├── optimizer.py                  # Closed-loop PRISM optimizer
│   └── baselines.py                  # Eight parity-locked published baselines in the shared ConditionLedger
├── configs/pvtgate/specs.yaml        # Pre-registered AnalogGym Suite A specification thresholds
├── templates/netlist/analoggym/      # Bundled AnalogGym SKY130 netlists, LDO_TB.txt, & variable bounds
├── outputs/prism/                    # Complete B1-B5 JSONL campaign records, waveforms, & summary_tables.json
├── scripts/
│   ├── run_prism_campaign.py         # Resumable parallel live-SPICE + frontier-API campaign runner
│   └── generate_prism_paper_assets.py# Deterministic data-to-LaTeX macro, table & vector figure generator
└── tests/unit/test_prism_core.py     # Unit, mathematical-invariant & optional live-ngspice bit-exactness tests
```

---

## Reproducing Live-SPICE Campaigns & Unit Tests

```bash
# 1. Clone the anonymous repository, install Python dependencies, and run pure-CPU verification + pytest
git clone https://github.com/prism-anon-2027/PRISM.git
cd PRISM
pip install -r requirements.txt
python verify_artifact.py
pytest -q

# 2. (Optional, when ngspice + SKY130/PTM models are installed) Run live-SPICE bit-exactness check & campaign
cp .env.example .env   # configure PRISM_SKY130_ROOT (or SKY130_PDK_ROOT), PRISM_PTM_MODELS, NGSPICE_BIN, and PRISM_API_KEY
python verify_artifact.py --with-spice
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python scripts/run_prism_campaign.py --blocks B1,B2,B3,B4,B5 --budget 675 --llm-budget 6 --workers 3 --mc-trials 100
```

## License

Code, configurations, and evaluation artifacts are released under the MIT License (`LICENSE`). Bundled `AnalogGym` templates retain their upstream license (`templates/netlist/analoggym/LICENSE`), and external `ngspice` and `SkyWater SKY130` installations remain governed by their upstream licenses.
