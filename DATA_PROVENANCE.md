# Data and Model-Card Provenance

This document describes the packaged evaluation artifacts, netlist templates, and external simulator/PDK interfaces for **PRISM** (*Physics-Reflected Invariant Subspace and Martingale-Certified Optimization for PVT-Robust Analog Sizing*).

## PRISM Campaign Outputs (`outputs/prism/**`)

`outputs/prism/**` contains the canonical live-SPICE + frontier-API campaign records produced by `scripts/run_prism_campaign.py` (`1,098` unique closed-loop SPICE runs across `1,200` evaluation records in Blocks `B1`--`B5`; `ngspice-42`, SkyWater `SKY130` `sky130A` active-bin BSIM4v4.5 corner decks for Suites A and B, and predictive `ASU PTM` BSIM4v4.5 corner decks with Pelgrom mismatch subcircuits for Suite C):

- `outputs/prism/b1_main/runs.jsonl`: 405 paired runs across 15 SKY130 tasks and 9 compared systems (`PRISM` + 8 published baselines; `B_sim=675`, `B_LLM=6`, 100-trial nominal `tt, 27C` Pelgrom mismatch Monte Carlo `mc_mm_switch=1`);
- `outputs/prism/b2_ablations/runs.jsonl`: 252 cumulative (`A0`--`A5`) and leave-one-out (`LOO`) ablation runs with out-of-budget shadow-oracle `FPR_T` verification and per-step `certificate_trace` logs;
- `outputs/prism/b3_backbones/runs.jsonl`: 90 evaluation records (`72` newly executed runs plus `18` shared `Sonnet-5` reference records from `B1`) across 5 LLM backbone tiers (`0-LLM`, `Haiku-4.5`, `Sonnet-5`, `Opus-5.5`, `GPT-6.2-Sol`);
- `outputs/prism/b4_scaling_transfer/runs.jsonl`: 348 evaluation records (`264` newly executed runs plus `84` shared paired reference records from `B1`) sweeping simulation budgets (`B_sim in {450, 675, 1125, 1800}` with `B_LLM in {4, 6, 8, 8}`), corner grids (`K in {9, 15, 27, 45}`), and host optimizer orthogonality (`TuRBO-1`, `CMA-ES`, `KDE-TPE`);
- `outputs/prism/b5_cross_pdk_parasitics/`: 105 zero-LUT cross-node runs on Suite C across 7 systems (`PRISM` + 6 published baselines; including 100-trial SPICE Pelgrom mismatch MC, `83.13%` yield for `PRISM`) plus `432` lumped `C_par in {0..100} fF` sweeps (`parasitic_sweep.json`) and cross-corner SPICE AC/transient waveforms (`waveforms.json`);
- `outputs/prism/summary_tables.json`: aggregated summary metrics, task-cluster bootstrap confidence intervals, active-gate (`|U_T|>0`) certificate statistics, and 8-baseline Holm--Bonferroni adjusted paired FoM Wilcoxon p-values consumed by `scripts/generate_prism_paper_assets.py` and verified deterministically by `verify_artifact.py`.

## Bundled Netlists and External Simulation Dependencies

- `templates/netlist/analoggym/**` contains bundled open-source `AnalogGym` subcircuit netlists, `LDO_TB.txt`, `LICENSE`, and design-variable bounds (Apache-2.0 / upstream `AnalogGym` benchmark definitions) so Suite A and `Basic_LDO` execute self-contained without external directory assumptions.
- **SkyWater SKY130 PDK**: Upstream project <https://github.com/google/skywater-pdk> (Apache-2.0). Users supply a local `sky130A` installation via `PRISM_SKY130_ROOT` or `SKY130_PDK_ROOT` for live SPICE re-simulation.
- **ASU PTM BSIM4v4.5 Model Cards**: Predictive academic `45nm` and `22nm LP` CMOS BSIM4v4.5 cards supplied via `PRISM_PTM_MODELS` (or `.pdk/ptm_cmosedu_models.spice`) and compiled into corner/mismatch decks by `libs/prism/pdk_compiler.py` for Suite C zero-LUT cross-node transfer experiments. These are public academic predictive BSIM4 cards, **not** foundry signoff PDKs.
- **ngspice**: Upstream circuit simulator (<https://ngspice.sourceforge.io/>), supplied via `NGSPICE_BIN` or `PATH`.
- Unless a file states otherwise, repository-authored code, configurations, evaluation records, and documentation are distributed under the root MIT `LICENSE`.

## Integrity Manifests

- `SHA256SUMS.txt` records the exact SHA-256 digest of every file in this repository.
- `DATA_SHA256SUMS.txt` lists the LF-normalized SHA-256 digest and byte size of every packaged campaign output file under `outputs/prism/**`.
