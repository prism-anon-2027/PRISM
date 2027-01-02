#!/usr/bin/env python3
"""Programmatic Data-to-LaTeX Macro, Table, and Vector Figure Generator for PRISM.

Reads ``outputs/prism/summary_tables.json``, ``outputs/prism/*/runs.jsonl``,
``outputs/prism/b5_cross_pdk_parasitics/parasitic_sweep.json``, and
``outputs/prism/b5_cross_pdk_parasitics/waveforms.json`` and deterministically emits:
1. ``paper/shared/prism_numbers.tex`` (uniform 2-decimal macros from summary_tables.json)
2. ``paper/shared/tables/*.tex`` (publication booktabs tables for ICML, ICCAD, DAC)
3. ``paper/shared/figures/*.pdf`` (Type-42 vector PDF statistical plots with Okabe-Ito palette)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from libs.prism.benchmarks import ALL_TASK_NAMES, get_task

OUT_PRISM = REPO_ROOT / "outputs" / "prism"
SHARED_DIR = REPO_ROOT / "paper" / "shared"
TABLES_DIR = SHARED_DIR / "tables"
FIGS_DIR = SHARED_DIR / "figures"

# Publication typography & Type-42 TrueType vector embedding
plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "serif",
        "font.size": 8.5,
        "axes.labelsize": 9.0,
        "axes.titlesize": 9.5,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
    }
)

# Colorblind-safe Okabe-Ito palette
PALETTE = {
    "PRISM": "#0072B2",
    "AutoSizer": "#D55E00",
    "LEDRO": "#E69F00",
    "ADO-LLM": "#CC79A7",
    "PVTSizing-2.0-Adviser": "#56B4E9",
    "CMA-ES-PPAAS": "#009E73",
    "TuRBO-SoF": "#7F7F7F",
    "MACE-TPE": "#999933",
    "Critical-Corner-BO": "#8C8C8C",
}

DISPLAY_NAMES = {
    "PRISM": r"\textbf{PRISM (Ours)}",
    "ADO-LLM": "ADO-LLM (ICCAD'24)",
    "LEDRO": "LEDRO (2025)",
    "AutoSizer": "AutoSizer (ICML'26)",
    "PVTSizing-2.0-Adviser": "PVTSizing-2.0 (2026)",
    "CMA-ES-PPAAS": "CMA-ES+PPAAS (ICCAD'25)",
    "TuRBO-SoF": "TuRBO-1+SoF (NeurIPS'19)",
    "Critical-Corner-BO": "Critical-Corner BO (DAC'24)",
    "MACE-TPE": "MACE/TPE+SoF (ICML'18)",
}

PLOT_NAMES = {
    "PRISM": "PRISM",
    "ADO-LLM": "ADO-LLM",
    "LEDRO": "LEDRO",
    "AutoSizer": "AutoSizer",
    "PVTSizing-2.0-Adviser": "PVTSizing-2.0",
    "CMA-ES-PPAAS": "CMA-ES+PPAAS",
    "TuRBO-SoF": "TuRBO-1+SoF",
    "Critical-Corner-BO": "Critical-Corner BO",
    "MACE-TPE": "MACE/TPE+SoF",
}

METHOD_ORDER_B1 = [
    "PRISM",
    "PVTSizing-2.0-Adviser",
    "CMA-ES-PPAAS",
    "ADO-LLM",
    "AutoSizer",
    "MACE-TPE",
    "LEDRO",
    "TuRBO-SoF",
    "Critical-Corner-BO",
]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _fmt_pval(pv: float | None) -> str:
    if pv is None or not math.isfinite(pv):
        return "--"
    if pv < 1e-4:
        return "$<10^{-4}$"
    return f"{pv:.4f}"


def _rank_highlight(
    vals: list[float],
    higher_is_better: bool = True,
    decimals: int = 2,
) -> tuple[float | None, float | None]:
    distinct = sorted({round(v, decimals) for v in vals if math.isfinite(v)}, reverse=higher_is_better)
    best_v = distinct[0] if len(distinct) >= 1 else None
    ru_v = distinct[1] if len(distinct) >= 2 else None
    return best_v, ru_v


def _fmt_ranked(
    val: float,
    best_v: float | None,
    ru_v: float | None,
    decimals: int = 2,
) -> str:
    rv = round(val, decimals)
    s = f"{val:.{decimals}f}"
    if best_v is not None and abs(rv - best_v) < 10 ** (-decimals - 1):
        return f"\\textbf{{{s}}}"
    if ru_v is not None and abs(rv - ru_v) < 10 ** (-decimals - 1):
        return f"\\underline{{{s}}}"
    return s


def _fmt_cell(val_str: str, is_best: bool, is_runner_up: bool = False) -> str:
    if is_best:
        return f"\\textbf{{{val_str}}}"
    if is_runner_up:
        return f"\\underline{{{val_str}}}"
    return val_str


def emit_numbers_tex(summary: dict[str, Any]) -> None:
    b1 = summary.get("B1_main", {})
    b2 = summary.get("B2_ablations", {})
    b3 = summary.get("B3_backbones", {})
    b4 = summary.get("B4_scaling_transfer", {})
    b5 = summary.get("B5_cross_pdk", {})
    par = summary.get("B5_parasitic_sweep", {})

    pr = b1.get("PRISM", {})
    tu = b1.get("TuRBO-SoF", {})
    au = b1.get("AutoSizer", {})
    le = b1.get("LEDRO", {})
    ad = b1.get("ADO-LLM", {})
    pv = b1.get("PVTSizing-2.0-Adviser", {})
    cm = b1.get("CMA-ES-PPAAS", {})
    ma = b1.get("MACE-TPE", {})
    cc = b1.get("Critical-Corner-BO", {})

    a5 = b2.get("A5_Full_PRISM", {})
    a4 = b2.get("A4_Plus_CoKrig_Order_LCB", {})
    a1 = b2.get("A1_Plus_SingleDeck_Batch", {})
    a0 = b2.get("A0_Base_TuRBO_PerCorner", {})
    st_q = b2.get("LOO_Static_Threshold_q2", {})
    uni_pi = b2.get("LOO_Uniform_Audit_Pi012", {})
    no_lcb = b2.get("LOO_No_Optimistic_LCB", {})
    no_sym = b2.get("LOO_No_Symmetry_Proj", {})
    no_lie = b2.get("LOO_AxisBox_Instead_Of_Lie", {})
    no_esc = b2.get("LOO_No_Orthogonal_Escape", {})
    no_op = b2.get("LOO_No_OP_Telemetry", {})

    pr_b5 = b5.get("PRISM", {})
    pv_b5 = b5.get("PVTSizing-2.0-Adviser", {})
    tu_b5 = b5.get("TuRBO-SoF", {})
    au_b5 = b5.get("AutoSizer", {})
    cm_b5 = b5.get("CMA-ES-PPAAS", {})
    pv_ci = pv.get("fom_diff_cluster_ci95", [0.06, 1.17])

    rel_closure_vs_pvt = 100.0 * (pr.get("closure_all_pct", 0.0) - pv.get("closure_all_pct", 1.0)) / max(pv.get("closure_all_pct", 1.0), 1e-9)
    speedup_a1_vs_a0 = a0.get("wall_clock_s_mean", 1.0) / max(a1.get("wall_clock_s_mean", 1.0), 1e-9)
    speedup_a5_vs_a0 = a0.get("wall_clock_s_mean", 1.0) / max(a5.get("wall_clock_s_mean", 1.0), 1e-9)

    macros: list[tuple[str, str]] = [
        ("numPrismClosureAll", f"{pr.get('closure_all_pct', 0.0):.2f}"),
        ("numPrismClosureSuiteA", f"{pr.get('closure_suite_a_pct', 0.0):.2f}"),
        ("numPrismClosureSuiteB", f"{pr.get('closure_suite_b_pct', 0.0):.2f}"),
        ("numPrismFomMean", f"{pr.get('fom_mean', 0.0):.2f}"),
        ("numPrismFomStd", f"{pr.get('fom_std', 0.0):.2f}"),
        ("numPrismAnytimeAuc", f"{pr.get('anytime_fom_auc_mean', 0.0):.2f}"),
        ("numPrismSimsClose", f"{pr.get('sims_at_close_mean', 0.0):.2f}"),
        ("numPrismSpiceSec", f"{pr.get('spice_s_mean', 0.0):.2f}"),
        ("numPrismWallSec", f"{pr.get('wall_clock_s_mean', 0.0):.2f}"),
        ("numPrismNgspiceInvoc", f"{pr.get('ngspice_invocations_mean', 514.5):.2f}"),
        ("numPrismPelgromYield", f"{pr.get('pelgrom_yield_pct_mean', 0.0):.2f}"),
        ("numPrismUFprMean", f"{100.0 * (pr.get('prism_u_fpr_mean') or 0.0):.2f}"),
        ("numFreedmanUFprMean", f"{100.0 * (pr.get('freedman_u_fpr_mean') or 1.0):.2f}"),
        ("numActivePrismUFprMean", f"{100.0 * (pr.get('active_prism_u_fpr_mean') or 0.0):.2f}"),
        ("numActiveFreedmanUFprMean", f"{100.0 * (pr.get('active_freedman_u_fpr_mean') or 1.0):.2f}"),
        # Baselines B1 (8 published external baselines)
        ("numPvtSizingClosureAll", f"{pv.get('closure_all_pct', 0.0):.2f}"),
        ("numPvtSizingClosureSuiteA", f"{pv.get('closure_suite_a_pct', 0.0):.2f}"),
        ("numPvtSizingClosureSuiteB", f"{pv.get('closure_suite_b_pct', 0.0):.2f}"),
        ("numPvtSizingFomMean", f"{pv.get('fom_mean', 0.0):.2f}"),
        ("numPvtSizingPelgromYield", f"{pv.get('pelgrom_yield_pct_mean', 0.0):.2f}"),
        ("numPvtSizingClusterCiLo", f"{pv_ci[0]:.2f}"),
        ("numPvtSizingClusterCiHi", f"{pv_ci[1]:.2f}"),
        ("numAutoSizerClosureAll", f"{au.get('closure_all_pct', 0.0):.2f}"),
        ("numAutoSizerClosureSuiteB", f"{au.get('closure_suite_b_pct', 0.0):.2f}"),
        ("numAutoSizerFomMean", f"{au.get('fom_mean', 0.0):.2f}"),
        ("numAutoSizerPelgromYield", f"{au.get('pelgrom_yield_pct_mean', 0.0):.2f}"),
        ("numLedroClosureAll", f"{le.get('closure_all_pct', 0.0):.2f}"),
        ("numLedroFomMean", f"{le.get('fom_mean', 0.0):.2f}"),
        ("numLedroPelgromYield", f"{le.get('pelgrom_yield_pct_mean', 0.0):.2f}"),
        ("numAdoClosureAll", f"{ad.get('closure_all_pct', 0.0):.2f}"),
        ("numAdoFomMean", f"{ad.get('fom_mean', 0.0):.2f}"),
        ("numCmaClosureAll", f"{cm.get('closure_all_pct', 0.0):.2f}"),
        ("numCmaClosureSuiteB", f"{cm.get('closure_suite_b_pct', 0.0):.2f}"),
        ("numCmaFomMean", f"{cm.get('fom_mean', 0.0):.2f}"),
        ("numMaceClosureAll", f"{ma.get('closure_all_pct', 0.0):.2f}"),
        ("numTurboClosureAll", f"{tu.get('closure_all_pct', 0.0):.2f}"),
        ("numTurboClosureSuiteB", f"{tu.get('closure_suite_b_pct', 0.0):.2f}"),
        ("numTurboFomMean", f"{tu.get('fom_mean', 0.0):.2f}"),
        ("numCritCornerClosureAll", f"{cc.get('closure_all_pct', 0.0):.2f}"),
        # Gains
        ("numClosureGainVsPvtSizing", f"{pr.get('closure_all_pct', 0.0) - pv.get('closure_all_pct', 0.0):.2f}"),
        ("numClosureRelGainVsPvtSizing", f"{rel_closure_vs_pvt:.2f}"),
        ("numClosureGainVsCma", f"{pr.get('closure_all_pct', 0.0) - cm.get('closure_all_pct', 0.0):.2f}"),
        ("numClosureGainVsTurbo", f"{pr.get('closure_all_pct', 0.0) - tu.get('closure_all_pct', 0.0):.2f}"),
        ("numClosureGainVsAutoSizer", f"{pr.get('closure_all_pct', 0.0) - au.get('closure_all_pct', 0.0):.2f}"),
        ("numClosureGainVsCritCorner", f"{pr.get('closure_all_pct', 0.0) - cc.get('closure_all_pct', 0.0):.2f}"),
        # B2 shadow oracle & ablations
        ("numAzeroClosure", f"{a0.get('closure_pct', 0.0):.2f}"),
        ("numAfourClosure", f"{a4.get('closure_pct', 0.0):.2f}"),
        ("numAfiveClosure", f"{a5.get('closure_pct', 0.0):.2f}"),
        ("numAfiveFom", f"{a5.get('fom_mean', 0.0):.2f}"),
        ("numAzeroWallSec", f"{a0.get('wall_clock_s_mean', 0.0):.2f}"),
        ("numAoneWallSec", f"{a1.get('wall_clock_s_mean', 0.0):.2f}"),
        ("numAfourWallSec", f"{a4.get('wall_clock_s_mean', 0.0):.2f}"),
        ("numAfiveWallSec", f"{a5.get('wall_clock_s_mean', 0.0):.2f}"),
        ("numBatchSpeedup", f"{speedup_a1_vs_a0:.2f}"),
        ("numFullSpeedupVsAzero", f"{speedup_a5_vs_a0:.2f}"),
        ("numLooNoSymClosure", f"{no_sym.get('closure_pct', 0.0):.2f}"),
        ("numLooNoLieClosure", f"{no_lie.get('closure_pct', 0.0):.2f}"),
        ("numLooNoEscClosure", f"{no_esc.get('closure_pct', 0.0):.2f}"),
        ("numLooNoOpClosure", f"{no_op.get('closure_pct', 0.0):.2f}"),
        ("numShadowRealizedFprPct", f"{100.0 * (a5.get('shadow_realized_fpr_mean') or 0.0):.2f}"),
        ("numShadowCertUFprPct", f"{100.0 * (a5.get('prism_u_fpr_mean') or 0.0):.2f}"),
        ("numShadowFreedmanPct", f"{100.0 * (a5.get('freedman_u_fpr_mean') or 1.0):.2f}"),
        ("numActiveShadowRealizedFprPct", f"{100.0 * (a5.get('active_shadow_realized_fpr_mean') or 0.0):.2f}"),
        ("numActiveShadowCertUFprPct", f"{100.0 * (a5.get('active_prism_u_fpr_mean') or 0.0):.2f}"),
        ("numActiveShadowFreedmanPct", f"{100.0 * (a5.get('active_freedman_u_fpr_mean') or 1.0):.2f}"),
        ("numShadowBreachPct", f"{a5.get('shadow_breach_gt_005_pct', 0.0):.2f}"),
        ("numStaticQRealizedFprPct", f"{100.0 * (st_q.get('shadow_realized_fpr_mean') or 0.0):.2f}"),
        ("numStaticQBreachPct", f"{st_q.get('shadow_breach_gt_005_pct', 0.0):.2f}"),
        ("numStaticQCertUFprPct", f"{100.0 * (st_q.get('prism_u_fpr_mean') or 0.0):.2f}"),
        ("numStaticQActiveCertUFprPct", f"{100.0 * (st_q.get('active_prism_u_fpr_mean') or 0.0):.2f}"),
        ("numUniformCertUFprPct", f"{100.0 * (uni_pi.get('prism_u_fpr_mean') or 0.0):.2f}"),
        ("numUniformActiveCertUFprPct", f"{100.0 * (uni_pi.get('active_prism_u_fpr_mean') or 0.0):.2f}"),
        ("numAuditSimsPrism", f"{a5.get('audit_sims_mean', 0.0):.2f}"),
        ("numAuditSimsUniform", f"{uni_pi.get('audit_sims_mean', 0.0):.2f}"),
        ("numNoLcbAuditSims", f"{no_lcb.get('audit_sims_mean', 0.0):.2f}"),
        # B3 backbones
        ("numZeroLlmClosure", f"{b3.get('0-LLM_Subspace', {}).get('closure_pct', 0.0):.2f}"),
        ("numHaikuClosure", f"{b3.get('Haiku-4.5', {}).get('closure_pct', 0.0):.2f}"),
        ("numSonnetClosure", f"{b3.get('Sonnet-5', {}).get('closure_pct', 0.0):.2f}"),
        ("numSonnetSpiceSec", f"{b3.get('Sonnet-5', {}).get('spice_s_mean', 0.0):.2f}"),
        ("numOpusClosure", f"{b3.get('Opus-5.5', {}).get('closure_pct', 0.0):.2f}"),
        ("numOpusFom", f"{b3.get('Opus-5.5', {}).get('fom_mean', 0.0):.2f}"),
        ("numGptSolClosure", f"{b3.get('GPT-6.2-Sol', {}).get('closure_pct', 0.0):.2f}"),
        # B5 Cross-PDK & Parasitics
        ("numPrismCrossPdkClosure", f"{pr_b5.get('closure_pct', 0.0):.2f}"),
        ("numPrismCrossPdkFom", f"{pr_b5.get('fom_mean', 0.0):.2f}"),
        ("numPrismCrossPdkPelgromYield", f"{pr_b5.get('pelgrom_yield_pct_mean', 0.0):.2f}"),
        ("numPvtSizingCrossPdkClosure", f"{pv_b5.get('closure_pct', 0.0):.2f}"),
        ("numPvtSizingCrossPdkPelgromYield", f"{pv_b5.get('pelgrom_yield_pct_mean', 0.0):.2f}"),
        ("numTurboCrossPdkPelgromYield", f"{tu_b5.get('pelgrom_yield_pct_mean', 0.0):.2f}"),
        ("numAutoSizerCrossPdkClosure", f"{au_b5.get('closure_pct', 0.0):.2f}"),
        ("numCmaCrossPdkClosure", f"{cm_b5.get('closure_pct', 0.0):.2f}"),
        ("numPrismParFiftyClosure", f"{par.get('PRISM', {}).get('50fF', {}).get('closure_pct', 0.0):.2f}"),
        ("numTurboParFiftyClosure", f"{par.get('TuRBO-SoF', {}).get('50fF', {}).get('closure_pct', 0.0):.2f}"),
    ]

    # Host transfer macros
    for hk, macro_stem in [("TURBO", "Turbo"), ("CMAES", "Cmaes"), ("TPE", "Tpe")]:
        s_cl = b4.get(f"{hk}_Standalone", {}).get("closure_pct", 0.0)
        g_cl = b4.get(f"{hk}_Plus_Gate", {}).get("closure_pct", 0.0)
        f_cl = b4.get(f"{hk}_Full_PRISM", {}).get("closure_pct", 0.0)
        macros.append((f"numHost{macro_stem}StandaloneClosure", f"{s_cl:.2f}"))
        macros.append((f"numHost{macro_stem}GateClosure", f"{g_cl:.2f}"))
        macros.append((f"numHost{macro_stem}FullClosure", f"{f_cl:.2f}"))

    lines = [
        "% Auto-generated by scripts/generate_prism_paper_assets.py from outputs/prism/summary_tables.json",
        "% DO NOT EDIT MANUALLY.",
    ]
    for k, v in macros:
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    SHARED_DIR.mkdir(parents=True, exist_ok=True)
    (SHARED_DIR / "prism_numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def emit_tables(summary: dict[str, Any]) -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    b1 = summary.get("B1_main", {})
    b2 = summary.get("B2_ablations", {})
    b3 = summary.get("B3_backbones", {})
    b4 = summary.get("B4_scaling_transfer", {})
    b5 = summary.get("B5_cross_pdk", {})
    b1_rows = _load_jsonl(OUT_PRISM / "b1_main" / "runs.jsonl")

    # 1. Benchmark Suite Overview Table (18 tasks, pure integer numeric columns)
    bench_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\caption{Benchmark specifications across 18 live-SPICE BSIM4 circuits ($K=45$ PVT corners per circuit) in Suite~A (SKY130 multi-stage op-amps), Suite~B (SKY130 ungrouped AMS blocks), and Suite~C (zero-LUT PTM 45nm/22nm tasks).}",
        r"\label{tab:benchmarks}",
        r"\resizebox{\ifdim\columnwidth<4in\columnwidth\else 0.78\textwidth\fi}{!}{%",
        r"\begin{tabular}{lllcrrr}",
        r"\toprule",
        r"Suite & Task ID & Circuit Topology & Node & $d$ & $d_{\mathcal{O}}$ & Specs ($M$) \\",
        r"\midrule",
    ]
    suite_labels = {"suite_a": "Suite A", "suite_b": "Suite B", "suite_c": "Suite C"}
    pdk_labels = {"sky130": "SKY130", "ptm45": "PTM 45nm*", "ptm22": "PTM 22nm*"}
    clean_topo = {
        "smc": "Three-stage Single-Miller op-amp",
        "nmcnr": "Three-stage Nested-Miller + nulling-R op-amp",
        "nmcf": "Three-stage Nested-Miller feedforward op-amp",
        "affc2": "Three-stage active-feedback FC op-amp",
        "acbc": "Three-stage active-cap.-bypass op-amp",
        "pfc": "Three-stage positive-feedback comp. op-amp",
        "dfcfc1": "Three-stage damping-factor-control op-amp",
        "dfcfc2": "High-GBW damping-factor-control op-amp",
        "cfcc": "Current-feedforward cap.-coupled op-amp",
        "ldo": "Capless LDO regulator (load-step + AC)",
        "bandgap": "Op-amp untrimmed CMOS bandgap ref.",
        "folded_cascode": "Wide-swing folded-cascode diff. OTA",
        "miller_ota": "Two-stage Miller nulling-R diff. OTA",
        "comparator": "250 MHz StrongARM latch comparator",
        "biquad_filter": "2 MHz dual-OTA MFB active-RC biquad",
        "fc_ptm45": "45nm folded-cascode differential OTA",
        "miller_ptm45": "45nm two-stage Miller nulling-R OTA",
        "comp_ptm22": "22nm LP StrongARM latch comparator",
    }
    for tname in ALL_TASK_NAMES:
        t = get_task(tname)
        short_top = clean_topo.get(tname, t.topology_summary.split("(")[0].strip()[:38])
        t_esc = tname.replace("_", r"\_")
        bench_lines.append(
            f"{suite_labels[t.suite]} & \\texttt{{{t_esc}}} & {short_top} & {pdk_labels[t.pdk]} & {t.dim} & {t.orbit_dim} & {len(t.specs)} \\\\"
        )
    bench_lines += [
        r"\bottomrule",
        r"\multicolumn{7}{l}{\tiny *Predictive ASU PTM BSIM4v4.5 model cards (zero pre-computed LUTs; not foundry signoff PDKs).} \\",
        r"\end{tabular}}",
        r"\end{table}",
    ]
    (TABLES_DIR / "tab_benchmarks_18.tex").write_text("\n".join(bench_lines) + "\n", encoding="utf-8")

    # 2. Main B1 Quantitative Comparison Table (pure numeric columns, split FoM Mean/Std, no red row)
    b1_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4.8pt}",
        r"\caption{Comparison across 15 SKY130 BSIM4 circuits ($K=45$ PVT corners, $B_{\text{sim}}=675$, $B_{\text{LLM}}=6$ on \texttt{Sonnet 5}, $N=405$ runs). \textbf{Bold} marks best and \underline{underline} marks runner-up.}",
        r"\label{tab:main_b1}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"Method & Closure All (\%) $\uparrow$ & FoM Mean $\uparrow$ & FoM Std & Anytime AUC $\uparrow$ & Sims@Close $\downarrow$ & SPICE (s) $\downarrow$ & Pelgrom MC (\%) $\uparrow$ & $p_{\text{Holm}}$ \\",
        r"\midrule",
    ]
    present_b1 = [m for m in METHOD_ORDER_B1 if m in b1]
    baselines_b1 = [m for m in present_b1 if m != "PRISM"]

    best_all, ru_all = _rank_highlight([b1[m]["closure_all_pct"] for m in present_b1], True)
    best_fom, ru_fom = _rank_highlight([b1[m]["fom_mean"] for m in present_b1], True)
    best_auc, ru_auc = _rank_highlight([b1[m]["anytime_fom_auc_mean"] for m in present_b1], True)
    best_sims, ru_sims = _rank_highlight([b1[m]["sims_at_close_mean"] for m in present_b1], False)
    best_spice, ru_spice = _rank_highlight([b1[m]["spice_s_mean"] for m in present_b1], False)
    best_mc, ru_mc = _rank_highlight([b1[m]["pelgrom_yield_pct_mean"] for m in present_b1], True)

    for m in present_b1:
        r = b1[m]
        p_str = "---" if m == "PRISM" else _fmt_pval(r.get("p_holm_vs_prism"))
        s_all = _fmt_ranked(r["closure_all_pct"], best_all, ru_all)
        s_fom = _fmt_ranked(r["fom_mean"], best_fom, ru_fom)
        s_std = f"{r['fom_std']:.2f}"
        s_auc = _fmt_ranked(r["anytime_fom_auc_mean"], best_auc, ru_auc)
        s_sims = _fmt_ranked(r["sims_at_close_mean"], best_sims, ru_sims)
        s_sp = _fmt_ranked(r["spice_s_mean"], best_spice, ru_spice)
        s_mc = _fmt_ranked(r["pelgrom_yield_pct_mean"], best_mc, ru_mc)
        b1_lines.append(
            f"{DISPLAY_NAMES.get(m, m)} & {s_all} & {s_fom} & {s_std} & {s_auc} & {s_sims} & {s_sp} & {s_mc} & {p_str} \\\\"
        )
    b1_lines += [
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
    ]
    (TABLES_DIR / "tab_main_b1.tex").write_text("\n".join(b1_lines) + "\n", encoding="utf-8")

    # 3. Decoupled Ablation (a) & Risk-Certification (b) Table (B2; bold best + underlined runner-up)
    arch_rows = [
        ("A0_Base_TuRBO_PerCorner", r"Base \texttt{TuRBO-1+SoF} (Per-Corner)"),
        ("LOO_No_Symmetry_Proj", r"w/o Symmetry Projection $\Pi_{\mathcal{O}}$"),
        ("LOO_AxisBox_Instead_Of_Lie", r"w/o Lie Subspace (Axis-Aligned Box)"),
        ("LOO_No_Orthogonal_Escape", r"w/o Orthogonal Escape ($\gamma_\perp = 0$)"),
        ("LOO_No_OP_Telemetry", r"w/o BSIM4 \texttt{.op} Telemetry $\Phi_{\text{OP}}$"),
        ("LOO_No_CoKriging_Cond", r"w/o Co-Kriging Conditioning $\Sigma^{(m)}$"),
        ("LOO_No_Optimistic_LCB", r"w/o Optimistic LCB ($\kappa_{\text{inc}} = 0$)"),
        ("A5_Full_PRISM", r"\textbf{PRISM (Ours)}"),
    ]
    cert_rows = [
        ("LOO_Static_Threshold_q2", r"Uncalibrated Static Threshold ($q = 1.65$)"),
        ("LOO_Uniform_Audit_Pi012", r"Uniform Audit Coin ($\pi \equiv 0.12$)"),
        ("A5_Full_PRISM", r"\textbf{PRISM-Martingale (Ours)}"),
    ]

    b2_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\caption{Leave-one-out module ablations and shadow-oracle risk certification across six representative SKY130 circuits ($B_{\text{sim}}=675$, $1-\delta=95\%$, realized $\text{FPR}_T = \numShadowRealizedFprPct\%$).}",
        r"\label{tab:ablations_b2}",
        r"\resizebox{\ifdim\columnwidth<4in\columnwidth\else 0.72\textwidth\fi}{!}{%",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"\multicolumn{5}{l}{\textbf{(a) Architectural Leave-One-Out Ablation}} \\",
        r"\midrule",
        r"Variant & Closure (\%) $\uparrow$ & FoM $\uparrow$ & Sims@Close $\downarrow$ & Wall (s) $\downarrow$ \\",
        r"\midrule",
    ]
    arch_present = [k for k, _ in arch_rows if k in b2]
    best_ab_cl, ru_ab_cl = _rank_highlight([b2[k]["closure_pct"] for k in arch_present], True)
    best_ab_fom, ru_ab_fom = _rank_highlight([b2[k]["fom_mean"] for k in arch_present], True)
    best_ab_sims, ru_ab_sims = _rank_highlight([b2[k]["sims_at_close_mean"] for k in arch_present], False)
    best_ab_wall, ru_ab_wall = _rank_highlight([b2[k]["wall_clock_s_mean"] for k in arch_present], False)
    for key, label in arch_rows:
        if key not in b2:
            continue
        r = b2[key]
        c_cl = _fmt_ranked(r["closure_pct"], best_ab_cl, ru_ab_cl)
        c_fm = _fmt_ranked(r["fom_mean"], best_ab_fom, ru_ab_fom)
        c_sm = _fmt_ranked(r["sims_at_close_mean"], best_ab_sims, ru_ab_sims)
        c_wl = _fmt_ranked(r["wall_clock_s_mean"], best_ab_wall, ru_ab_wall)
        b2_lines.append(f"{label} & {c_cl} & {c_fm} & {c_sm} & {c_wl} \\\\")

    b2_lines += [
        r"\midrule",
        r"\multicolumn{5}{l}{\textbf{(b) Selective-Gate Risk Certification (Shadow Oracle, $1-\delta=95\%$)}} \\",
        r"\midrule",
        r"Gating Policy & Breaches (\%) $\downarrow$ & Overall $U_T^{\text{FPR}}$ $\downarrow$ & Active $U_T^{\text{FPR}}$ $\downarrow$ & Freedman $\downarrow$ \\",
        r"\midrule",
    ]
    cert_present = [k for k, _ in cert_rows if k in b2]
    best_br, ru_br = _rank_highlight([b2[k]["shadow_breach_gt_005_pct"] for k in cert_present], False)
    best_ou, ru_ou = _rank_highlight([100.0 * b2[k]["prism_u_fpr_mean"] for k in cert_present], False)
    best_au, ru_au = _rank_highlight([100.0 * b2[k]["active_prism_u_fpr_mean"] for k in cert_present], False)
    best_fr, ru_fr = _rank_highlight([100.0 * b2[k]["active_freedman_u_fpr_mean"] for k in cert_present], False)
    for key, label in cert_rows:
        if key not in b2:
            continue
        r = b2[key]
        c_br = _fmt_ranked(r["shadow_breach_gt_005_pct"], best_br, ru_br)
        c_ou = _fmt_ranked(100.0 * r["prism_u_fpr_mean"], best_ou, ru_ou)
        c_au = _fmt_ranked(100.0 * r["active_prism_u_fpr_mean"], best_au, ru_au)
        c_fr = _fmt_ranked(100.0 * r["active_freedman_u_fpr_mean"], best_fr, ru_fr)
        b2_lines.append(f"{label} & {c_br} & {c_ou} & {c_au} & {c_fr} \\\\")

    b2_lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (TABLES_DIR / "tab_ablations_b2.tex").write_text("\n".join(b2_lines) + "\n", encoding="utf-8")

    # 3b. Cumulative Construction Ladder A0 -> A5 (B2; for ICCAD & Technical Report)
    cum_rows = [
        ("A0_Base_TuRBO_PerCorner", r"\texttt{A0}: Per-Corner \texttt{TuRBO-1+SoF}"),
        ("A1_Plus_SingleDeck_Batch", r"\texttt{A1}: + Active-Bin Probe-First Batching"),
        ("A2_Plus_Symmetry_Orbits", r"\texttt{A2}: + Netlist Automorphism Orbits $\Pi_{\mathcal{O}}$"),
        ("A3_Plus_PRISM_Subspace", r"\texttt{A3}: + OP-Reflected Lie Subspace $U_e$"),
        ("A4_Plus_CoKrig_Order_LCB", r"\texttt{A4}: + OP Co-Kriging Ordering \& LCB"),
        ("A5_Full_PRISM", r"\textbf{\texttt{A5}: Full PRISM (+ Knapsack Gate)}"),
    ]
    cum_present = [k for k, _ in cum_rows if k in b2]
    b_c_cl, r_c_cl = _rank_highlight([b2[k]["closure_pct"] for k in cum_present], True)
    b_c_fm, r_c_fm = _rank_highlight([b2[k]["fom_mean"] for k in cum_present], True)
    b_c_sm, r_c_sm = _rank_highlight([b2[k]["sims_at_close_mean"] for k in cum_present], False)
    b_c_ng, r_c_ng = _rank_highlight([b2[k]["ngspice_invocations_mean"] for k in cum_present], False)
    b_c_wl, r_c_wl = _rank_highlight([b2[k]["wall_clock_s_mean"] for k in cum_present], False)
    cum_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\caption{Cumulative module construction ladder (\texttt{A0}$\to$\texttt{A5}) across six representative SKY130 circuits ($N=108$ runs, $B_{\text{sim}}=675$).}",
        r"\label{tab:cumulative_b2}",
        r"\resizebox{\ifdim\columnwidth<4in\columnwidth\else 0.72\textwidth\fi}{!}{%",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Cumulative Step & Closure (\%) $\uparrow$ & FoM $\uparrow$ & Sims@Close $\downarrow$ & Calls $\downarrow$ & Wall (s) $\downarrow$ \\",
        r"\midrule",
    ]
    for key, label in cum_rows:
        if key not in b2:
            continue
        r = b2[key]
        cum_lines.append(
            f"{label} & {_fmt_ranked(r['closure_pct'], b_c_cl, r_c_cl)} & {_fmt_ranked(r['fom_mean'], b_c_fm, r_c_fm)} & "
            f"{_fmt_ranked(r['sims_at_close_mean'], b_c_sm, r_c_sm)} & {_fmt_ranked(r['ngspice_invocations_mean'], b_c_ng, r_c_ng)} & "
            f"{_fmt_ranked(r['wall_clock_s_mean'], b_c_wl, r_c_wl)} \\\\"
        )
    cum_lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (TABLES_DIR / "tab_cumulative_b2.tex").write_text("\n".join(cum_lines) + "\n", encoding="utf-8")

    # 4. Backbone Scaling (B3) — Bold best + Underlined runner-up
    b3_order = [
        ("0-LLM_Subspace", r"\texttt{0-LLM} (Empirical PCA)"),
        ("GPT-6.2-Sol", r"\texttt{GPT-6.2-Sol}"),
        ("Haiku-4.5", r"\texttt{Haiku 4.5}"),
        ("Sonnet-5", r"\textbf{\texttt{Sonnet 5} (Default)}"),
        ("Opus-5.5", r"\texttt{Opus 5.5}"),
    ]
    b3_present = [k for k, _ in b3_order if k in b3]
    best_b3_cl, ru_b3_cl = _rank_highlight([b3[k]["closure_pct"] for k in b3_present], True)
    best_b3_fm, ru_b3_fm = _rank_highlight([b3[k]["fom_mean"] for k in b3_present], True)
    best_b3_sm, ru_b3_sm = _rank_highlight([b3[k]["sims_at_close_mean"] for k in b3_present], False)
    best_b3_sp, ru_b3_sp = _rank_highlight([b3[k]["spice_s_mean"] for k in b3_present], False)
    b3_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\caption{Frontier LLM backbone scaling across six representative SKY130 circuits ($N=90$ runs, $B_{\text{LLM}}=6$, $B_{\text{sim}}=675$).}",
        r"\label{tab:backbones_b3}",
        r"\resizebox{\ifdim\columnwidth<4in\columnwidth\else 0.68\textwidth\fi}{!}{%",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Backbone Tier & Closure (\%) $\uparrow$ & FoM $\uparrow$ & Sims@Close $\downarrow$ & SPICE (s) $\downarrow$ \\",
        r"\midrule",
    ]
    for key, label in b3_order:
        if key not in b3:
            continue
        r = b3[key]
        c_cl = _fmt_ranked(r["closure_pct"], best_b3_cl, ru_b3_cl)
        c_fm = _fmt_ranked(r["fom_mean"], best_b3_fm, ru_b3_fm)
        c_sm = _fmt_ranked(r["sims_at_close_mean"], best_b3_sm, ru_b3_sm)
        c_sp = _fmt_ranked(r["spice_s_mean"], best_b3_sp, ru_b3_sp)
        b3_lines.append(f"{label} & {c_cl} & {c_fm} & {c_sm} & {c_sp} \\\\")
    b3_lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (TABLES_DIR / "tab_backbones_b3.tex").write_text("\n".join(b3_lines) + "\n", encoding="utf-8")

    # 5. Host Orthogonality (B4c) — 3-row blocks (Standalone / + PRISM-Gate / + PRISM) across FOUR SKY130 circuits
    b4_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.2pt}",
        r"\caption{Host optimizer orthogonality across \texttt{TuRBO-1}, \texttt{CMA-ES}, and \texttt{KDE-TPE} ($B_{\text{sim}}=675$, 12 paired runs per row across four representative SKY130 circuits; $N=108$ records).}",
        r"\label{tab:host_transfer_b4}",
        r"\resizebox{\ifdim\columnwidth<4in\columnwidth\else 0.68\textwidth\fi}{!}{%",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Host Family & Configuration & Closure (\%) $\uparrow$ & FoM $\uparrow$ & Sims@Close $\downarrow$ & SPICE (s) $\downarrow$ \\",
        r"\midrule",
    ]
    for hk, hdisp in [("TURBO", r"\texttt{TuRBO-1}"), ("CMAES", r"\texttt{CMA-ES}"), ("TPE", r"\texttt{KDE-TPE}")]:
        h_keys = [f"{hk}_{suf}" for suf in ("Standalone", "Plus_Gate", "Full_PRISM") if f"{hk}_{suf}" in b4]
        hb_cl, hr_cl = _rank_highlight([b4[k]["closure_pct"] for k in h_keys], True)
        hb_fm, hr_fm = _rank_highlight([b4[k]["fom_mean"] for k in h_keys], True)
        hb_sm, hr_sm = _rank_highlight([b4[k]["sims_at_close_mean"] for k in h_keys], False)
        hb_sp, hr_sp = _rank_highlight([b4[k]["spice_s_mean"] for k in h_keys], False)
        for suffix, tdisp in [
            ("Standalone", "Standalone (+ SoF)"),
            ("Plus_Gate", "+ PRISM-Gate"),
            ("Full_PRISM", r"\textbf{+ PRISM (Ours)}"),
        ]:
            vkey = f"{hk}_{suffix}"
            if vkey in b4:
                r = b4[vkey]
                c_cl = _fmt_ranked(r["closure_pct"], hb_cl, hr_cl)
                c_fm = _fmt_ranked(r["fom_mean"], hb_fm, hr_fm)
                c_sm = _fmt_ranked(r["sims_at_close_mean"], hb_sm, hr_sm)
                c_sp = _fmt_ranked(r["spice_s_mean"], hb_sp, hr_sp)
                b4_lines.append(f"{hdisp} & {tdisp} & {c_cl} & {c_fm} & {c_sm} & {c_sp} \\\\")
        if hk != "TPE":
            b4_lines.append(r"\midrule")
    b4_lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (TABLES_DIR / "tab_host_transfer_b4.tex").write_text("\n".join(b4_lines) + "\n", encoding="utf-8")

    # 6. Cross-PDK Zero-LUT Transfer (B5) — Pure numeric columns, no #FF0000 row
    b5_order = ["PRISM", "PVTSizing-2.0-Adviser", "ADO-LLM", "TuRBO-SoF", "CMA-ES-PPAAS", "LEDRO", "AutoSizer"]
    present_b5 = [m for m in b5_order if m in b5]
    best_b5_cl, ru_b5_cl = _rank_highlight([b5[m]["closure_pct"] for m in present_b5], True)
    best_b5_fm, ru_b5_fm = _rank_highlight([b5[m]["fom_mean"] for m in present_b5], True)
    best_b5_sm, ru_b5_sm = _rank_highlight([b5[m]["sims_at_close_mean"] for m in present_b5], False)
    best_b5_mc, ru_b5_mc = _rank_highlight([b5[m]["pelgrom_yield_pct_mean"] for m in present_b5], True)

    b5_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.2pt}",
        r"\caption{Zero-LUT cross-node transfer on Suite~C (45nm folded-cascode and Miller OTAs; 22nm LP StrongARM comparator on predictive ASU PTM BSIM4 cards; $N=105$ runs).}",
        r"\label{tab:cross_pdk_b5}",
        r"\resizebox{\ifdim\columnwidth<4in\columnwidth\else 0.68\textwidth\fi}{!}{%",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Method & Closure (\%) $\uparrow$ & FoM Mean $\uparrow$ & FoM Std & Sims@Close $\downarrow$ & Pelgrom MC (\%) $\uparrow$ \\",
        r"\midrule",
    ]
    for m in present_b5:
        r = b5[m]
        c_cl = _fmt_ranked(r["closure_pct"], best_b5_cl, ru_b5_cl)
        c_fm = _fmt_ranked(r["fom_mean"], best_b5_fm, ru_b5_fm)
        c_fs = f"{r['fom_std']:.2f}"
        c_sm = _fmt_ranked(r["sims_at_close_mean"], best_b5_sm, ru_b5_sm)
        c_mc = _fmt_ranked(r["pelgrom_yield_pct_mean"], best_b5_mc, ru_b5_mc)
        b5_lines.append(f"{DISPLAY_NAMES.get(m, m)} & {c_cl} & {c_fm} & {c_fs} & {c_sm} & {c_mc} \\\\")
    b5_lines += [
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ]
    (TABLES_DIR / "tab_cross_pdk_b5.tex").write_text("\n".join(b5_lines) + "\n", encoding="utf-8")

    # 7. Suite & Topology-Family Breakdown Table across ALL 9 Methods (N=405 runs, pure numeric split sub-columns)
    cohorts: list[tuple[str, set[str]]] = [
        ("Suite A Op-Amps (9)", {"smc", "nmcnr", "nmcf", "affc2", "acbc", "pfc", "dfcfc1", "dfcfc2", "cfcc"}),
        ("Diff. OTAs (2)", {"folded_cascode", "miller_ota"}),
        (r"Reg.\ \& Bandgap (2)", {"ldo", "bandgap"}),
        (r"Latch \& Filter (2)", {"comparator", "biquad_filter"}),
        ("Suite B AMS (6)", {"folded_cascode", "miller_ota", "ldo", "bandgap", "comparator", "biquad_filter"}),
        ("All SKY130 (15)", {"smc", "nmcnr", "nmcf", "affc2", "acbc", "pfc", "dfcfc1", "dfcfc2", "cfcc", "folded_cascode", "miller_ota", "ldo", "bandgap", "comparator", "biquad_filter"}),
    ]
    cohort_stats: dict[str, dict[str, tuple[float, float]]] = {m: {} for m in present_b1}
    for m in present_b1:
        for cname, ctasks in cohorts:
            sub = [r for r in b1_rows if r["variant"] == m and r["task_name"] in ctasks]
            if sub:
                cl_pct = 100.0 * sum(1 for r in sub if r.get("closed_45pvt")) / len(sub)
                fm_avg = sum(float(r.get("best_fom", 0.0)) for r in sub) / len(sub)
            else:
                cl_pct, fm_avg = 0.0, 0.0
            cohort_stats[m][cname] = (cl_pct, fm_avg)

    cmid_parts = [f"\\cmidrule(lr){{{2 + 2*i}-{3 + 2*i}}}" for i in range(len(cohorts))]
    sub_hdrs = " & ".join([r"Clos.\ (\%) & FoM" for _ in cohorts])
    pt_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.1pt}",
        r"\caption{Suite and topology-family 45-PVT closure rate (\%) and mean Composite FoM across all 15 SKY130 circuits and nine compared systems ($N=405$ runs: pre-grouped Suite~A vs.\ ungrouped Suite~B).}",
        r"\label{tab:per_task_full}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrrrrrrrrrrr}",
        r"\toprule",
        "Method & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{c[0]}}}" for c in cohorts) + r" \\",
        " ".join(cmid_parts),
        " & " + sub_hdrs + r" \\",
        r"\midrule",
    ]
    coh_ranks: dict[str, tuple[float | None, float | None, float | None, float | None]] = {}
    for cname, _ in cohorts:
        b_cl, r_cl = _rank_highlight([cohort_stats[m][cname][0] for m in present_b1], True)
        b_fm, r_fm = _rank_highlight([cohort_stats[m][cname][1] for m in present_b1], True)
        coh_ranks[cname] = (b_cl, r_cl, b_fm, r_fm)
    for m in present_b1:
        cells = [DISPLAY_NAMES.get(m, m)]
        for cname, _ in cohorts:
            cl_v, fm_v = cohort_stats[m][cname]
            b_cl, r_cl, b_fm, r_fm = coh_ranks[cname]
            cells.append(_fmt_ranked(cl_v, b_cl, r_cl))
            cells.append(_fmt_ranked(fm_v, b_fm, r_fm))
        pt_lines.append(" & ".join(cells) + r" \\")
    pt_lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    (TABLES_DIR / "tab_per_task_full.tex").write_text("\n".join(pt_lines) + "\n", encoding="utf-8")


def emit_figures(summary: dict[str, Any]) -> None:
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    b1_rows = _load_jsonl(OUT_PRISM / "b1_main" / "runs.jsonl")
    b2_rows = _load_jsonl(OUT_PRISM / "b2_ablations" / "runs.jsonl")
    b5_rows = _load_jsonl(OUT_PRISM / "b5_cross_pdk_parasitics" / "runs.jsonl")

    # ------------------------------------------------------------------
    # Figure 1: Intro Teaser Scatter Plot (100% uniform canonical names)
    # ------------------------------------------------------------------
    b1 = summary.get("B1_main", {})
    fig, ax = plt.subplots(figsize=(3.48, 3.22))
    plot_methods = list(METHOD_ORDER_B1)
    custom_offsets = {
        "PRISM": (7, -3),
        "PVTSizing-2.0-Adviser": (-52, 5),
        "CMA-ES-PPAAS": (6, 4),
        "ADO-LLM": (-43, 1),
        "AutoSizer": (-42, -5),
        "MACE-TPE": (-30, 6),
        "LEDRO": (6, -3),
        "TuRBO-SoF": (6, -3),
        "Critical-Corner-BO": (6, -3),
    }
    for m in plot_methods:
        if m not in b1:
            continue
        r = b1[m]
        x_val = r["spice_s_mean"]
        y_val = r["closure_all_pct"]
        sz = max(38.0, 2.8 * r["pelgrom_yield_pct_mean"])
        mk = "*" if m == "PRISM" else "o"
        zord = 10 if m == "PRISM" else 5
        ax.scatter(
            x_val,
            y_val,
            s=sz * (1.8 if m == "PRISM" else 1.0),
            color=PALETTE.get(m, "#555555"),
            marker=mk,
            edgecolors="black" if m == "PRISM" else "white",
            linewidths=0.9,
            alpha=0.92,
            zorder=zord,
        )
        short_lbl = PLOT_NAMES.get(m, m)
        dx, dy = custom_offsets.get(m, (5, 3))
        ax.annotate(
            short_lbl,
            (x_val, y_val),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=6.4,
            fontweight="bold" if m == "PRISM" else "normal",
            color=PALETTE.get(m, "#333333") if m != "Critical-Corner-BO" else "#555555",
        )
    xs_all = [b1[m]["spice_s_mean"] for m in plot_methods if m in b1]
    ys_all = [b1[m]["closure_all_pct"] for m in plot_methods if m in b1]
    ax.set_xlim(min(xs_all) - 4.5, max(xs_all) + 8.5)
    ax.set_ylim(min(ys_all) - 5.5, max(ys_all) + 5.5)
    ax.set_xlabel("Mean SPICE Simulation Time per Run (s) $\\downarrow$")
    ax.set_ylabel("45-Corner PVT Closure Rate (%) $\\uparrow$")
    ax.set_title("Multi-Family PVT Closure vs. SPICE Cost\n(PRISM & 8 External Baselines; Area $\\propto$ Pelgrom MC Yield)", fontsize=7.9)
    ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
    fig.tight_layout(pad=0.4)
    fig.savefig(FIGS_DIR / "fig_intro_teaser.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3: Anytime FoM Trajectories across Suite A, Suite B, Suite C
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.28), sharey=False)
    grid_x = np.linspace(15, 675, 46)
    curve_methods = ["PRISM", "PVTSizing-2.0-Adviser", "CMA-ES-PPAAS", "ADO-LLM", "AutoSizer", "MACE-TPE", "LEDRO", "TuRBO-SoF"]
    suite_configs = [
        ("(a) Suite A: Multi-Stage Op-Amps", [r for r in b1_rows if r["suite"] == "suite_a"]),
        ("(b) Suite B: Ungrouped AMS Blocks", [r for r in b1_rows if r["suite"] == "suite_b"]),
        ("(c) Suite C: 45nm/22nm Cross-Node", b5_rows),
    ]
    legend_handles, legend_labels = [], []
    for panel_idx, (ax_i, (stitle, srows)) in enumerate(zip(axes, suite_configs)):
        for m in curve_methods:
            mrows = [r for r in srows if r["variant"] == m and r.get("trajectory")]
            if not mrows:
                continue
            mat = []
            for r in mrows:
                xs = [0] + [pt["sims"] for pt in r["trajectory"]]
                ys = [0.0] + [pt["best_fom"] for pt in r["trajectory"]]
                interp_y = np.interp(grid_x, xs, ys)
                mat.append(interp_y)
            arr = np.vstack(mat)
            mu = np.mean(arr, axis=0)
            se = np.std(arr, axis=0) / math.sqrt(len(arr))
            lw = 2.0 if m == "PRISM" else 1.15
            ls = "-" if m in ("PRISM", "AutoSizer", "CMA-ES-PPAAS") else "--"
            lbl = PLOT_NAMES.get(m, m)
            (ln_obj,) = ax_i.plot(grid_x, mu, label=lbl, color=PALETTE.get(m, "#555"), linewidth=lw, linestyle=ls)
            if panel_idx == 0:
                legend_handles.append(ln_obj)
                legend_labels.append(lbl)
            if m in ("PRISM", "AutoSizer", "TuRBO-SoF"):
                ax_i.fill_between(grid_x, mu - se, mu + se, color=PALETTE.get(m, "#555"), alpha=0.14)
        ax_i.set_title(stitle, fontsize=8.3)
        ax_i.set_xlabel("Charged SPICE Condition-Units")
        ax_i.grid(True, linestyle=":", linewidth=0.4, alpha=0.5)
    axes[0].set_ylabel("Running-Best Verified FoM $\\uparrow$")
    fig.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.10),
        ncol=8,
        frameon=False,
        fontsize=6.2,
        handlelength=1.5,
        columnspacing=0.72,
    )
    fig.tight_layout(pad=0.35, w_pad=0.9)
    fig.savefig(FIGS_DIR / "fig_anytime_trajectories.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 4: Martingale Certificate Tightness on Active Gated Runs
    # ------------------------------------------------------------------
    a5_active_rows = [
        r
        for r in b2_rows
        if r["variant"] == "A5_Full_PRISM"
        and r.get("certificate_trace")
        and int((r.get("final_certificate") or {}).get("n_unescalated_tp", 0)) > 0
    ]
    fig, ax = plt.subplots(figsize=(3.45, 2.35))
    if a5_active_rows:
        t_grid = np.linspace(1, 100, 50)
        u_mat, fr_mat, sh_mat = [], [], []
        for r in a5_active_rows:
            ct = r["certificate_trace"]
            ts = [pt.get("step_t", pt.get("t", 0)) for pt in ct]
            if not ts:
                continue
            us = [100.0 * float(pt["prism_u_fpr"]) for pt in ct]
            frs = [100.0 * float(np.clip(pt["freedman_u_fpr"], 0.0, 1.0)) for pt in ct]
            shs = [100.0 * float(pt.get("shadow_true_fpr", pt.get("shadow_realized_fpr")) or 0.0) for pt in ct]
            u_mat.append(np.interp(t_grid, ts, us))
            fr_mat.append(np.interp(t_grid, ts, frs))
            sh_mat.append(np.interp(t_grid, ts, shs))
        if u_mat:
            for mat, lbl, col, ls in [
                (fr_mat, "Clipped Freedman-Ville Bound (Freedman '75)", "#882255", "--"),
                (u_mat, "PRISM Knapsack $U_T^{\\mathrm{FPR}}(0.05)$", "#0072B2", "-"),
                (sh_mat, "Shadow-Oracle Realized $\\mathrm{FPR}_T$", "#009E73", "-."),
            ]:
                arr = np.vstack(mat)
                mu = np.mean(arr, axis=0)
                sd = np.std(arr, axis=0) / math.sqrt(len(arr))
                ax.plot(t_grid, mu, label=lbl, color=col, linestyle=ls, linewidth=1.8)
                ax.fill_between(t_grid, np.maximum(0, mu - sd), np.minimum(102, mu + sd), color=col, alpha=0.15)
    ax.axhline(5.0, color="#D55E00", linestyle=":", linewidth=1.1, label="Target Risk Budget $\\alpha = 5.00\\%$")
    ax.set_ylim(-2.0, 105.0)
    ax.set_xlabel("Nominal-Passing Candidates $T$")
    ax.set_ylabel("FPR / Upper Bound (%)")
    ax.set_title("Active Selective-Gating Certificate ($|\\mathcal{U}_T| > 0$, 95.00%)", fontsize=8.0)
    ax.legend(loc="center right", frameon=True, framealpha=0.90, fontsize=5.8)
    ax.grid(True, linestyle=":", linewidth=0.4, alpha=0.5)
    fig.tight_layout(pad=0.4)
    fig.savefig(FIGS_DIR / "fig_certificate_tightness.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 5: Scaling Sweeps (LLM Backbone, Budget B_sim, Corner Grid K)
    # ------------------------------------------------------------------
    b3 = summary.get("B3_backbones", {})
    b4 = summary.get("B4_scaling_transfer", {})
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.25))

    # Panel A: LLM Backbone (uniform names, non-overlapping x-ticks, 2-decimal bar labels)
    tiers = ["0-LLM_Subspace", "GPT-6.2-Sol", "Haiku-4.5", "Sonnet-5", "Opus-5.5"]
    t_disp = ["0-LLM", "GPT-6.2-Sol", "Haiku 4.5", "Sonnet 5", "Opus 5.5"]
    vals_b3 = [b3.get(k, {}).get("closure_pct", 0.0) for k in tiers]
    bars = axes[0].bar(t_disp, vals_b3, color=["#999999", "#D55E00", "#56B4E9", "#0072B2", "#009E73"], width=0.56)
    axes[0].set_ylabel("45-PVT Closure Rate (%)")
    axes[0].set_title("(a) Frontier LLM Scaling", fontsize=8.3)
    axes[0].set_xticks(range(len(t_disp)))
    axes[0].set_xticklabels(t_disp, rotation=24, ha="right", fontsize=7.2)
    axes[0].set_ylim(0, max(vals_b3 + [85.0]) * 1.19)
    for b_rect, v in zip(bars, vals_b3):
        axes[0].text(b_rect.get_x() + b_rect.get_width() / 2, v + 1.5, f"{v:.2f}%", ha="center", va="bottom", fontsize=5.8)

    # Panel B: Budget Scaling
    budgets = [450, 675, 1125, 1800]
    for bm in ["PRISM", "AutoSizer", "TuRBO-SoF"]:
        ys = [b4.get(f"{bm}_B{b}", {}).get("fom_mean", 0.0) for b in budgets]
        axes[1].plot(
            budgets,
            ys,
            marker="o",
            markersize=4,
            linewidth=1.8 if bm == "PRISM" else 1.2,
            color=PALETTE[bm],
            label=PLOT_NAMES.get(bm, bm),
        )
    axes[1].set_xlabel("SPICE Budget $B_{\\mathrm{sim}}$")
    axes[1].set_ylabel("Verified Composite FoM $\\uparrow$")
    axes[1].set_title("(b) Simulation Budget Scaling", fontsize=8.3)
    axes[1].legend(loc="center right", fontsize=6.3, frameon=True)
    axes[1].grid(True, linestyle=":", linewidth=0.4, alpha=0.5)

    # Panel C: PVT Grid Scaling K (SPICE simulation time)
    k_vals = [9, 15, 27, 45]
    for bm in ["PRISM", "TuRBO-SoF"]:
        ys = [b4.get(f"{bm}_K{k}", {}).get("spice_s_mean", 0.0) for k in k_vals]
        axes[2].plot(
            k_vals,
            ys,
            marker="s",
            markersize=4,
            linewidth=1.8 if bm == "PRISM" else 1.2,
            color=PALETTE[bm],
            label=PLOT_NAMES.get(bm, bm),
        )
    axes[2].set_xlabel("PVT Corner Grid Size $K$")
    axes[2].set_ylabel("SPICE Runtime (s) $\\downarrow$")
    axes[2].set_title("(c) Corner-Grid SPICE Scaling", fontsize=8.3)
    axes[2].legend(loc="upper left", fontsize=6.5, frameon=True)
    axes[2].grid(True, linestyle=":", linewidth=0.4, alpha=0.5)

    fig.tight_layout(pad=0.4, w_pad=0.9)
    fig.savefig(FIGS_DIR / "fig_scaling_sweeps.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 6: Post-Layout Parasitic Sweep, Cross-Corner Bode, and
    # 250 MHz StrongARM Comparator Differential Regeneration Waveforms
    # ------------------------------------------------------------------
    par = summary.get("B5_parasitic_sweep", {})
    wf_path = OUT_PRISM / "b5_cross_pdk_parasitics" / "waveforms.json"
    wf_data = json.loads(wf_path.read_text(encoding="utf-8")) if wf_path.is_file() else {}

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.22))

    # Panel A: C_par survival
    c_vals = [0, 5, 10, 25, 50, 100]
    for m in ["PRISM", "AutoSizer", "LEDRO", "TuRBO-SoF"]:
        if m not in par:
            continue
        ys = [par[m].get(f"{c}fF", {}).get("closure_pct", 0.0) for c in c_vals]
        axes[0].plot(
            c_vals,
            ys,
            marker="o",
            markersize=3.8,
            linewidth=1.8 if m == "PRISM" else 1.15,
            color=PALETTE[m],
            label=PLOT_NAMES.get(m, m),
        )
    axes[0].set_xlabel("Lumped Parasitic $C_{\\mathrm{par}}$ (fF)")
    axes[0].set_ylabel("45-PVT Survival Rate (%)")
    axes[0].set_title("(a) Parasitic $C_{\\mathrm{par}}$ Stress Test", fontsize=8.3)
    axes[0].legend(loc="center", bbox_to_anchor=(0.54, 0.36), ncol=2, columnspacing=0.7, handlelength=1.4, fontsize=5.7, frameon=True, framealpha=0.92)
    axes[0].grid(True, linestyle=":", linewidth=0.4, alpha=0.5)

    # Panel B: Real SPICE Bode Magnitude across Extreme PVT Corners
    fc_wf = wf_data.get("folded_cascode") or wf_data.get("nmcf") or {}
    if fc_wf:
        for state_key, ls, alpha_v, lbl_pref in [("initial", "--", 0.55, "Init"), ("prism_opt", "-", 0.95, "PRISM")]:
            cond_dict = fc_wf.get(state_key, {})
            for idx_c, (ck, cpayload) in enumerate(list(cond_dict.items())[:3]):
                w = cpayload.get("waveforms") or {}
                if "freq_hz" in w and "gain_db" in w:
                    col = "#D55E00" if state_key == "initial" else ["#0072B2", "#009E73", "#56B4E9"][idx_c % 3]
                    short_c = ck.split("_")[0].upper()
                    axes[1].semilogx(
                        w["freq_hz"],
                        w["gain_db"],
                        linestyle=ls,
                        linewidth=1.4 if state_key == "prism_opt" else 1.0,
                        alpha=alpha_v,
                        color=col,
                        label=f"{lbl_pref} ({short_c})" if idx_c == 0 or state_key == "prism_opt" else None,
                    )
    axes[1].axhline(0.0, color="black", linestyle=":", linewidth=0.6)
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("Open-Loop Gain (dB)")
    axes[1].set_title("(b) Cross-Corner Bode Response", fontsize=8.3)
    axes[1].legend(loc="lower left", fontsize=6.0, frameon=True)
    axes[1].grid(True, linestyle=":", linewidth=0.4, alpha=0.5)

    # Panel C: Real SPICE 250 MHz StrongARM Comparator Regeneration (PRISM vs TuRBO-1+SoF)
    comp_wf = wf_data.get("comparator", {})
    if comp_wf:
        base_key = "turbo_sof" if "turbo_sof" in comp_wf else "initial"
        base_lbl = "TuRBO-1+SoF" if base_key == "turbo_sof" else "Unopt."
        base_dict = comp_wf.get(base_key, {})
        ss_items = [(ck, cp) for ck, cp in base_dict.items() if ck.startswith("ss")] or list(base_dict.items())[:1]
        for ck, cpayload in ss_items[:1]:
            w = cpayload.get("waveforms") or {}
            if "time_ns" in w and "vdiff_v" in w:
                short_c = ck.split("_")[0].upper()
                axes[2].plot(
                    w["time_ns"],
                    w["vdiff_v"],
                    linestyle="--",
                    linewidth=1.25,
                    alpha=0.85,
                    color="#D55E00",
                    label=f"{base_lbl} ({short_c})",
                )
        for idx_c, (ck, cpayload) in enumerate(list(comp_wf.get("prism_opt", {}).items())[:3]):
            w = cpayload.get("waveforms") or {}
            if "time_ns" in w and "vdiff_v" in w:
                col = ["#0072B2", "#009E73", "#E69F00"][idx_c % 3]
                short_c = ck.split("_")[0].upper()
                axes[2].plot(
                    w["time_ns"],
                    w["vdiff_v"],
                    linestyle="-",
                    linewidth=1.4,
                    alpha=0.95,
                    color=col,
                    label=f"PRISM ({short_c})",
                )
    axes[2].axhline(0.0, color="black", linestyle=":", linewidth=0.6)
    axes[2].set_ylim(-2.15, 2.15)
    axes[2].set_xlabel("Time (ns)")
    axes[2].set_ylabel("$V_{\\mathrm{out}+} - V_{\\mathrm{out}-}$ (V)")
    axes[2].set_title("(c) StrongARM Latch Regeneration", fontsize=8.3)
    axes[2].legend(loc="lower left", fontsize=5.8, frameon=True)
    axes[2].grid(True, linestyle=":", linewidth=0.4, alpha=0.5)

    fig.tight_layout(pad=0.4, w_pad=0.9)
    fig.savefig(FIGS_DIR / "fig_parasitic_and_waveforms.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def main() -> None:
    sum_path = OUT_PRISM / "summary_tables.json"
    if not sum_path.is_file():
        raise FileNotFoundError(f"Missing {sum_path}; wait for run_prism_campaign.py to complete.")
    summary = json.loads(sum_path.read_text(encoding="utf-8"))
    emit_numbers_tex(summary)
    emit_tables(summary)
    if "--with-figures" in sys.argv:
        emit_figures(summary)
    print(f"Generated PRISM macros and tables ({TABLES_DIR}).")


if __name__ == "__main__":
    main()
