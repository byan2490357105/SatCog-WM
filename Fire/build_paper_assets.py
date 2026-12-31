"""One-Click Publication-Grade Figure (PNG+PDF) & LaTeX Booktabs Table Builder for SatFire-WM."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _apply_pub_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.linestyle": ":",
        "grid.alpha": 0.45,
        "savefig.dpi": 300,
    })


def _resolve_root(results_dir: Path) -> Path:
    if (results_dir / "kaggle" / "working" / "outputs_wildfirespreadts").is_dir():
        return results_dir / "kaggle" / "working"
    return results_dir


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _save_dual(fig: plt.Figure, out_stem: Path) -> None:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".png"), bbox_inches="tight", dpi=300)
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def build_fig1_and_tables(root: Path, fig_dir: Path, tab_dir: Path) -> Dict[str, Any]:
    wf = _load_json(root / "outputs_wildfirespreadts" / "benchmark_results.json")
    mp = _load_json(root / "outputs_matched_params" / "benchmark_results.json")
    onnx_rep = _load_json(root / "outputs_wildfirespreadts" / "onnx_quantization_report.json")
    if wf is None:
        return {}

    clear = wf["clear_sky_2021"]
    smoke = wf["heavy_smoke_35pct_2021"]
    blind2 = wf["blind_orbital_gap_2day_2021"]
    blind3 = wf["blind_orbital_gap_3day_2021"]
    wil = wf.get("wilcoxon_vs_satfire_full", {})
    strat = wf.get("stratified_generalization_2021", [])

    # Figure 1: 3-panel Benchmark + Stratified/Matched + Calibration
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6))
    names = [r["model"].replace(" (ICCV 21)", "").replace(" (CVPR 22)", "").replace("SatFire-WM ", "SatFire\n") for r in clear]
    x = np.arange(len(names))
    w = 0.25

    axes[0].bar(x - w, [r["burned_iou"] for r in clear], yerr=[r["burned_iou_std"] for r in clear], capsize=2, width=w, color="#0072B2", label="Clear Sky (0%)")
    axes[0].bar(x, [r["burned_iou"] for r in smoke], yerr=[r["burned_iou_std"] for r in smoke], capsize=2, width=w, color="#E69F00", label="Heavy Smoke (35%)")
    axes[0].bar(x + w, [r["burned_iou"] for r in blind2], yerr=[r["burned_iou_std"] for r in blind2], capsize=2, width=w, color="#009E73", label="2-Day Blind Gap")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=22, ha="right")
    axes[0].set_ylabel("Burned Area IoU")
    axes[0].set_title("(a) 2021 Held-Out Wildfires (3-Seed Mean±Std)")
    axes[0].legend(frameon=False)

    if strat:
        s_names = [r["model"].replace(" (ICCV 21)", "").replace(" (CVPR 22)", "").replace("SatFire-WM ", "SatFire\n") for r in strat]
        xs = np.arange(len(s_names))
        axes[1].bar(xs - w, [r["forest_smoke_iou"] for r in strat], width=w, color="#2B5C8F", label="Forest")
        axes[1].bar(xs, [r["shrub_smoke_iou"] for r in strat], width=w, color="#D55E00", label="Shrub/Savanna")
        axes[1].bar(xs + w, [r["megafire_smoke_iou"] for r in strat], width=w, color="#CC79A7", label="Top-20% Megafire")
        axes[1].set_xticks(xs)
        axes[1].set_xticklabels(s_names, rotation=22, ha="right")
        axes[1].set_ylabel("Heavy-Smoke Burned IoU")
        axes[1].set_title("(b) Cross-Biome & Extreme Megafire Generalization")
        axes[1].legend(frameon=False)
    elif mp:
        mp_sm = mp["heavy_smoke_35pct_2021"]
        mp_b2 = mp["blind_orbital_gap_2day_2021"]
        xm = np.arange(len(mp_sm))
        axes[1].bar(xm - 0.18, [r["burned_iou"] for r in mp_sm], width=0.35, color="#E69F00", label="Matched Smoke IoU")
        axes[1].bar(xm + 0.18, [r["burned_iou"] for r in mp_b2], width=0.35, color="#009E73", label="Matched 2-Day Blind IoU")
        axes[1].set_xticks(xm)
        axes[1].set_xticklabels(names, rotation=22, ha="right")
        axes[1].set_ylabel("Burned Area IoU (~1.26M Params)")
        axes[1].set_title("(b) Matched-Parameter Fair Comparison")
        axes[1].legend(frameon=False)

    axes[2].bar(x - 0.18, [r["burned_iou"] for r in blind3], yerr=[r["burned_iou_std"] for r in blind3], capsize=2, width=0.35, color="#56B4E9", label="3-Day Blind IoU")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(names, rotation=22, ha="right")
    axes[2].set_ylabel("3-Day Blind Burned IoU")
    axes[2].set_title("(c) 3-Day Orbital Gap Rollout Persistence")
    axes[2].legend(frameon=False)
    plt.tight_layout()
    _save_dual(fig, fig_dir / "fig1_wildfirespreadts_benchmark")

    # Table 1 LaTeX
    t1 = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Held-Out 2021 WildfireSpreadTS Benchmark (3-Seed Mean$\pm$Std) and Edge INT8 Retention.}",
        r"\label{tab:wfts_main}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Model & Params & Clear IoU & Heavy-Smoke IoU & Smoke F1 & 2-Day Blind IoU & 3-Day Blind IoU & Wilcoxon $p$ \\",
        r"\midrule",
    ]
    for rc, rs, rb2, rb3 in zip(clear, smoke, blind2, blind3):
        p_val = wil.get(rc["model"], {}).get("smoke_p", 1.0)
        t1.append(
            f"{rc['model']} & {rc['params']:,} & "
            f"{rc['burned_iou']:.4f}$\\pm${rc['burned_iou_std']:.4f} & "
            f"{rs['burned_iou']:.4f}$\\pm${rs['burned_iou_std']:.4f} & "
            f"{rs['active_f1']:.4f} & "
            f"{rb2['burned_iou']:.4f}$\\pm${rb2['burned_iou_std']:.4f} & "
            f"{rb3['burned_iou']:.4f}$\\pm${rb3['burned_iou_std']:.4f} & "
            f"{p_val:.2e} \\\\"
        )
    if onnx_rep:
        fp, i8 = onnx_rep["fp32"], onnx_rep["int8"]
        t1.extend([
            r"\midrule",
            f"SatFire-WM FP32 ONNX & {fp['size_mb']:.2f} MB & -- & {fp['heavy_smoke_iou']:.4f} & -- & AUPRC {fp['heavy_smoke_auprc']:.4f} & {fp['cpu_fps']:.1f} FPS & -- \\\\",
            f"\\textbf{{SatFire-WM INT8 ONNX}} & \\textbf{{{i8['size_mb']:.2f} MB}} & -- & \\textbf{{{i8['heavy_smoke_iou']:.4f}}} & -- & \\textbf{{AUPRC {i8['heavy_smoke_auprc']:.4f}}} & \\textbf{{{i8['cpu_fps']:.1f} FPS}} & $\\Delta$={onnx_rep['delta_iou']:+.4f} \\\\",
        ])
    t1.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])
    (tab_dir / "table1_wildfirespreadts.tex").write_text("\n".join(t1), encoding="utf-8")

    if mp:
        sf_params_m = mp["clear_sky_2021"][-1]["params"] / 1e6
        t2 = [
            r"\begin{table}[t]",
            r"\centering",
            f"\\caption{{Matched-Parameter ($\\sim${sf_params_m:.2f}M) Fair Comparison on Held-Out 2021 US Wildfires.}}",
            r"\label{tab:matched_params}",
            r"\resizebox{\linewidth}{!}{%",
            r"\begin{tabular}{lrrrrr}",
            r"\toprule",
            r"Model & Params & Clear IoU & Smoke IoU & 2-Day Blind & 3-Day Blind \\",
            r"\midrule",
        ]
        for rc, rs, rb2, rb3 in zip(mp["clear_sky_2021"], mp["heavy_smoke_35pct_2021"], mp["blind_orbital_gap_2day_2021"], mp["blind_orbital_gap_3day_2021"]):
            t2.append(
                f"{rc['model']} & {rc['params']:,} & {rc['burned_iou']:.4f} & {rs['burned_iou']:.4f} & {rb2['burned_iou']:.4f} & {rb3['burned_iou']:.4f} \\\\"
            )
        t2.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])
        (tab_dir / "table2_matched_params.tex").write_text("\n".join(t2), encoding="utf-8")

    return {"wf": wf, "mp": mp, "onnx": onnx_rep}


def build_fig2_and_table3(root: Path, fig_dir: Path, tab_dir: Path) -> Optional[Dict[str, Any]]:
    nc = _load_json(root / "outputs_neural_closed_loop" / "neural_closed_loop_report.json")
    if nc is None:
        return None
    ite = nc["ite_evaluation"]
    plac = nc.get("placebo_causality")
    ab = nc.get("monotonicity_ablation")
    cs = nc["closed_loop_summary"]

    n_panels = 3 if plac else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(5.5 * n_panels, 4.3))
    t_ite, p_ite = ite["true_ite_list"], ite["pred_ite_list"]
    axes[0].scatter(t_ite, p_ite, alpha=0.82, color="#009E73", edgecolor="#0F2942", s=42)
    lim = max(5.0, max(t_ite + p_ite, default=10.0) * 1.05)
    axes[0].plot([0, lim], [0, lim], "--", color="#64748B", lw=1.2)
    axes[0].set_xlabel("True Rothermel WUI Saved (%)")
    axes[0].set_ylabel("Predicted Neural ITE (%)")
    axes[0].set_title(f"(a) Multi-Domain ITE (r={ite['ite_pearson_r']:.3f}, Viol={ite['monotonicity_violation_pct']}%)")

    keys = ["baseline", "static_plan", "neural_closed_loop"]
    lbls = ["No Action", "Static 3-Crew", "SatFire-WM"]
    vals = [cs[k]["wui_mean"] for k in keys]
    errs = [cs[k]["wui_std"] for k in keys]
    axes[1].bar(lbls, vals, yerr=errs, capsize=4, color=["#94A3B8", "#0072B2", "#D55E00"], edgecolor="#1E293B")
    axes[1].set_ylim(50, 104)
    axes[1].set_ylabel("WUI Assets Protected (%)")
    axes[1].set_title("(b) 3-Seed Closed-Loop Suppression")

    if plac:
        axes[2].bar(
            ["Upwind Placebo", "Tactical Downwind"],
            [plac["placebo_ite_mean_pct"], plac["tactical_ite_mean_pct"]],
            color=["#94A3B8", "#009E73"],
            edgecolor="#1E293B",
        )
        axes[2].set_ylabel("Predicted WUI Saved ITE (%)")
        axes[2].set_title(f"(c) Causal Placebo Check ({plac['causal_specificity_ratio']}x)")

    plt.tight_layout()
    _save_dual(fig, fig_dir / "fig2_causal_ite_closed_loop")

    t3 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Multi-Domain Counterfactual ITE, Placebo Specificity, and Closed-Loop WUI Protection.}",
        r"\label{tab:causal_closed_loop}",
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Strategy / Variant & WUI Protected (\%) & Burned (km$^2$) & Duty Cycle \\",
        r"\midrule",
        f"No Intervention & {cs['baseline']['wui_mean']:.2f}$\\pm${cs['baseline']['wui_std']:.2f} & {cs['baseline']['burned_mean_km2']:.2f} & 0.0\\% \\\\",
        f"Static 3-Crew Plan & {cs['static_plan']['wui_mean']:.2f}$\\pm${cs['static_plan']['wui_std']:.2f} & {cs['static_plan']['burned_mean_km2']:.2f} & 0.0\\% \\\\",
        f"\\textbf{{SatFire-WM Closed-Loop}} & \\textbf{{{cs['neural_closed_loop']['wui_mean']:.2f}$\\pm${cs['neural_closed_loop']['wui_std']:.2f}}} & \\textbf{{{cs['neural_closed_loop']['burned_mean_km2']:.2f}}} & \\textbf{{{cs['neural_closed_loop']['duty_cycle_mean_pct']}\\%}} \\\\",
    ]
    if plac:
        t3.extend([
            r"\midrule",
            f"Causal Placebo (Upwind Fake Line) & \\multicolumn{{3}}{{r}}{{ITE = {plac['placebo_ite_mean_pct']}\\% vs Tactical {plac['tactical_ite_mean_pct']}\\% ({plac['causal_specificity_ratio']}$\\times$)}} \\\\",
        ])
    if ab and "no_mono_prior" in ab:
        nm, fp = ab["no_mono_prior"], ab["full_physics_v3"]
        t3.append(f"Monotonicity Prior Ablation & \\multicolumn{{3}}{{r}}{{Viol: {nm['monotonicity_violation_pct']}\\% $\\rightarrow$ {fp['monotonicity_violation_pct']}\\%, $r$: {nm['ite_pearson_r']} $\\rightarrow$ {fp['ite_pearson_r']}}} \\\\")
    t3.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (tab_dir / "table3_causal_placebo.tex").write_text("\n".join(t3), encoding="utf-8")
    return nc


def build_fig3_and_table4(root: Path, fig_dir: Path, tab_dir: Path) -> Optional[Dict[str, Any]]:
    ql = _load_json(root / "outputs_system2_qlora" / "qlora_system2_report.json")
    if ql is None:
        return None
    rows = ql["results"]
    pb = ql["physics_bounds"]

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.4))
    short = [
        r["mode"]
        .replace("Rule Argmin ", "Argmin\n")
        .replace("Qwen2.5 ", "Qwen2.5\n")
        .replace(" (Ours)", "")
        .replace(" + ", "\n+")
        for r in rows
    ]
    x = np.arange(len(rows))
    w = 0.34
    axes[0].bar(x - w / 2, [r["directive_compliance_pct"] for r in rows], width=w, color="#0072B2", label="Directive Compliance (%)")
    axes[0].bar(x + w / 2, [r["policy_agreement_pct"] for r in rows], width=w, color="#009E73", label="Policy Agreement (%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short, fontsize=7.8)
    axes[0].set_ylim(0, 114)
    axes[0].set_ylabel("Percentage (%)")
    axes[0].set_title("(a) Constraint-Aware Tactical Reasoning")
    axes[0].legend(frameon=False)

    b_labels = ["No Action"] + short + ["Oracle"]
    b_vals = [pb["no_intervention_burned_km2"]] + [r["mean_burned_area_km2"] for r in rows] + [pb["oracle_burned_km2"]]
    b_cols = ["#94A3B8", "#E69F00", "#D55E00", "#56B4E9", "#0072B2", "#009E73", "#0F766E", "#1E293B"][: len(b_labels)]
    axes[1].bar(range(len(b_labels)), b_vals, color=b_cols, edgecolor="#1E293B")
    axes[1].axhline(pb["oracle_burned_km2"], ls="--", color="#0F766E", lw=1.2, label=f"Oracle Bound ({pb['oracle_burned_km2']} km²)")
    axes[1].set_xticks(range(len(b_labels)))
    axes[1].set_xticklabels(b_labels, rotation=16, ha="right", fontsize=7.8)
    axes[1].set_ylabel("Effective Physical Burned Area (km²)")
    axes[1].set_title("(b) Physical Burned Area (Directive Violations Abort)")
    axes[1].legend(frameon=False)
    plt.tight_layout()
    _save_dual(fig, fig_dir / "fig3_system2_qlora")

    t4 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{System-2 Constraint-Aware Qwen2.5-1.5B Evaluation (No Argmin Shortcut).}",
        r"\label{tab:system2_qlora}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Method & Compliance & Agreement & Schema OK & Burned (km$^2$) & WUI (\%) \\",
        r"\midrule",
    ]
    for r in rows:
        t4.append(
            f"{r['mode']} & {r['directive_compliance_pct']}\\% & {r['policy_agreement_pct']}\\% & "
            f"{r['schema_ok_pct']}\\% & {r['mean_burned_area_km2']:.2f} & {r['mean_wui_protected_pct']:.2f}\\% \\\\"
        )
    t4.extend([
        r"\midrule",
        f"Constrained Oracle Bound & 100.0\\% & 100.0\\% & -- & {pb['oracle_burned_km2']:.2f} & {pb['oracle_wui_pct']:.2f}\\% \\\\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ])
    (tab_dir / "table4_system2_qlora.tex").write_text("\n".join(t4), encoding="utf-8")
    return ql


def build_fig4_and_table5(root: Path, fig_dir: Path, tab_dir: Path, edge_prof: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    cr = _load_json(root / "outputs_cross_dataset" / "cross_dataset_closed_loop_report.json")
    if cr is None:
        return None
    cases = cr["cases"]
    show_cases = cases[:9] if len(cases) <= 10 else [c for c in cases if c["source"] != "WildfireSpreadTS_2021"] + cases[:6]
    names = [c["case_id"].replace("WFTS2021_fire_", "WF21_").replace("OOD_", "") for c in show_cases]
    x = np.arange(len(show_cases))
    has_zs = "zeroshot_burned_km2" in show_cases[0]["stage4_fire_suppression"]

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.5))
    w = 0.21 if has_zs else 0.26
    axes[0].bar(x - 1.5 * w if has_zs else x - w, [c["stage4_fire_suppression"]["baseline_burned_km2"] for c in show_cases], width=w, color="#94A3B8", label="No Intervention")
    axes[0].bar(x - 0.5 * w if has_zs else x, [c["stage4_fire_suppression"]["static_burned_km2"] for c in show_cases], width=w, color="#0072B2", label="Static 2-Crew")
    if has_zs:
        axes[0].bar(x + 0.5 * w, [c["stage4_fire_suppression"]["zeroshot_burned_km2"] for c in show_cases], width=w, color="#E69F00", label="Zero-Shot LLM")
    axes[0].bar(x + (1.5 * w if has_zs else w), [c["stage4_fire_suppression"]["satfire_burned_km2"] for c in show_cases], width=w, color="#009E73", label="SatFire-WM")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=24, ha="right", fontsize=7.8)
    axes[0].set_ylabel("Burned Area (km²)")
    axes[0].set_title(f"(a) Cross-Dataset Suppression ({cr['suppression_verified_count']}/{cr['num_cases']} Verified)")
    axes[0].legend(frameon=False)

    axes[1].bar(x - w / 2, [c["stage4_fire_suppression"]["baseline_wui_pct"] for c in show_cases], width=w, color="#94A3B8", label="No Intervention")
    axes[1].bar(x + w / 2, [c["stage4_fire_suppression"]["satfire_wui_pct"] for c in show_cases], width=w, color="#009E73", label="SatFire-WM")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=24, ha="right", fontsize=7.8)
    axes[1].set_ylim(0, 108)
    axes[1].set_ylabel("WUI Protected (%)")
    axes[1].set_title("(b) Unseen 2021 & OOD WUI Asset Protection")
    axes[1].legend(frameon=False)
    plt.tight_layout()
    _save_dual(fig, fig_dir / "fig4_cross_dataset_4stage")

    t5 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Cross-Dataset 4-Stage Closed-Loop Summary and On-Board SWaP-C Ledger.}",
        r"\label{tab:cross_swapc}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Method / Regime & Mean Burned (km$^2$) & Mean WUI (\%) & Duty Cycle & Downlink \\",
        r"\midrule",
    ]
    fw = cr.get("four_way_summary")
    if fw:
        zs_duty = fw.get("zeroshot_llm", {}).get("duty_cycle_pct", cr["swap_c_ledger"]["system2_duty_cycle_pct"])
        zs_bytes = fw.get("zeroshot_llm", {}).get("mean_packet_bytes", "~300")
        zs_bytes_str = f"{zs_bytes:.1f} B" if isinstance(zs_bytes, (int, float)) else f"{zs_bytes} B"
        sf_fw = fw.get("satfire_v4") or fw.get("satfire_v3")
        t5.extend([
            f"No Intervention & {fw['no_action']['mean_burned_km2']:.2f} & {fw['no_action']['mean_wui_pct']:.2f}\\% & 0.0\\% & 0 B \\\\",
            f"Static 2-Crew & {fw['static_2crew']['mean_burned_km2']:.2f} & {fw['static_2crew']['mean_wui_pct']:.2f}\\% & 0.0\\% & 0 B \\\\",
            f"Zero-Shot LLM & {fw['zeroshot_llm']['mean_burned_km2']:.2f} & {fw['zeroshot_llm']['mean_wui_pct']:.2f}\\% & {zs_duty}\\% & {zs_bytes_str} \\\\",
            f"\\textbf{{SatFire-WM}} & \\textbf{{{sf_fw['mean_burned_km2']:.2f}}} & \\textbf{{{sf_fw['mean_wui_pct']:.2f}\\%}} & \\textbf{{{cr['swap_c_ledger']['system2_duty_cycle_pct']}\\%}} & \\textbf{{{cr['mean_packet_bytes']} B}} \\\\",
        ])
    else:
        b_mean = np.mean([c["stage4_fire_suppression"]["baseline_burned_km2"] for c in cases])
        s_mean = np.mean([c["stage4_fire_suppression"]["satfire_burned_km2"] for c in cases])
        t5.extend([
            f"No Intervention & {b_mean:.2f} & {cr['mean_baseline_wui_pct']:.2f}\\% & 0.0\\% & 0 B \\\\",
            f"\\textbf{{SatFire-WM}} & \\textbf{{{s_mean:.2f}}} & \\textbf{{{cr['mean_satfire_wui_pct']:.2f}\\%}} & -- & \\textbf{{{cr['mean_packet_bytes']} B}} \\\\",
        ])
    if edge_prof and "swapc_ledger" in edge_prof:
        t5.append(r"\midrule")
        for row in edge_prof["swapc_ledger"]:
            t5.append(
                f"{row['architecture']} & BW Cut {row['bandwidth_cut_pct']}\\% & {row['wui_protected_pct']}\\% & {row['system2_duty_pct']}\\% & {row['downlink_72frames_kb']} KB \\\\"
            )
    t5.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])
    (tab_dir / "table5_cross_dataset_swapc.tex").write_text("\n".join(t5), encoding="utf-8")
    return cr


def build_fig5(root: Path, fig_dir: Path) -> Optional[Dict[str, Any]]:
    ps = _load_json(root / "outputs_pareto_stress" / "pareto_and_stress_report.json")
    if ps is None:
        return None
    pareto = ps["pareto_sweep"]
    stress = ps["stress_tests"]
    has_shift = "wind_shift" in stress

    fig, axes = plt.subplots(1, 3 if has_shift else 2, figsize=(15.6 if has_shift else 11.8, 4.4))
    duties = [p["duty_cycle_pct"] for p in pareto]
    wuis = [p["wui_mean_pct"] for p in pareto]
    axes[0].plot(duties, wuis, "-o", color="#009E73", lw=2.0, markersize=6)
    cands_op = [p for p in pareto if 1.0 <= p["delta"] <= 1.5]
    knee = max(cands_op, key=lambda p: (p["wui_mean_pct"], -p["duty_cycle_pct"])) if cands_op else pareto[len(pareto) // 2]
    axes[0].scatter([knee["duty_cycle_pct"]], [knee["wui_mean_pct"]], s=130, color="#D55E00", zorder=5, label=f"Operating Point ({knee['label']})")
    axes[0].set_xlabel("System-2 Duty Cycle (%)")
    axes[0].set_ylabel("WUI Assets Protected (%)")
    axes[0].set_title("(a) Event-Driven Pareto Frontier")
    axes[0].set_xlim(-6, 108)
    axes[0].set_ylim(min(wuis) - 4.0, 103)
    axes[0].legend(frameon=False)

    if has_shift:
        ws = stress["wind_shift"]
        xw = [r["wind_shift_deg"] for r in ws]
        axes[1].plot(xw, [r["satfire_wui_pct"] for r in ws], "-s", color="#009E73", lw=2.0, label="SatFire-WM v3 (Replan)")
        axes[1].plot(xw, [r["noreplan_wui_pct"] for r in ws], "-d", color="#E69F00", lw=1.8, label="SatFire (No Replan)")
        axes[1].plot(xw, [r["static_wui_pct"] for r in ws], "--^", color="#0072B2", lw=1.8, label="Static 3-Crew")
        axes[1].plot(xw, [r["baseline_wui_pct"] for r in ws], ":o", color="#94A3B8", lw=1.8, label="No Intervention")
        axes[1].set_xlabel("Mid-Episode Wind Shift (°)")
        axes[1].set_ylabel("WUI Assets Protected (%)")
        axes[1].set_title("(b) Dynamic Wind-Shift Robustness")
        axes[1].set_ylim(45, 104)
        axes[1].legend(frameon=False)
        ax_blk = axes[2]
    else:
        ax_blk = axes[1]

    sm = stress["smoke_blackout"]
    xb = [r["blackout_pct"] for r in sm]
    ax_blk.plot(xb, [r["satfire_wui_pct"] for r in sm], "-s", color="#009E73", lw=2.0, label="SatFire-WM")
    ax_blk.plot(xb, [r["static_wui_pct"] for r in sm], "--^", color="#0072B2", lw=1.8, label="Static 3-Crew")
    ax_blk.plot(xb, [r["baseline_wui_pct"] for r in sm], ":o", color="#94A3B8", lw=1.8, label="No Intervention")
    ax_blk.set_xlabel("GOES Sensor Blackout Rate (%)")
    ax_blk.set_ylabel("WUI Assets Protected (%)")
    ax_blk.set_title("(c) Adversarial Smoke Blackout Stress" if has_shift else "(b) Adversarial Sensor Blackout")
    ax_blk.set_ylim(45, 104)
    ax_blk.legend(frameon=False)

    plt.tight_layout()
    _save_dual(fig, fig_dir / "fig5_pareto_stress_swapc")
    return ps


def _bootstrap_ci(vals: List[float], n_boot: int = 2000, seed: int = 42) -> Tuple[float, float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    mean_v = float(arr.mean())
    if len(arr) < 2:
        return mean_v, mean_v, mean_v
    rng = np.random.default_rng(seed)
    boots = [float(arr[rng.integers(0, len(arr), size=len(arr))].mean()) for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return mean_v, float(lo), float(hi)


def _paired_wilcoxon(a: List[float], b: List[float]) -> float:
    try:
        from scipy.stats import wilcoxon

        aa, bb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        if np.allclose(aa, bb):
            return 1.0
        _, p = wilcoxon(aa, bb, zero_method="wilcox")
        return float(p)
    except Exception:
        return 1.0


def write_audit_md(
    out_dir: Path,
    d1: Dict[str, Any],
    d2: Optional[Dict[str, Any]],
    d3: Optional[Dict[str, Any]],
    d4: Optional[Dict[str, Any]],
    d5: Optional[Dict[str, Any]],
    edge_prof: Optional[Dict[str, Any]],
) -> None:
    lines = [
        "# SatFire-WM Paper Metrics & Failure-Mode Audit",
        "",
        "## 1. Automated Asset Manifest",
        "- Figures (`figures/`): `fig1_wildfirespreadts_benchmark`, `fig2_causal_ite_closed_loop`, `fig3_system2_qlora`, `fig4_cross_dataset_4stage`, `fig5_pareto_stress_swapc` (all exported in 300 DPI `.png` + vector `.pdf`).",
        "- LaTeX Tables (`tables/`): `table1_wildfirespreadts.tex` .. `table5_cross_dataset_swapc.tex`.",
    ]
    if d4:
        cases = d4["cases"]
        b_base = [c["stage4_fire_suppression"]["baseline_burned_km2"] for c in cases]
        b_stat = [c["stage4_fire_suppression"]["static_burned_km2"] for c in cases]
        b_sat = [c["stage4_fire_suppression"]["satfire_burned_km2"] for c in cases]
        w_base = [c["stage4_fire_suppression"]["baseline_wui_pct"] for c in cases]
        w_sat = [c["stage4_fire_suppression"]["satfire_wui_pct"] for c in cases]
        p_burn_base = _paired_wilcoxon(b_base, b_sat)
        p_burn_stat = _paired_wilcoxon(b_stat, b_sat)
        p_wui_base = _paired_wilcoxon(w_base, w_sat)
        cut_m, cut_lo, cut_hi = _bootstrap_ci([c["stage4_fire_suppression"]["burned_area_reduction_vs_base_pct"] for c in cases])
        lines.extend([
            "",
            "## 2. Paired Significance & 95% Bootstrap CIs (Unseen Cross-Dataset Closed-Loop)",
            f"- **Burned-Area Reduction vs No-Action ({len(cases)} terrains)**: mean = `{cut_m:.1f}%` (95% CI `[{cut_lo:.1f}%, {cut_hi:.1f}%]`), Wilcoxon `p = {p_burn_base:.2e}` (vs Static 2-Crew: `p = {p_burn_stat:.2e}`).",
            f"- **WUI Protection vs No-Action**: `{np.mean(w_base):.2f}% -> {np.mean(w_sat):.2f}%`, Wilcoxon `p = {p_wui_base:.2e}`.",
        ])
        fm1_cases = [c for c in cases if c["fuel_code"] == "FM1"]
        if fm1_cases:
            mean_fm1_cut = float(np.mean([c["stage4_fire_suppression"]["burned_area_reduction_vs_base_pct"] for c in fm1_cases]))
            lines.extend([
                "",
                "## 3. Physical Failure-Mode Diagnosis (Honest Boundary Analysis)",
                f"- **Fast-Spreading Grass Regime (`FM1`, {len(fm1_cases)} cases)**: mean burned-area reduction is `{mean_fm1_cut:.1f}%`, substantially tighter than chaparral/timber regimes (`SH7`/`TU5`), because wind-driven dry short-grass head ROS approaches the bulldozer crew's physical line-construction speed ceiling (`2.8 cells/step`).",
            ])
    if d3 and "results" in d3:
        zs_row = next((r for r in d3["results"] if "Zero-Shot" in r["mode"]), None)
        ql_row = next((r for r in d3["results"] if "QLoRA" in r["mode"]), None)
        if zs_row and ql_row:
            n_t = int(ql_row["num_scenarios"])
            k_zs = int(round(zs_row["policy_agreement_pct"] / 100.0 * n_t))
            k_ql = int(round(ql_row["policy_agreement_pct"] / 100.0 * n_t))
            lines.extend([
                "",
                "## 4. System-2 QLoRA-SimPO Paired Agreement Audit",
                f"- **Held-Out Fires (`n={n_t}`)**: Policy Agreement improved from `{k_zs}/{n_t} ({zs_row['policy_agreement_pct']}%)` (Zero-Shot) to `{k_ql}/{n_t} ({ql_row['policy_agreement_pct']}%)` (QLoRA-SimPO); burned area `{zs_row['mean_burned_area_km2']:.2f} -> {ql_row['mean_burned_area_km2']:.2f} km^2`.",
            ])
    if edge_prof and "hardware_profiles" in edge_prof:
        int8_1 = next((r for r in edge_prof["hardware_profiles"] if r["precision"] == "INT8" and r["threads"] == 1), None)
        int8_4 = next((r for r in edge_prof["hardware_profiles"] if r["precision"] == "INT8" and r["threads"] == 4), None)
        if int8_1 and int8_4:
            lines.extend([
                "",
                "## 5. Live Edge ONNX Profiling",
                f"- **INT8 ONNX (`{int8_1['size_mb']:.2f} MB`)**: 1-Thread P50=`{int8_1['p50_ms']:.2f} ms` (P95=`{int8_1['p95_ms']:.2f} ms`, `{int8_1['fps']:.1f} FPS`); 4-Thread P50=`{int8_4['p50_ms']:.2f} ms` (P95=`{int8_4['p95_ms']:.2f} ms`, `{int8_4['fps']:.1f} FPS`, 5-candidate×8-step counterfactual planning = `{int8_4['rollout_5cand_8step_ms']:.1f} ms`).",
            ])
    (out_dir / "paper_metrics_audit.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="Build unified publication figures and LaTeX tables")
    p.add_argument("--results-dir", type=str, required=True)
    p.add_argument("--edge-profile", type=str, default="")
    p.add_argument("--out-dir", type=str, default="")
    args = p.parse_args()

    _apply_pub_style()
    res_dir = Path(args.results_dir)
    root = _resolve_root(res_dir)
    out_dir = Path(args.out_dir) if args.out_dir else (res_dir / "_paper_assets")
    fig_dir = out_dir / "figures"
    tab_dir = out_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    edge_prof = _load_json(Path(args.edge_profile)) if args.edge_profile else None
    d1 = build_fig1_and_tables(root, fig_dir, tab_dir)
    d2 = build_fig2_and_table3(root, fig_dir, tab_dir)
    d3 = build_fig3_and_table4(root, fig_dir, tab_dir)
    d4 = build_fig4_and_table5(root, fig_dir, tab_dir, edge_prof)
    d5 = build_fig5(root, fig_dir)
    write_audit_md(out_dir, d1, d2, d3, d4, d5, edge_prof)
    print(f"Built publication assets in: {out_dir}")


if __name__ == "__main__":
    main()
