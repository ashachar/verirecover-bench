#!/usr/bin/env python3
"""
Programmatic Single-Source-of-Truth Artifact Generator for VeriRecover-Bench Manuscript.
Reads EXCLUSIVELY from `outputs/confirmatory_results.json` and writes:
  1. latex/macros_auto.tex                  (all numeric macros cited in prose; zero manual drift)
  2. latex/tables/tab_all_cells.tex         (all 30 cells)
  3. latex/tables/tab_laundering.tex        (laundering contrast on D + Tier A/B + BigCodeBench k=1,2,3)
  4. latex/tables/tab_main_half5050.tex     (frozen half5050 14-baseline vs adaptive controllers)
  5. latex/tables/tab_cv5_healthy4.tex      (per-suite, Healthy-4, Tier A/B breakdown)
  6. latex/tables/tab_eb_certificates.tex   (single-model |M|=1 EB activation curve on real collapsed cell vs 29 cells)
  7. latex/tables/tab_loco_audit.tex        (complete 30-cell transparent LOCO audit)
  8. latex/tables/tab_compute_tokens.tex    (dual compute C_G, C_V, C_Tot, tokens, latency)
  9. latex/figures/fig1..fig6.{pdf,png}     (6 publication-grade 300-DPI vector PDF + PNG figures, Type-42 fonts)
"""
import argparse
from decimal import Decimal, ROUND_HALF_UP
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

PAL = {
    "navy": "#1F4E79",
    "vermilion": "#D55E00",
    "teal": "#009E73",
    "amber": "#E69F00",
    "plum": "#CC79A7",
    "sky": "#56B4E9",
    "slate": "#555555",
    "light": "#BBBBBB",
}

SUITE_LABELS = {
    "lcb_code": "LiveCodeBench v6",
    "bcb_code": "BigCodeBench",
    "pddl_explicit": "Planetarium Exp.",
    "math_xfam": "Math (AIME+Omni)",
    "pddl_abstract": "Planetarium Abst.",
}

SUITE_SHORT = {
    "lcb_code": "LCB-v6",
    "bcb_code": "BCB",
    "pddl_explicit": "PDDL-Exp",
    "math_xfam": "Math-xFam",
    "pddl_abstract": "PDDL-Abst",
}

MODEL_SHORT = {
    "qwen2.5-7b-instruct": "Qwen2.5-7B (A)",
    "phi-4-mini-instruct": "Phi-4-Mini (A)",
    "claude-haiku-4-5": "Claude-Haiku-4.5 (B)",
    "claude-sonnet-4-6": "Claude-Sonnet-4.6 (B)",
    "gemini-3.1-flash-lite": "Gemini-3.1-FL (B)",
    "gemini-2.5-flash": "Gemini-2.5-Flash (B)",
}


def fmt_s(v, dec=4):
    if v is None:
        return "--"
    return f"{v:+.{dec}f}"


def fmt_u(v, dec=4):
    if v is None:
        return "--"
    return f"{v:.{dec}f}"


def fmt_pct(v, dec=1):
    if v is None:
        return "--"
    return f"{100.0 * v:.{dec}f}\\%"


def fmt_p(p):
    if p < 0.0005:
        return "$<0.001$"
    return f"{p:.4f}"


def fmt_p_math(p):
    if p < 0.0005:
        return "< 0.001"
    return f"= {p:.4f}"


def tex_escape(s):
    return s.replace("_", "\\_").replace("->", "$\\to$")


def write_macros(d: dict, out_path: Path, main_tex_path: Path | None = None, extra_tex_paths: list[Path] | None = None):
    used = None
    scan_paths = [p for p in ([main_tex_path] + (extra_tex_paths or [])) if p is not None and p.exists()]
    if scan_paths:
        used = set()
        for sp in scan_paths:
            used.update(re.findall(r"\\([A-Za-z]+)", sp.read_text(encoding="utf-8")))
    lines = ["% AUTO-GENERATED FROM outputs/confirmatory_results.json (used macros only) - DO NOT EDIT MANUALLY!"]
    macro_count = 0
    def add(name, val):
        nonlocal macro_count
        if used is None or name in used:
            if macro_count > 0 and macro_count % 15 == 0:
                lines.append("")
            lines.append(f"\\newcommand{{\\{name}}}{{{val}}}")
            macro_count += 1

    integ = d["integrity"]
    add("VrTotalInst", f"{integ['n_instances']:,}")
    add("VrUniqueProbs", f"{integ['n_unique_problems']:,}")
    add("VrTierAInst", f"{integ['tier_a_instances']:,}")
    add("VrTierBInst", f"{integ['tier_b_instances']:,}")

    lc = d["laundering_contrast_on_D"]
    for key, pref in [
        ("bcb_code", "Bcb"),
        ("lcb_code", "Lcb"),
        ("math_xfam", "Math"),
        ("math_aime_2024_2025", "Aime"),
        ("math_omni_math", "Omni"),
        ("pddl_explicit", "PddlExp"),
        ("pddl_abstract", "PddlAbst"),
        ("pddl_stratified", "PddlStrat"),
        ("ALL_CODE_LCB_BCB", "AllCode"),
        ("Healthy_4", "HealthyFour"),
        ("Tier_A_OpenWeight", "TierA"),
        ("Tier_B_ClosedAPI", "TierB"),
        ("Tier_B_pddl_abstract", "TierBPddlAbst"),
        ("Tier_B_lcb_code", "TierBLcb"),
        ("Tier_B_bcb_code", "TierBBcb"),
        ("Clean_Cells_Pooled", "CleanPooled"),
        ("Clean_Cells_Tier_B", "CleanTierB"),
        ("Clean_Matched_Tier_B", "CleanMatchedTierB"),
        ("Code_Only_Tier_B", "CodeOnlyTierB"),
        ("Code_Only_Tier_A", "CodeOnlyTierA"),
        ("Clean_Cells_Tier_A", "CleanTierA"),
        ("ALL_SUITES", "AllSuites"),
    ]:
        if key not in lc:
            continue
        r = lc[key]
        add(f"Lnd{pref}ND", str(r["n_D"]))
        add(f"Lnd{pref}Cl", str(r["n_clusters"]))
        add(f"Lnd{pref}Rep", f"{100*r['L_REP']:.2f}\\%")
        add(f"Lnd{pref}Red", f"{100*r['L_RED']:.2f}\\%")
        add(f"Lnd{pref}Rv", f"{100*r['L_RV']:.2f}\\%")
        add(f"Lnd{pref}DiffPP", f"{100*r['mean_diff']:+.2f}~pp")
        add(f"Lnd{pref}Ratio", f"{(r['L_REP']/r['L_RED']):.2f}$\\times$" if r["L_RED"] > 1e-9 else "$\\infty$")
        add(f"Lnd{pref}P", fmt_p_math(r["p_perm_cluster"]))
        if "fdr_rep_on_D" in r and r["fdr_rep_on_D"] is not None:
            add(f"Lnd{pref}FdrRep", f"{100*r['fdr_rep_on_D']:.1f}\\%")
            add(f"Lnd{pref}FdrRed", f"{100*r['fdr_red_on_D']:.1f}\\%")
            add(f"Lnd{pref}FdrRv", f"{100*r['fdr_rv_on_D']:.1f}\\%")
            add(f"Lnd{pref}FdrDiffPP", f"{100*r['fdr_diff']:+.1f}~pp")
        if r.get("p_REP_on_D") is not None:
            add(f"Lnd{pref}PRep", f"{100*r['p_REP_on_D']:.1f}\\%")
            add(f"Lnd{pref}PRed", f"{100*r['p_RED_on_D']:.1f}\\%")
        if r.get("implied_lambda_star") is not None:
            add(f"Lnd{pref}LamStar", f"{r['implied_lambda_star']:.2f}")

    for k, kw in ((1, "One"), (2, "Two"), (3, "Three")):
        b = d["bcb_visible_test_ablation"][f"k={k}"]
        add(f"BcbK{kw}Prec", f"{100*b['verifier_precision']:.1f}\\%")
        add(f"BcbK{kw}Rep", f"{100*b['L_REP_under_vk']:.2f}\\%")
        add(f"BcbK{kw}Red", f"{100*b['L_RED_under_vk']:.2f}\\%")
        add(f"BcbK{kw}DiffPP", f"{100*b['mean_diff']:+.2f}~pp")
        add(f"BcbK{kw}P", fmt_p_math(b["p_perm_cluster"]))

    hz = d["competing_risks_hazards"]["ALL_SUITES"]
    n_rej_total = hz["n_rej"]
    n_d_all = lc["ALL_SUITES"]["n_D"]
    add("HzNRej", f"{n_rej_total:,}")
    add("HzNDAll", f"{n_d_all:,}")
    add("HzNRAll", f"{n_rej_total - n_d_all:,}")
    for arm in ("REP", "RV", "RED"):
        h = hz[arm]
        add(f"Hz{arm}AOne", f"{h['a1']:.4f}")
        add(f"Hz{arm}BOne", f"{h['b1']:.4f}")
        add(f"Hz{arm}ATwo", f"{h['a2']:.4f}")
        add(f"Hz{arm}BTwo", f"{h['b2']:.4f}")
        add(f"Hz{arm}NTwo", str(h["n_r2"]))

    for mode, mtag in (("half5050", "Half"), ("cv5", "Cv")):
        for lam_s, ltag in (("0.0", "LamZero"), ("0.5", "LamHalf"), ("1.0", "LamOne"), ("2.0", "LamTwo")):
            e = d["controller_evaluations"][mode][lam_s]
            for cname, ctag in [
                ("CAL-SWITCH-ZeroTgt", "Zt"),
                ("CAL-SWITCH-ZeroTgt+EB", "ZtEb"),
                ("CAL-SWITCH-ZeroTgt+Bet", "ZtBet"),
                ("CAL-SWITCH-Shrink", "Sh"),
                ("CAL-SWITCH-Shrink-Z2", "ShZtwo"),
                ("CAL-SWITCH-LODO", "Lodo"),
                ("ABSTAIN-Gate-EB", "AbstEb"),
                ("ABSTAIN-Gate-EB-Simul", "AbstSim"),
                ("ABSTAIN-Gate-EmpBern-Simul30", "AbstEbSim"),
                ("ABSTAIN-Gate-EB-Cell", "AbstCell"),
                ("ABSTAIN-Gate-Bet-Simul30", "AbstBetSim"),
                ("CAL-SWITCH-EB", "FullEb"),
                ("CAL-SWITCH-EB-Exact26", "ExactEb"),
                ("CAL-SWITCH-EB-Tight", "TightEb"),
                ("CAL-SWITCH-Bet-Z2", "BetZtwo"),
                ("CAL-SWITCH-Bet-Simul30", "BetSim"),
                ("CAL-SWITCH-Bet-REP2-Z2", "BetRepZtwo"),
                ("CAL-SWITCH-Bet-REP2-Simul30", "BetRepSim"),
                ("SPLIT-Bet+REP-OSG-Simul30", "SplitBetOsgSim"),
                ("SPLIT-Bet+REP-REP2-Simul30", "SplitBetRepSim"),
                ("SPLIT-EB+REP-Cell", "SplitRepCell"),
            ]:
                if cname not in e["controllers"]:
                    continue
                c = e["controllers"][cname]
                add(f"{mtag}{ltag}{ctag}U", fmt_s(c["utility"]))
                add(f"{mtag}{ltag}{ctag}Acc", fmt_u(c["acc_shipped"]))
                add(f"{mtag}{ltag}{ctag}Wr", fmt_u(c["wrong_shipped"]))
                add(f"{mtag}{ltag}{ctag}CTot", f"{c['c_total']:.3f}")
                add(f"{mtag}{ltag}{ctag}Tok", f"{c['mean_tokens']:,.0f}")
            for pol, ptag in [
                ("OS-Ship", "OsShip"), ("OS-Gate", "OsGate"), ("SR-Ship", "SrShip"), ("SR-Gate", "SrGate"),
                ("REP-1", "RepOne"), ("REP-2", "RepTwo"), ("RV-2", "RvTwo"), ("RED-1", "RedOne"),
                ("RED-2", "RedTwo"), ("RED-3", "RedThree"), ("REP->RED", "RepRed"),
                ("ARR-FixedPoint", "Arr"), ("SPLIT-EB", "SplitEb"), ("ABSTAIN", "Abstain"),
            ]:
                b = e["baselines"][pol]
                add(f"{mtag}{ltag}{ptag}U", fmt_s(b["utility"]))
                add(f"{mtag}{ltag}{ptag}CTot", f"{b['c_total']:.3f}")

            best_b_name, best_b_val = max(((k, v["utility"]) for k, v in e["baselines"].items()), key=lambda x: x[1])
            add(f"{mtag}{ltag}BestBaseName", tex_escape(best_b_name))
            add(f"{mtag}{ltag}BestBaseU", fmt_s(best_b_val))

            for cname, ctag in (("CAL-SWITCH-ZeroTgt", "Zt"), ("CAL-SWITCH-Shrink", "Sh")):
                cc = e["controllers"][cname]["comparisons"]
                w14 = sum(1 for cv in cc.values() if cv["mean_diff"] > 0 and "p_holm_per_lam" in cv and cv["p_holm_per_lam"] < 0.05)
                w56 = sum(1 for cv in cc.values() if cv["mean_diff"] > 0 and "p_holm_global56" in cv and cv["p_holm_global56"] < 0.05)
                add(f"{mtag}{ltag}{ctag}WinsLam", str(w14))
                add(f"{mtag}{ltag}{ctag}WinsG", str(w56))
                add(f"{mtag}{ltag}{ctag}VsBestDiff", fmt_s(cc[best_b_name]["mean_diff"]))
                add(f"{mtag}{ltag}{ctag}VsBestPh", fmt_p_math(cc[best_b_name]["p_holm_per_lam"]))
                add(f"{mtag}{ltag}{ctag}VsBestPg", fmt_p_math(cc[best_b_name]["p_holm_global56"]))
                add(f"{mtag}{ltag}{ctag}VsSplitDiff", fmt_s(cc["SPLIT-EB"]["mean_diff"]))
                add(f"{mtag}{ltag}{ctag}VsSplitPh", fmt_p_math(cc["SPLIT-EB"]["p_holm_per_lam"]))
                add(f"{mtag}{ltag}{ctag}VsArrDiff", fmt_s(cc["ARR-FixedPoint"]["mean_diff"]))
                add(f"{mtag}{ltag}{ctag}VsArrPh", fmt_p_math(cc["ARR-FixedPoint"]["p_holm_per_lam"]))
                add(f"{mtag}{ltag}{ctag}VsRedThreeDiff", fmt_s(cc["RED-3"]["mean_diff"]))
                add(f"{mtag}{ltag}{ctag}VsRedThreePh", fmt_p_math(cc["RED-3"]["p_holm_per_lam"]))
                if "SPLIT-EB+REP" in cc:
                    add(f"{mtag}{ltag}{ctag}VsSplitRepDiff", fmt_s(cc["SPLIT-EB+REP"]["mean_diff"]))
                    add(f"{mtag}{ltag}{ctag}VsSplitRepP", fmt_p_math(cc["SPLIT-EB+REP"]["p_perm_cluster"]))
                if "SPLIT-EB+REP-Cell" in cc:
                    add(f"{mtag}{ltag}{ctag}VsSplitRepCellDiff", fmt_s(cc["SPLIT-EB+REP-Cell"]["mean_diff"]))
                    add(f"{mtag}{ltag}{ctag}VsSplitRepCellP", fmt_p_math(cc["SPLIT-EB+REP-Cell"]["p_perm_cluster"]))
                if "REP-2" in cc:
                    add(f"{mtag}{ltag}{ctag}VsRepTwoDiff", fmt_s(cc["REP-2"]["mean_diff"]))
                    add(f"{mtag}{ltag}{ctag}VsRepTwoP", fmt_p_math(cc["REP-2"]["p_perm_cluster"]))
                    add(f"{mtag}{ltag}{ctag}VsRepTwoPg", fmt_p_math(cc["REP-2"]["p_holm_global56"]))
            for cname, ctag in (
                ("CAL-SWITCH-Bet-Z2", "BetZtwo"),
                ("CAL-SWITCH-Bet-Simul30", "BetSim"),
                ("CAL-SWITCH-Bet-REP2-Z2", "BetRepZtwo"),
                ("CAL-SWITCH-Bet-REP2-Simul30", "BetRepSim"),
                ("SPLIT-Bet+REP-OSG-Simul30", "SplitBetOsgSim"),
                ("SPLIT-Bet+REP-REP2-Simul30", "SplitBetRepSim"),
                ("SPLIT-EB+REP-Cell", "SplitRepCell"),
                ("CAL-SWITCH-Shrink-Z2", "ShZtwo"),
            ):
                if cname not in e["controllers"]:
                    continue
                cc = e["controllers"][cname]["comparisons"]
                if "OS-Gate" in cc:
                    add(f"{mtag}{ltag}{ctag}VsOsgDiff", fmt_s(cc["OS-Gate"]["mean_diff"]))
                    add(f"{mtag}{ltag}{ctag}VsOsgP", fmt_p_math(cc["OS-Gate"]["p_perm_cluster"]))
                    add(f"{mtag}{ltag}{ctag}VsOsgPg", fmt_p_math(cc["OS-Gate"]["p_holm_global56"]))
                if "REP-2" in cc:
                    add(f"{mtag}{ltag}{ctag}VsRepTwoDiff", fmt_s(cc["REP-2"]["mean_diff"]))
                    add(f"{mtag}{ltag}{ctag}VsRepTwoP", fmt_p_math(cc["REP-2"]["p_perm_cluster"]))
                    add(f"{mtag}{ltag}{ctag}VsRepTwoPg", fmt_p_math(cc["REP-2"]["p_holm_global56"]))
            if "posthoc_baselines" in e and "SPLIT-EB+REP" in e["posthoc_baselines"]:
                sp_rep = e["posthoc_baselines"]["SPLIT-EB+REP"]
                add(f"{mtag}{ltag}SplitEbRepU", fmt_s(sp_rep["utility"]))
                add(f"{mtag}{ltag}SplitEbRepCTot", f"{sp_rep['c_total']:.3f}")
            if mode == "half5050" and "clean_cells_posthoc" in e:
                cc_ph = e["clean_cells_posthoc"]
                add(f"Clean{mtag}{ltag}ShU", fmt_s(cc_ph["CAL-SWITCH-Shrink"]))
                add(f"Clean{mtag}{ltag}BetZtwoU", fmt_s(cc_ph["CAL-SWITCH-Bet-Z2"]))
                add(f"Clean{mtag}{ltag}ZtEbU", fmt_s(cc_ph["CAL-SWITCH-ZeroTgt+EB"]))
                add(f"Clean{mtag}{ltag}SplitRepU", fmt_s(cc_ph["SPLIT-EB+REP"]))
                add(f"Clean{mtag}{ltag}SplitRepCellU", fmt_s(cc_ph["SPLIT-EB+REP-Cell"]))
                add(f"Clean{mtag}{ltag}RepTwoU", fmt_s(cc_ph["REP-2"]))

            h4 = d["healthy4_excl_pddl_abstract"][mode][lam_s]
            add(f"{mtag}{ltag}HFourZtU", fmt_s(h4["controllers"]["CAL-SWITCH-ZeroTgt"]["utility"]))
            add(f"{mtag}{ltag}HFourShU", fmt_s(h4["controllers"]["CAL-SWITCH-Shrink"]["utility"]))
            add(f"{mtag}{ltag}HFourSplitU", fmt_s(h4["baselines"]["SPLIT-EB"]))
            add(f"{mtag}{ltag}HFourRedTwoU", fmt_s(h4["baselines"]["RED-2"]))
            add(f"{mtag}{ltag}HFourRedThreeU", fmt_s(h4["baselines"]["RED-3"]))
            add(f"{mtag}{ltag}HFourRepTwoU", fmt_s(h4["baselines"]["REP-2"]))
            add(f"{mtag}{ltag}HFourRepRedU", fmt_s(h4["baselines"]["REP->RED"]))
            best_h4_nm, best_h4_v = max(h4["baselines"].items(), key=lambda x: x[1])
            add(f"{mtag}{ltag}HFourBestBaseName", tex_escape(best_h4_nm))
            add(f"{mtag}{ltag}HFourBestBaseU", fmt_s(best_h4_v))

    # Realized single-cell ABSTAIN-Gate-EB on collapsed cell qwen2.5-7b-instruct | math_xfam
    c2 = d["abstain_gate_eb_half5050_cal_decisions"]["2.0"]["cell::qwen2.5-7b-instruct|math_xfam"]
    add("AbstCellQwenCalMuTwo", fmt_s(c2["mean_D_ab"], 3))
    add("AbstCellQwenLcbTwo", fmt_s(c2["lcb_single_cell"], 3))
    eb2_50 = d["eb_activation_curve_single_model"]["2.0"]["50"]["abstain_eb_1_collapsed"]
    eb1_100 = d["eb_activation_curve_single_model"]["1.0"]["100"]["abstain_eb_1_collapsed"]
    add("EbTwoFiftySw", f"{100*eb2_50['switch_rate']:.1f}\\%")
    add("EbTwoFiftyGain", fmt_s(eb2_50["gain_over_OS_Gate"], 3))
    add("EbOneHundredSw", f"{100*eb1_100['switch_rate']:.1f}\\%")
    add("EbOneHundredGain", fmt_s(eb1_100["gain_over_OS_Gate"], 3))
    for ls_b, ltag_b in (("1.0", "One"), ("2.0", "Two")):
        for kk_b, ktag_b in (("50", "Fifty"), ("100", "Hundred")):
            bz1 = d["eb_activation_curve_single_model"][ls_b][kk_b]["bet_z2_1_collapsed"]
            bz30 = d["eb_activation_curve_single_model"][ls_b][kk_b]["bet_z2_30_collapsed"]
            ab30 = d["eb_activation_curve_single_model"][ls_b][kk_b]["abstain_bet_30_collapsed"]
            add(f"Bet{ltag_b}{ktag_b}Sw", f"{100*bz1['switch_rate']:.1f}\\%")
            add(f"Bet{ltag_b}{ktag_b}Gain", fmt_s(bz1["gain_over_OS_Gate"], 3))
            add(f"Bet{ltag_b}{ktag_b}Fire", f"{100*bz1['trial_activation_rate']:.1f}\\%")
            add(f"BetSim{ltag_b}{ktag_b}Sw", f"{100*bz30['switch_rate']:.1f}\\%")
            add(f"BetSim{ltag_b}{ktag_b}Gain", fmt_s(bz30["gain_over_OS_Gate"], 3))
            add(f"BetSim{ltag_b}{ktag_b}Fire", f"{100*bz30['trial_activation_rate']:.1f}\\%")
            add(f"AbstBetSim{ltag_b}{ktag_b}Gain", fmt_s(ab30["gain_over_OS_Gate"], 3))

    for task_k, ttag in [
        ("REP2_vs_SRShip_lam0", "RepSrZero"),
        ("REP2_vs_RED2_lam0", "RepRedZero"),
        ("REP2_vs_RED2_lam1", "RepRedOne"),
    ]:
        lk = d["loco_prediction_transparent_30cells"][task_k]
        for mk, mtag in [("P_decomp", "Dec"), ("P_diag_eb", "Diag"), ("R1_model_pool", "Rone"), ("R2_twoway_ols", "Rtwo"), ("R3_global_mean", "Rthree")]:
            add(f"Loco{ttag}{mtag}Mae", fmt_u(lk["mae"][mk]))
            add(f"Loco{ttag}{mtag}Sign", fmt_u(lk["sign_acc"][mk], 2))

    mv = d["math_xfam_verifier_transfer_ablation"]
    for lam_s, ltag in (("1.0", "One"), ("2.0", "Two")):
        add(f"MathVer{ltag}AllOther", fmt_s(mv[lam_s]["all6_other5_models"]))
        add(f"MathVer{ltag}TbSame", fmt_s(mv[lam_s]["tierB4_same_verifier_partner_only"]))
        add(f"MathVer{ltag}TbCross", fmt_s(mv[lam_s]["tierB4_cross_verifier_only"]))
        add(f"MathVer{ltag}TbAll", fmt_s(mv[lam_s]["tierB4_other5_models"]))
        add(f"MathVer{ltag}TbRedTwo", fmt_s(mv[lam_s]["tierB4_RED2"]))
        add(f"MathVer{ltag}TbOsGate", fmt_s(mv[lam_s]["tierB4_OS_Gate"]))

    mpa = d.get("math_parse_error_audit")
    if mpa:
        add("MathParseErrCount", str(mpa["parse_error_count"]))
        add("MathEvalSteps", f"{mpa['total_evaluated_steps']:,}")
        add("MathParseErrStepPct", f"{100*mpa['parse_error_rate_steps']:.2f}\\%")
        add("MathVerifierCalls", f"{mpa['total_verifier_llm_calls']:,}")
        add("MathParseErrCallPct", f"{100*mpa['parse_error_rate_calls']:.2f}\\%")
        sk_steps = mpa.get("skipped_prefilter_steps", mpa["total_evaluated_steps"] - mpa["total_verifier_llm_calls"])
        sk_rate = mpa.get("skipped_prefilter_rate", sk_steps / max(mpa["total_evaluated_steps"], 1))
        add("MathSkippedSteps", f"{sk_steps:,}")
        add("MathSkippedPct", f"{100*sk_rate:.1f}\\%")

    zab = d.get("z_granularity_ablation", {})
    if zab:
        for mode, mtag in (("half5050", "Half"), ("cv5", "Cv")):
            for lam_s, ltag in (("1.0", "One"), ("2.0", "Two")):
                for cname, ctag in (("CAL-SWITCH-Shrink", "Sh"), ("CAL-SWITCH-ZeroTgt", "Zt"), ("CAL-SWITCH-LODO", "Lodo")):
                    z = zab[mode][lam_s][cname]
                    add(f"Zab{mtag}{ltag}{ctag}Five", fmt_s(z["u_z5"]))
                    add(f"Zab{mtag}{ltag}{ctag}Two", fmt_s(z["u_z2"]))
                    add(f"Zab{mtag}{ltag}{ctag}DiffPP", f"{100*z['mean_diff']:+.2f}~pp")
                    add(f"Zab{mtag}{ltag}{ctag}P", fmt_p_math(z["p_perm_cluster"]))

    ci_d = d.get("code_only_interaction")
    if ci_d:
        add("CodeInterPP", f"{100*ci_d['code_only_tierB_minus_tierA_interaction']:+.2f}~pp")
        add("CodeInterCILo", f"{100*ci_d['ci95_cluster'][0]:+.2f}")
        add("CodeInterCIHi", f"{100*ci_d['ci95_cluster'][1]:+.2f}")
        add("CodeInterP", fmt_p_math(ci_d["p_perm_cluster"]))
        add("CodeInterNClust", str(ci_d["n_code_clusters"]))

    c21 = d.get("cor21_nonstationary_count")
    if c21:
        add("CorTwoOneZeroN", str(c21["0.0"]["n_cells_strictly_dominant"]))
        add("CorTwoOneOneN", str(c21["1.0"]["n_cells_strictly_dominant"]))
        add("CorTwoOneTwoN", str(c21["2.0"]["n_cells_strictly_dominant"]))

    mfc = d.get("math_fail_closed_counterfactual")
    if mfc:
        fb = mfc["fallback_counts"]
        add("FbCountQwenOs", str(fb["qwen2.5-7b-instruct"]["os_fb"]))
        add("FbCountPhiOs", str(fb["phi-4-mini-instruct"]["os_fb"]))
        add("FbCountHaikuOs", str(fb["claude-haiku-4-5"]["os_fb"]))
        add("FbCountSonnetOs", str(fb["claude-sonnet-4-6"]["os_fb"]))
        add("FbCountGemFlOs", str(fb["gemini-3.1-flash-lite"]["os_fb"]))
        add("FbCountGemTwoOs", str(fb["gemini-2.5-flash"]["os_fb"]))
        add("FbCountQwenRep", str(fb["qwen2.5-7b-instruct"]["rep_fb"]))
        add("FbCountQwenRepSteps", str(fb["qwen2.5-7b-instruct"]["rep_steps"]))
        add("FbCountQwenRed", str(fb["qwen2.5-7b-instruct"]["red_fb"]))
        add("FbCountQwenRedSteps", str(fb["qwen2.5-7b-instruct"]["red_steps"]))
        for ls_fc, ltag_fc in (("0.0", "LamZero"), ("0.5", "LamHalf"), ("1.0", "LamOne"), ("2.0", "LamTwo")):
            fv = mfc["half5050_fail_closed"][ls_fc]
            add(f"FcHalf{ltag_fc}OsGate", fmt_s(fv["OS-Gate"]))
            add(f"FcHalf{ltag_fc}RepTwo", fmt_s(fv["REP-2"]))
            add(f"FcHalf{ltag_fc}SplitRepCell", fmt_s(fv["SPLIT-EB+REP-Cell"]))
            add(f"FcHalf{ltag_fc}BetZtwo", fmt_s(fv["CAL-SWITCH-Bet-Z2"]))
            add(f"FcHalf{ltag_fc}BetSim", fmt_s(fv["CAL-SWITCH-Bet-Simul30"]))
            add(f"FcHalf{ltag_fc}AbstBetSim", fmt_s(fv["ABSTAIN-Gate-Bet-Simul30"]))
            add(f"FcHalf{ltag_fc}ShrinkZtwo", fmt_s(fv["CAL-SWITCH-Shrink-Z2"]))
            add(f"FcHalf{ltag_fc}Shrink", fmt_s(fv["CAL-SWITCH-Shrink"]))

    fua = d.get("followup_audits", {})
    cb = fua.get("causal_bcb_k_study")
    if cb:
        add("CausalBcbNRec", str(cb["n_records"]))
        for k_s, ktag in (("k=1", "One"), ("k=3", "Three")):
            bk = cb["by_k"][k_s]
            add(f"CausalBcbK{ktag}ND", str(bk["n_D"]))
            add(f"CausalBcbK{ktag}Prec", f"{100*bk['verifier_precision']:.1f}\\%")
            add(f"CausalBcbK{ktag}Rep", f"{100*bk['L_REP']:.2f}\\%")
            add(f"CausalBcbK{ktag}Red", f"{100*bk['L_RED']:.2f}\\%")
            add(f"CausalBcbK{ktag}DiffPP", f"{100*bk['mean_diff']:+.2f}~pp")
        for tk, ttag in (("B_ClosedAPI_k=1", "TierBKOne"), ("B_ClosedAPI_k=3", "TierBKThree"), ("A_OpenWeight_k=1", "TierAKOne"), ("A_OpenWeight_k=3", "TierAKThree")):
            tv = cb["by_tier_k"][tk]
            add(f"CausalBcb{ttag}ND", str(tv["n_D"]))
            add(f"CausalBcb{ttag}Rep", f"{100*tv['L_REP']:.2f}\\%")
            add(f"CausalBcb{ttag}Red", f"{100*tv['L_RED']:.2f}\\%")
    ma = fua.get("math_audit_part_a", {}).get("tier_a_clean_parser_fail_closed", {})
    if ma and "qwen2.5-7b-instruct" in ma:
        mq = ma["qwen2.5-7b-instruct"]
        add("MathAuditQwenParseFailPct", f"{100*mq['parse_fail_rate']:.1f}\\%")
        add("MathAuditQwenPrec", f"{100*mq['verifier_precision']:.1f}\\%")
        add("MathAuditQwenOsOne", fmt_s(mq["os_gate_u_lam1"], 3))
        add("MathAuditQwenOsTwo", fmt_s(mq["os_gate_u_lam2"], 3))
    mb = fua.get("math_audit_part_b", {}).get("gem25_math_effmax_8192", {})
    if mb:
        add("MathAuditGemBoxed", str(mb["n_boxed"]))
        add("MathAuditGemIncPct", f"{100*mb['incomplete_rate']:.0f}\\%")
        add("MathAuditGemAccPct", f"{100*mb['y_gold_rate']:.0f}\\%")
        add("MathAuditGemTok", f"{mb['mean_completion_tokens']:,.0f}")

    cnb = d.get("cv5_nadeau_bengio", {})
    if cnb:
        pair_tags = {
            "Shrink_vs_REP2": "ShVsRepTwo",
            "ShrinkZ2_vs_REP2": "ShZtwoVsRepTwo",
            "SplitRepCell_vs_REP2": "SplitRepCellVsRepTwo",
            "Shrink_vs_SplitRepCell": "ShVsSplitRepCell",
            "Shrink_vs_ShrinkZ2": "ShVsShZtwo",
            "ZeroTgt_vs_ZeroTgtZ2": "ZtVsZtZtwo",
            "LODO_vs_LODOZ2": "LodoVsLodoZtwo",
            "BetRep2Z2_vs_REP2": "BetRepZtwoVsRepTwo",
            "SplitBetRep2S30_vs_REP2": "SplitBetRepSimVsRepTwo",
            "BetRep2S30_vs_REP2": "BetRepSimVsRepTwo",
            "BetOsgS30_vs_OSG": "BetSimVsOsg",
            "BetOsgZ2_vs_OSG": "BetZtwoVsOsg",
        }
        for ls_nb, ltag_nb in (("0.0", "LamZero"), ("0.5", "LamHalf"), ("1.0", "LamOne"), ("2.0", "LamTwo")):
            for pk, ptag in pair_tags.items():
                if pk in cnb.get(ls_nb, {}):
                    pv = cnb[ls_nb][pk]
                    add(f"CvNb{ltag_nb}{ptag}Diff", fmt_s(pv["pooled_diff"]))
                    add(f"CvNb{ltag_nb}{ptag}T", f"{pv['t_nb']:+.3f}")
                    add(f"CvNb{ltag_nb}{ptag}P", fmt_p_math(pv["p_nb"]))
                    add(f"CvNb{ltag_nb}{ptag}PRaw", f"{pv['p_nb']:.4f}")
                    add(f"CvNb{ltag_nb}{ptag}PosFolds", str(pv["n_pos_folds"]))

    v11_cl = d.get("v11_clean_laundering_sensitivity", {})
    for key_lbl, mpref in (("Clean_26_excl_TierA_PDDL", "CleanTwoSix"), ("NonFloor_23_excl_7_zero", "NonFloorTwoThree")):
        if key_lbl in v11_cl:
            r = v11_cl[key_lbl]
            add(f"{mpref}ND", str(r["n_D"]))
            add(f"{mpref}Rep", f"{100*r['L_REP']:.2f}\\%")
            add(f"{mpref}Red", f"{100*r['L_RED']:.2f}\\%")
            add(f"{mpref}DiffPP", f"{100*r['mean_diff']:+.2f}~pp")
            add(f"{mpref}P", fmt_p_math(r["p_perm_cluster"]))

    tb_eval = d.get("tier_a_vs_tier_b_evaluations", {})
    nf_eval = d.get("nonfloor23_controller_evaluations", {})
    slice_ctrls = (
        ("CAL-SWITCH-Shrink", "Sh"),
        ("CAL-SWITCH-Shrink-Z2", "ShZtwo"),
        ("SPLIT-EB+REP-Cell", "SplitRepCell"),
        ("REP-2", "RepTwo"),
        ("CAL-SWITCH-Bet-REP2-Z2", "BetRepZtwo"),
    )
    for mode_s, mtag_s in (("half5050", "Half"), ("cv5", "Cv")):
        for ls_s, ltag_s in (("1.0", "One"), ("2.0", "Two")):
            tb_row = tb_eval.get(mode_s, {}).get(ls_s, {}).get("Tier_B_ClosedAPI", {})
            for ck, ctag in slice_ctrls:
                if ck in tb_row:
                    add(f"Tb{mtag_s}{ltag_s}{ctag}U", fmt_s(tb_row[ck]))
            nf_row = nf_eval.get(mode_s, {}).get(ls_s, {})
            for ck, ctag in slice_ctrls:
                if ck in nf_row:
                    add(f"Nf{mtag_s}{ltag_s}{ctag}U", fmt_s(nf_row[ck]))

    out_path.write_text("\n".join(lines) + "\n")


def write_tables(d: dict, tab_dir: Path):
    tab_dir.mkdir(parents=True, exist_ok=True)

    # 1. Laundering Table
    lc = d["laundering_contrast_on_D"]
    rows_l = [
        ("bcb_code", "BigCodeBench ($k=2$ visible tests)"),
        ("lcb_code", "LiveCodeBench v6 (natural public I/O)"),
        ("math_xfam", "Olympiad Math (all 100, cross-vendor)"),
        ("math_aime_2024_2025", "\\quad \\emph{-- AIME 2024/2025 subset (60 tasks)}"),
        ("math_omni_math", "\\quad \\emph{-- Omni-MATH subset (40 tasks)}"),
        ("pddl_explicit", "Planetarium Explicit-Init (20--30 obj.)"),
        ("pddl_abstract", "Planetarium Abstract-Init (14--28 obj.)"),
        ("pddl_stratified", "\\textbf{Pooled PDDL (Explicit + Abstract)}"),
        ("ALL_CODE_LCB_BCB", "\\textbf{Pooled Code (BCB + LCB)}"),
        ("Code_Only_Tier_B", "\\quad \\emph{-- Code-Only Tier B APIs (BCB + LCB)}"),
        ("Code_Only_Tier_A", "\\quad \\emph{-- Code-Only Tier A Local (BCB + LCB)}"),
        ("Tier_B_ClosedAPI", "\\textbf{Tier B APIs (Claude + Gemini)}"),
        ("Tier_B_pddl_abstract", "\\quad \\emph{-- Tier B on Planetarium Abstract-Init}"),
        ("Clean_Matched_Tier_B", "\\quad \\emph{-- Clean-Matched Tier B}"),
        ("Tier_A_OpenWeight", "\\textbf{Tier A Local (Qwen2.5-7B + Phi-4-Mini)}"),
        ("Clean_Cells_Tier_A", "\\quad \\emph{-- Clean Tier A (Code + Math)}"),
        ("Healthy_4", "\\textbf{Healthy-4 (excl.\\ PDDL-Abst)}"),
        ("Clean_Cells_Pooled", "\\quad \\emph{-- Clean-Cells Pooled (25 cells)}"),
        ("ALL_SUITES", "\\textbf{All 5 Suites Pooled (6 Models)}"),
    ]
    t = [
        "{\\setlength{\\tabcolsep}{2.0pt}",
        "\\begin{tabular}{@{}lrrrrrrrrr@{}}",
        "\\toprule",
        "Suite / Slice & $n_D$ & Cl. & $L_{\\text{REP}|D}$ & $L_{\\text{RED}|D}$ & $L_{\\text{RV}|D}$ & Diff [95\\% CI] & $p$ & FDR$_{\\text{REP}}$ & FDR$_{\\text{RED}}$ \\\\",
        "\\midrule",
    ]
    for key, lbl in rows_l:
        if key not in lc:
            continue
        r = lc[key]
        if key == "pddl_stratified":
            t.append("\\midrule")
        ci = f"[{100*r['ci95_cluster'][0]:+.1f},{100*r['ci95_cluster'][1]:+.1f}]"
        frep = fmt_pct(r["fdr_rep_on_D"], 1) if r.get("fdr_rep_on_D") is not None else "--"
        fred = fmt_pct(r["fdr_red_on_D"], 1) if r.get("fdr_red_on_D") is not None else "--"
        t.append(
            f"{lbl} & {r['n_D']} & {r['n_clusters']} & {fmt_pct(r['L_REP'], 1)} & {fmt_pct(r['L_RED'], 1)} & "
            f"{fmt_pct(r['L_RV'], 1)} & {100*r['mean_diff']:+.1f}\\,pp {ci} & {fmt_p(r['p_perm_cluster'])} & {frep} & {fred} \\\\"
        )
    t += [
        "\\midrule",
        "\\multicolumn{10}{@{}l}{\\emph{Controlled BigCodeBench Visible-Test Strength Ablation (matched $D_{k=2}$ trajectories under $v_{k\\in\\{1,2,3\\}}$):}} \\\\",
    ]
    for k in (1, 2, 3):
        b = d["bcb_visible_test_ablation"][f"k={k}"]
        ci = f"[{100*b['ci95_cluster'][0]:+.1f},{100*b['ci95_cluster'][1]:+.1f}]"
        t.append(
            f"\\quad BigCodeBench $k={k}$ (prec.\\ {fmt_pct(b['verifier_precision'], 1)}) & {b['matched_D2_n']} & {b['n_clusters']} & "
            f"{fmt_pct(b['L_REP_under_vk'], 1)} & {fmt_pct(b['L_RED_under_vk'], 1)} & -- & "
            f"{100*b['mean_diff']:+.1f}\\,pp {ci} & {fmt_p(b['p_perm_cluster'])} & -- & -- \\\\"
        )
    t += ["\\bottomrule", "\\end{tabular}}"]
    (tab_dir / "tab_laundering.tex").write_text("\n".join(t) + "\n")

    # 2. Main Frozen half5050 & Full cv5 Evaluation Tables (landscape 595pt)
    def _write_split_eval_table(mode_key: str, out_file: Path):
        h_ev = d["controller_evaluations"][mode_key]
        tt = [
            "{\\fontsize{6.4}{7.7}\\selectfont\\setlength{\\tabcolsep}{2.1pt}",
            "\\begin{tabular}{@{}lrrrrrr@{}}",
            "\\toprule",
            "Policy / Controller & $\\lambda{=}0$($C$) & $\\lambda{=}.5$($C$) & $\\lambda{=}1$($C$) & $\\lambda{=}2$($C$) & Sh$-$Row($\\lambda{=}1$) & Sh$-$Row($\\lambda{=}2$) \\\\",
            "\\midrule",
            "\\multicolumn{7}{@{}l}{\\emph{Adaptive controllers (right two columns report unadjusted $p_{\\mathrm{perm}}$ vs.\\ \\texttt{Shrink}):}} \\\\",
        ]
        ctrl_rows = [
            ("CAL-SWITCH-Shrink", "\\textbf{CAL-SWITCH-Shrink}($Z_5$)"),
            ("CAL-SWITCH-Shrink-Z2", "\\textbf{CAL-SWITCH-Shrink}($Z_2$)"),
            ("CAL-SWITCH-Bet-Z2", "\\textbf{CAL-SWITCH-Bet}(OSG,$Z_2$)"),
            ("CAL-SWITCH-Bet-Simul30", "CAL-SWITCH-Bet(OSG,S30)"),
            ("CAL-SWITCH-Bet-REP2-Z2", "\\textbf{CAL-SWITCH-Bet}(REP2,$Z_2$)"),
            ("CAL-SWITCH-Bet-REP2-Simul30", "CAL-SWITCH-Bet(REP2,S30)"),
            ("SPLIT-Bet+REP-OSG-Simul30", "SPLIT-Bet+REP(OSG,S30)"),
            ("SPLIT-Bet+REP-REP2-Simul30", "SPLIT-Bet+REP(REP2,S30)"),
            ("CAL-SWITCH-ZeroTgt+Bet", "ZeroTgt+Bet"),
            ("CAL-SWITCH-ZeroTgt+EB", "ZeroTgt+EmpBern"),
            ("CAL-SWITCH-ZeroTgt", "CAL-SWITCH-ZeroTgt"),
            ("ABSTAIN-Gate-Bet-Simul30", "Abst-Bet(S30)"),
            ("ABSTAIN-Gate-EmpBern-Simul30", "Abst-EmpBern(S30)"),
            ("ABSTAIN-Gate-EB-Cell", "Abst-EmpBern($M_1$)"),
            ("CAL-SWITCH-EB-Tight", "CAL-SWITCH-EmpBern($Z_2$)"),
            ("CAL-SWITCH-EB", "CAL-SWITCH-EmpBern(40)"),
            ("CAL-SWITCH-LODO", "CAL-SWITCH-LODO"),
        ]
        for cn, lbl in ctrl_rows:
            if cn not in h_ev["1.0"]["controllers"]:
                continue
            vals = [f"{fmt_s(h_ev[ls]['controllers'][cn]['utility'], 2)}\\,({h_ev[ls]['controllers'][cn]['c_total']:.1f})" for ls in ("0.0", "0.5", "1.0", "2.0")]
            if cn == "CAL-SWITCH-Shrink":
                c1 = "\\emph{Reference}"
                c2 = "\\emph{Reference}"
            elif cn in h_ev["1.0"]["controllers"]["CAL-SWITCH-Shrink"]["comparisons"]:
                d1 = h_ev["1.0"]["controllers"]["CAL-SWITCH-Shrink"]["comparisons"][cn]
                d2 = h_ev["2.0"]["controllers"]["CAL-SWITCH-Shrink"]["comparisons"][cn]
                c1 = f"{fmt_s(d1['mean_diff'], 2)}\\,[{d1['ci95_cluster'][0]:+.2f},{d1['ci95_cluster'][1]:+.2f}]\\,({fmt_p(d1['p_perm_cluster']).replace(' ', '')})"
                c2 = f"{fmt_s(d2['mean_diff'], 2)}\\,[{d2['ci95_cluster'][0]:+.2f},{d2['ci95_cluster'][1]:+.2f}]\\,({fmt_p(d2['p_perm_cluster']).replace(' ', '')})"
            else:
                c1 = "--"
                c2 = "--"
            tt.append(f"{lbl} & {' & '.join(vals)} & {c1} & {c2} \\\\")
        tt.append("\\midrule")
        tt.append("\\multicolumn{7}{@{}l}{\\emph{Pre-specified 14 baselines (right two columns report Holm-56 adjusted $p_{G56}^{\\dagger}$, floor $0.00056$):}} \\\\")
        base_order = [
            "OS-Ship", "OS-Gate", "SR-Ship", "SR-Gate",
            "REP-1", "REP-2", "RV-2", "RED-1", "RED-2", "RED-3",
            "REP->RED", "ARR-FixedPoint", "SPLIT-EB", "ABSTAIN",
        ]
        for pol in base_order:
            vals = [f"{fmt_s(h_ev[ls]['baselines'][pol]['utility'], 2)}\\,({h_ev[ls]['baselines'][pol]['c_total']:.1f})" for ls in ("0.0", "0.5", "1.0", "2.0")]
            c1 = h_ev["1.0"]["controllers"]["CAL-SWITCH-Shrink"]["comparisons"][pol]
            c2 = h_ev["2.0"]["controllers"]["CAL-SWITCH-Shrink"]["comparisons"][pol]
            ci1 = f"[{c1['ci95_cluster'][0]:+.2f},{c1['ci95_cluster'][1]:+.2f}]"
            ci2 = f"[{c2['ci95_cluster'][0]:+.2f},{c2['ci95_cluster'][1]:+.2f}]"
            s1 = f"{fmt_s(c1['mean_diff'], 2)}\\,{ci1}\\,({fmt_p(c1['p_holm_global56']).replace(' ', '')}$^{{\\dagger}}$)"
            s2 = f"{fmt_s(c2['mean_diff'], 2)}\\,{ci2}\\,({fmt_p(c2['p_holm_global56']).replace(' ', '')}$^{{\\dagger}}$)"
            disp_pol = "SPLIT-EmpBayes" if pol == "SPLIT-EB" else pol
            tt.append(f"\\texttt{{{tex_escape(disp_pol)}}} & {' & '.join(vals)} & {s1} & {s2} \\\\")
        has_cell = "SPLIT-EB+REP-Cell" in h_ev["1.0"]["controllers"]
        has_pool = "posthoc_baselines" in h_ev["1.0"] and "SPLIT-EB+REP" in h_ev["1.0"]["posthoc_baselines"]
        if has_cell or has_pool:
            tt += [
                "\\midrule",
                "\\multicolumn{7}{@{}l}{\\emph{Compact $|\\mathcal{Z}|=1$ \\texttt{SPLIT+REP} comparators (unadjusted $p_{\\text{perm}}$ vs.\\ \\texttt{Shrink}):}} \\\\",
            ]
        if has_cell:
            vals_sp = [f"{fmt_s(h_ev[ls]['controllers']['SPLIT-EB+REP-Cell']['utility'], 2)}\\,({h_ev[ls]['controllers']['SPLIT-EB+REP-Cell']['c_total']:.1f})" for ls in ("0.0", "0.5", "1.0", "2.0")]
            cr1 = h_ev["1.0"]["controllers"]["CAL-SWITCH-Shrink"]["comparisons"]["SPLIT-EB+REP-Cell"]
            cr2 = h_ev["2.0"]["controllers"]["CAL-SWITCH-Shrink"]["comparisons"]["SPLIT-EB+REP-Cell"]
            sr1 = f"{fmt_s(cr1['mean_diff'], 2)}\\,[{cr1['ci95_cluster'][0]:+.2f},{cr1['ci95_cluster'][1]:+.2f}]\\,({fmt_p(cr1['p_perm_cluster']).replace(' ', '')})"
            sr2 = f"{fmt_s(cr2['mean_diff'], 2)}\\,[{cr2['ci95_cluster'][0]:+.2f},{cr2['ci95_cluster'][1]:+.2f}]\\,({fmt_p(cr2['p_perm_cluster']).replace(' ', '')})"
            tt.append(f"\\texttt{{SPLIT-EmpB.+REP}}($Z_1$ cell) & {' & '.join(vals_sp)} & {sr1} & {sr2} \\\\")
        if has_pool:
            vals_sp = [f"{fmt_s(h_ev[ls]['posthoc_baselines']['SPLIT-EB+REP']['utility'], 2)}\\,({h_ev[ls]['posthoc_baselines']['SPLIT-EB+REP']['c_total']:.1f})" for ls in ("0.0", "0.5", "1.0", "2.0")]
            cr1 = h_ev["1.0"]["controllers"]["CAL-SWITCH-Shrink"]["comparisons"]["SPLIT-EB+REP"]
            cr2 = h_ev["2.0"]["controllers"]["CAL-SWITCH-Shrink"]["comparisons"]["SPLIT-EB+REP"]
            sr1 = f"{fmt_s(cr1['mean_diff'], 2)}\\,[{cr1['ci95_cluster'][0]:+.2f},{cr1['ci95_cluster'][1]:+.2f}]\\,({fmt_p(cr1['p_perm_cluster']).replace(' ', '')})"
            sr2 = f"{fmt_s(cr2['mean_diff'], 2)}\\,[{cr2['ci95_cluster'][0]:+.2f},{cr2['ci95_cluster'][1]:+.2f}]\\,({fmt_p(cr2['p_perm_cluster']).replace(' ', '')})"
            tt.append(f"\\texttt{{SPLIT-EmpB.+REP}}($Z_1$ pool) & {' & '.join(vals_sp)} & {sr1} & {sr2} \\\\")
        tt += ["\\bottomrule", "\\end{tabular}}"]
        out_file.write_text("\n".join(tt) + "\n")

    h = d["controller_evaluations"]["half5050"]
    _write_split_eval_table("half5050", tab_dir / "tab_main_half5050.tex")
    _write_split_eval_table("cv5", tab_dir / "tab_s2_cv5_full.tex")

    # 3. Per-Suite, Healthy-4 & Tier A/B Table
    pd_half = d["per_domain_evaluations"]["half5050"]
    h4_half = d["healthy4_excl_pddl_abstract"]["half5050"]
    h4_cv = d["healthy4_excl_pddl_abstract"]["cv5"]
    tr_half = d["tier_a_vs_tier_b_evaluations"]["half5050"]
    c9 = ("CAL-SWITCH-Shrink", "SPLIT-EB+REP-Cell", "CAL-SWITCH-Bet-Z2", "CAL-SWITCH-ZeroTgt+Bet", "ABSTAIN-Gate-EB-Cell", "SPLIT-EB", "ARR-FixedPoint", "RED-2", "REP-2")
    t = [
        "{\\fontsize{6.5}{7.8}\\selectfont\\setlength{\\tabcolsep}{1.4pt}",
        "\\begin{tabular}{@{}lrrrrrrrrr@{}}",
        "\\toprule",
        "Slice & Shrink & \\shortstack[r]{SPLIT+\\\\REP} & Bet($Z_2$) & ZT+Bet & \\shortstack[r]{Abst-\\\\EmpB.} & SPLIT & ARR-FP & RED-2 & REP-2 \\\\",
    ]
    for lidx, (ls, lhdr) in enumerate((("1.0", "$\\lambda=1.0$"), ("2.0", "$\\lambda=2.0$"))):
        t.append("\\midrule")
        t.append(f"\\multicolumn{{10}}{{@{{}}l}}{{\\textit{{{lhdr}}}}} \\\\")
        d_s = pd_half[ls]
        for s in ("lcb_code", "bcb_code", "pddl_explicit", "math_xfam", "pddl_abstract"):
            cols = [fmt_s(d_s[s][k], 2) for k in c9]
            t.append(f"{SUITE_SHORT[s]} & {' & '.join(cols)} \\\\")
        for lbl, h4obj in [("\\textbf{Healthy-4 (h50)}", h4_half[ls]), ("\\textbf{Healthy-4 (cv5)}", h4_cv[ls])]:
            def _g(e, k):
                return e["controllers"][k]["utility"] if k in e["controllers"] else e["baselines"][k]
            cols = [fmt_s(_g(h4obj, k), 2) for k in c9]
            t.append(f"{lbl} & {' & '.join(cols)} \\\\")
        for tkey, tlbl in [("Tier_A_OpenWeight", "Tier A Local"), ("Tier_B_ClosedAPI", "Tier B API")]:
            cols = [fmt_s(tr_half[ls][tkey][k], 2) for k in c9]
            t.append(f"{tlbl} & {' & '.join(cols)} \\\\")
    t += ["\\bottomrule", "\\end{tabular}}"]
    (tab_dir / "tab_cv5_healthy4.tex").write_text("\n".join(t) + "\n")

    # 4. Single-Model (|M|=1) Finite-Sample Certificates Table (portrait 345pt)
    ebc = d["eb_activation_curve_single_model"]
    def _sc(v):
        return "--" if v is None else f"{v:+.2f}".replace("+0.", "+.").replace("-0.", "-.")
    def _uc(x):
        return "1.0" if x >= 0.995 else (f"{x:.2f}"[1:] if 0.0 <= x < 1.0 else f"{x:.2f}")
    t = [
        "{\\fontsize{6.5}{7.9}\\selectfont\\setlength{\\tabcolsep}{3.0pt}",
        "\\begin{tabular}{@{}lrrrrrr@{}}",
        "\\toprule",
        "$\\lambda/K$ & Bet$Z_2$ & BetS30 & AbsBet & AbsEB & ExEB & Hlt29 \\\\",
        "\\midrule",
    ]
    for ls, lhdr in (("1.0", "1"), ("2.0", "2")):
        if ls == "2.0":
            t.append("\\midrule")
        for ks in ("20", "50", "100", "250", "500"):
            e = ebc[ls][ks]
            def _cell(k):
                v = e[k]
                return f"{_uc(v['switch_rate'])}/{_sc(v['gain_over_OS_Gate'])}/{_uc(v['zero_slack_safety'])}"
            t.append(
                f"{lhdr}/{ks} & {_cell('bet_z2_1_collapsed')} & {_cell('bet_z2_30_collapsed')} & "
                f"{_cell('abstain_bet_30_collapsed')} & {_cell('abstain_eb_1_collapsed')} & "
                f"{_cell('full_eb_26_collapsed')} & {_cell('bet_z2_30_healthy29')} \\\\"
            )
    t += ["\\bottomrule", "\\end{tabular}}"]
    (tab_dir / "tab_eb_certificates.tex").write_text("\n".join(t) + "\n")

    # 5. LOCO Audit Table (portrait 345pt)
    loco = d["loco_prediction_transparent_30cells"]
    t = [
        "{\\setlength{\\tabcolsep}{2.2pt}",
        "\\begin{tabular}{@{}lrrrrr@{}}",
        "\\toprule",
        "LOCO Task (MAE / Sign) & \\texttt{P\\_dec} & \\texttt{P\\_diag} & \\texttt{R1\\_mod} & \\texttt{R2\\_ols} & \\texttt{R3\\_glob} \\\\",
        "\\midrule",
    ]
    for tk, lbl in [
        ("REP2_vs_SRShip_lam0", "\\texttt{REP2}$-$\\texttt{SRShip} ($\\lambda{=}0$)"),
        ("REP2_vs_RED2_lam0", "\\texttt{REP2}$-$\\texttt{RED2} ($\\lambda{=}0$)"),
        ("REP2_vs_RED2_lam1", "\\texttt{REP2}$-$\\texttt{RED2} ($\\lambda{=}1$)"),
    ]:
        v = loco[tk]
        cols = [f"{v['mae'][m]:.3f}/{v['sign_acc'][m]:.2f}" for m in ("P_decomp", "P_diag_eb", "R1_model_pool", "R2_twoway_ols", "R3_global_mean")]
        t.append(f"{lbl} & {' & '.join(cols)} \\\\")
    t += ["\\bottomrule", "\\end{tabular}}"]
    (tab_dir / "tab_loco_audit.tex").write_text("\n".join(t) + "\n")

    # 6. Dual Compute, Accuracy/Wrongness, Tokens & Latency Table (portrait 345pt)
    e1, e2 = h["1.0"], h["2.0"]
    disp_ctrl = {
        "CAL-SWITCH-Bet-Z2": "CAL-SWITCH-Bet (OSG, Z2)",
        "CAL-SWITCH-Bet-Simul30": "CAL-SWITCH-Bet (OSG, S30)",
        "CAL-SWITCH-Bet-REP2-Z2": "CAL-SWITCH-Bet (REP2, Z2)",
        "CAL-SWITCH-Bet-REP2-Simul30": "CAL-SWITCH-Bet (REP2, S30)",
        "SPLIT-Bet+REP-REP2-Simul30": "SPLIT-Bet+REP (REP2, S30)",
        "CAL-SWITCH-ZeroTgt+EB": "CAL-SWITCH-ZeroTgt+EmpBern",
        "ABSTAIN-Gate-Bet-Simul30": "Abst-Bet (S30)",
        "ABSTAIN-Gate-EmpBern-Simul30": "Abst-EmpBern (S30)",
        "ABSTAIN-Gate-EB-Cell": "Abst-EmpBern (M1)",
        "SPLIT-EB+REP-Cell": "SPLIT-EmpB.+REP (Cell)",
        "SPLIT-EB": "SPLIT-EmpBayes",
    }
    t = [
        "{\\setlength{\\tabcolsep}{2.0pt}",
        "\\begin{tabular}{@{}lrrrrrrr@{}}",
        "\\toprule",
        "Policy / Controller & Acc & Wr & $C_G$ & $C_V$ & $C_{\\text{Tot}}$ & Tok & Lat(s) \\\\",
        "\\midrule",
    ]
    for nm, is_ctrl in [
        ("CAL-SWITCH-Shrink", True), ("CAL-SWITCH-Shrink-Z2", True),
        ("CAL-SWITCH-Bet-Z2", True), ("CAL-SWITCH-Bet-Simul30", True),
        ("CAL-SWITCH-Bet-REP2-Z2", True), ("CAL-SWITCH-Bet-REP2-Simul30", True),
        ("SPLIT-Bet+REP-REP2-Simul30", True),
        ("CAL-SWITCH-ZeroTgt+Bet", True), ("CAL-SWITCH-ZeroTgt+EB", True),
        ("ABSTAIN-Gate-Bet-Simul30", True), ("ABSTAIN-Gate-EmpBern-Simul30", True), ("ABSTAIN-Gate-EB-Cell", True),
        ("SPLIT-EB+REP-Cell", True),
        ("SPLIT-EB", False), ("ARR-FixedPoint", False), ("RED-3", False), ("RED-2", False),
        ("REP->RED", False), ("REP-2", False), ("RV-2", False), ("SR-Gate", False),
        ("SR-Ship", False), ("OS-Gate", False), ("OS-Ship", False), ("ABSTAIN", False),
    ]:
        if is_ctrl and nm not in e1["controllers"]:
            continue
        v1 = e1["controllers"][nm] if is_ctrl else e1["baselines"][nm]
        dnm = disp_ctrl.get(nm, nm)
        lbl = f"\\textbf{{{tex_escape(dnm)}}}" if is_ctrl else f"\\texttt{{{tex_escape(dnm)}}}"
        t.append(
            f"{lbl} & {v1['acc_shipped']:.3f} & {v1['wrong_shipped']:.3f} & "
            f"{v1['c_g']:.3f} & {v1['c_v']:.3f} & {v1['c_total']:.3f} & {v1['mean_tokens']:,.0f} & {v1['mean_latency_ms']/1000.0:.1f} \\\\"
        )
    t += ["\\bottomrule", "\\end{tabular}}"]
    (tab_dir / "tab_compute_tokens.tex").write_text("\n".join(t) + "\n")

    # 7. Complete Uncensored 30-Cell Appendix Table (landscape 595pt)
    dom0 = {item["cell"] for item in d.get("cor21_nonstationary_count", {}).get("0.0", {}).get("cells", [])}
    t = [
        "{\\setlength{\\tabcolsep}{2.2pt}",
        "\\begin{tabular}{@{}llrrrrrrrrrrrr@{}}",
        "\\toprule",
        "Model & Suite & $c_0$ & $u_0$ & $d_0$ & $r_0$ & OS-G & REP-2 & RED-2 & RED-3 & R$\\to$D & $n_D$ & $L_{\\text{REP}|D}$ & $L_{\\text{RED}|D}$ \\\\",
        "\\midrule",
    ]
    prev_m = None
    for c in d["cells"]:
        if prev_m is not None and c["model"] != prev_m:
            t.append("\\midrule")
        prev_m = c["model"]
        lr = f"{c['L_REP_given_D']:.2f}" if c["L_REP_given_D"] is not None else "--"
        ld = f"{c['L_RED_given_D']:.2f}" if c["L_RED_given_D"] is not None else "--"
        ckey = f"{c['model']}|{c['suite']}"
        repred_s = f"{c['acc_shipped']['REP->RED']:.2f}" + ("$^*$" if ckey in dom0 else "")
        t.append(
            f"{MODEL_SHORT[c['model']]} & {SUITE_SHORT[c['suite']]} & "
            f"{c['c0']:.2f} & {c['u0']:.2f} & {c['d0']:.2f} & {c['r0']:.2f} & "
            f"{c['acc_shipped']['OS-Gate']:.2f} & {c['acc_shipped']['REP-2']:.2f} & "
            f"{c['acc_shipped']['RED-2']:.2f} & {c['acc_shipped']['RED-3']:.2f} & {repred_s} & "
            f"{c['n_D']} & {lr} & {ld} \\\\"
        )
    t += ["\\bottomrule", "\\end{tabular}}"]
    (tab_dir / "tab_all_cells.tex").write_text("\n".join(t) + "\n")

    # 8. |Z|=5 vs |Z|=2 Stratum-Granularity Ablation Table (portrait 345pt)
    zab = d.get("z_granularity_ablation", {})
    cnb = d.get("cv5_nadeau_bengio", {})
    if zab:
        t = [
            "{\\fontsize{7.0}{8.4}\\selectfont\\setlength{\\tabcolsep}{3.0pt}",
            "\\begin{tabular}{@{}llrrrr@{}}",
            "\\toprule",
            "Split/$\\lambda$ & Ctrl & $|Z|{=}5$ & $|Z|{=}2$ & $\\Delta_{5-2}$ [CI / Folds] & $p$ / $p_{\\mathrm{NB}}$ \\\\",
            "\\midrule",
        ]
        for ls in ("1.0", "2.0"):
            for cname, clbl in (
                ("CAL-SWITCH-Shrink", "Shrink"),
                ("CAL-SWITCH-ZeroTgt", "ZeroTgt"),
                ("CAL-SWITCH-LODO", "LODO"),
            ):
                r = zab["half5050"][ls][cname]
                ci = f"[{100*r['ci95_cluster'][0]:+.1f},{100*r['ci95_cluster'][1]:+.1f}]"
                t.append(
                    f"h50,$\\lambda{{=}}{ls}$ & {clbl} & {fmt_s(r['u_z5'], 3)} & {fmt_s(r['u_z2'], 3)} & "
                    f"{100*r['mean_diff']:+.1f}\\,{ci} & {fmt_p(r['p_perm_cluster'])} \\\\"
                )
        t += [
            "\\midrule",
            "\\multicolumn{6}{@{}l}{\\emph{Exploratory \\texttt{cv5} ($75\\%$ fold overlap; fold signs and Nadeau--Bengio $p_{\\mathrm{NB}}$, $\\mathrm{df}=4$):}} \\\\",
        ]
        nb_map = {
            "CAL-SWITCH-Shrink": "Shrink_vs_ShrinkZ2",
            "CAL-SWITCH-ZeroTgt": "ZeroTgt_vs_ZeroTgtZ2",
            "CAL-SWITCH-LODO": "LODO_vs_LODOZ2",
        }
        for ls in ("1.0", "2.0"):
            for cname, clbl in (
                ("CAL-SWITCH-Shrink", "Shrink"),
                ("CAL-SWITCH-ZeroTgt", "ZeroTgt"),
                ("CAL-SWITCH-LODO", "LODO"),
            ):
                r = zab["cv5"][ls][cname]
                nb = cnb.get(ls, {}).get(nb_map[cname], {})
                fstr = f"({nb.get('n_pos_folds', 0)}+/{nb.get('n_neg_folds', 0)}-)"
                t.append(
                    f"cv5,$\\lambda{{=}}{ls}$ & {clbl} & {fmt_s(r['u_z5'], 3)} & {fmt_s(r['u_z2'], 3)} & "
                    f"{100*r['mean_diff']:+.1f}\\,{fstr} & {nb.get('p_nb', 1.0):.4f} \\\\"
                )
        t += [
            "\\midrule",
            "\\multicolumn{6}{@{}l}{\\emph{Per-suite \\texttt{Shrink} ($\\lambda{=}1.0/2.0$):}} \\\\",
            "Suite & $\\lambda$ & $|Z|{=}5$ & $|Z|{=}2$ & \\texttt{REP2} & $\\Delta_{\\text{pp}}$ \\\\",
            "\\midrule",
        ]
        pd_h = d["per_domain_evaluations"]["half5050"]
        for s in ("lcb_code", "bcb_code", "pddl_explicit", "math_xfam", "pddl_abstract"):
            s1 = zab["half5050"]["1.0"]["per_suite"][s]["CAL-SWITCH-Shrink"]
            s2 = zab["half5050"]["2.0"]["per_suite"][s]["CAL-SWITCH-Shrink"]
            r1 = pd_h["1.0"][s]["REP-2"]
            r2 = pd_h["2.0"][s]["REP-2"]
            d1 = s1["u_z5"] - r1
            d2 = s2["u_z5"] - r2
            t.append(
                f"{SUITE_SHORT[s]} & $1/2$ & "
                f"{fmt_s(s1['u_z5'], 2)}/{fmt_s(s2['u_z5'], 2)} & "
                f"{fmt_s(s1['u_z2'], 2)}/{fmt_s(s2['u_z2'], 2)} & "
                f"{fmt_s(r1, 2)}/{fmt_s(r2, 2)} & "
                f"{100*d1:+.1f}/{100*d2:+.1f} \\\\"
            )
        t += ["\\bottomrule", "\\end{tabular}}"]
        (tab_dir / "tab_z_ablation.tex").write_text("\n".join(t) + "\n")

    # 9. Online Resource 1 Supplement Tables (S2.2)
    ss = d.get("shrink_hyperparam_sensitivity", {})
    if ss:
        t = [
            "{\\setlength{\\tabcolsep}{2.4pt}",
            "\\begin{tabular}{@{}lrrrrrr@{}}",
            "\\toprule",
            "Split / $\\lambda$ / Metric & $m_{\\mathrm{prior}}$ & $\\beta{=}0.00$ & $\\beta{=}0.05$ & $\\beta{=}0.10$ & $\\beta{=}0.25$ & $\\beta{=}0.50$ \\\\",
        ]
        for mode, mlbl in (("half5050", "h50"), ("cv5", "cv5")):
            for ls in ("1.0", "2.0"):
                t.append("\\midrule")
                for key_z, zlbl in (("u_z5", "$|\\cZ|=5$"), ("u_z2", "$|\\cZ|=2$")):
                    for m0 in (1.0, 2.0, 4.0, 8.0, 16.0):
                        cols = [fmt_s(ss[mode][ls][f"m0={m0:g},beta={b:.2f}"][key_z], 4) for b in (0.0, 0.05, 0.10, 0.25, 0.50)]
                        row_lbl = f"{mlbl}, $\\lambda={ls}$, {zlbl}" if m0 == 1.0 else ""
                        m0_lbl = f"\\textbf{{{m0:g}}}" if m0 == 4.0 else f"{m0:g}"
                        t.append(f"{row_lbl} & {m0_lbl} & {' & '.join(cols)} \\\\")
        t += ["\\bottomrule", "\\end{tabular}}"]
        (tab_dir / "tab_s2_shrink_sens.tex").write_text("\n".join(t) + "\n")

    cs = d.get("compute_cost_sensitivity", {})
    if cs:
        t = [
            "{\\setlength{\\tabcolsep}{2.5pt}",
            "\\begin{tabular}{@{}lrrrrrr@{}}",
            "\\toprule",
            "Policy / Controller & $C_{\\mathrm{Tot}}$ & $c{=}0.000$ & $c{=}0.005$ & $c{=}0.010$ & $c{=}0.020$ & $c{=}0.050$ \\\\",
        ]
        m_order = [
            ("CAL-SWITCH-Shrink", "Shrink ($|Z|=5$)"),
            ("CAL-SWITCH-Shrink-Z2", "Shrink ($|Z|=2$)"),
            ("SPLIT-EB+REP-Cell", "SPLIT-EmpB.+REP (Cell)"),
            ("CAL-SWITCH-Bet-Z2", "CAL-SWITCH-Bet (OSG,$Z_2$)"),
            ("CAL-SWITCH-Bet-REP2-Z2", "CAL-SWITCH-Bet (REP2,$Z_2$)"),
            ("SPLIT-Bet+REP-REP2-Simul30", "SPLIT-Bet+REP (REP2,S30)"),
            ("CAL-SWITCH-ZeroTgt+Bet", "ZeroTgt+Bet"),
            ("REP-1", "REP-1"),
            ("REP-2", "REP-2"),
            ("OS-Gate", "OS-Gate"),
        ]
        for mode, mlbl in (("half5050", "\\texttt{half5050}"), ("cv5", "\\texttt{cv5}")):
            for ls in ("1.0", "2.0"):
                t.append("\\midrule")
                t.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{{mlbl}, $\\lambda={ls}$}}}} \\\\")
                ed = cs[mode][ls]
                for mk, ml in m_order:
                    r = ed[mk]
                    cols = [fmt_s(r[f"c={cw}"], 4) for cw in (0.0, 0.005, 0.01, 0.02, 0.05)]
                    t.append(f"{ml} & {r['c_total']:.3f} & {' & '.join(cols)} \\\\")
        t += ["\\bottomrule", "\\end{tabular}}"]
        (tab_dir / "tab_s2_compute_price.tex").write_text("\n".join(t) + "\n")

    cb = d.get("followup_audits", {}).get("causal_bcb_k_study", {})
    if cb and "by_model_k" in cb:
        bmk = cb["by_model_k"]
        t = [
            "{\\setlength{\\tabcolsep}{2.4pt}",
            "\\begin{tabular}{@{}lrrrrrrr@{}}",
            "\\toprule",
            "Model / Tier ($k$) & $n$ & $n_D$ & Prec & $L_{\\mathrm{REP}|D}$ & $L_{\\mathrm{RED}|D}$ & Diff [95\\% CI] & $p$ \\\\",
            "\\midrule",
        ]
        for k in (1, 3):
            for mk, mlbl in (
                ("gemini-2.5-flash", "Gemini-2.5-Flash (B)"),
                ("gemini-3.1-flash-lite", "Gemini-3.1-FL (B)"),
                ("qwen2.5-7b-instruct", "Qwen2.5-7B (A)"),
            ):
                r = bmk[f"{mk}_k={k}"]
                ci = f"[{100*r['ci95_cluster'][0]:+.1f},{100*r['ci95_cluster'][1]:+.1f}]"
                t.append(
                    f"{mlbl} ($k={k}$) & {r['n_total']} & {r['n_D']} & {fmt_pct(r['verifier_precision'], 1)} & "
                    f"{fmt_pct(r['L_REP'], 1)} & {fmt_pct(r['L_RED'], 1)} & {100*r['mean_diff']:+.1f}\\,pp {ci} & {fmt_p(r['p_perm_cluster'])} \\\\"
                )
            bk = cb["by_k"][f"k={k}"]
            ci = f"[{100*bk['ci95_cluster'][0]:+.1f},{100*bk['ci95_cluster'][1]:+.1f}]"
            t.append(
                f"\\textbf{{Pooled ($k={k}$, 3 models)}} & {bk['n_total']} & {bk['n_D']} & {fmt_pct(bk['verifier_precision'], 1)} & "
                f"{fmt_pct(bk['L_REP'], 1)} & {fmt_pct(bk['L_RED'], 1)} & {100*bk['mean_diff']:+.1f}\\,pp {ci} & {fmt_p(bk['p_perm_cluster'])} \\\\"
            )
            if k == 1:
                t.append("\\midrule")
        t += ["\\bottomrule", "\\end{tabular}}"]
        (tab_dir / "tab_s2_causal_bcb.tex").write_text("\n".join(t) + "\n")

    sca = d.get("stratum_counts_audit")
    pfa = d.get("pddl_floor_mechanism_audit")
    vcl = d.get("v11_clean_laundering_sensitivity")
    if sca and pfa:
        t = [
            "{\\fontsize{6.8}{8.1}\\selectfont\\setlength{\\tabcolsep}{2.4pt}",
            "\\begin{tabular}{@{}lrrrrr@{}}",
            "\\toprule",
            "Slice / Metric & \\texttt{ACCEPTED} & \\texttt{struct\\_syn} & \\texttt{assert\\_sem} & \\texttt{incomp\\_to} & \\texttt{lowconf} \\\\",
            "\\midrule",
        ]
        st_cols = ("ACCEPTED", "structural_syntax", "assertion_semantic", "incomplete_timeout", "lowconf_reject")
        for sk in ("lcb_code", "bcb_code", "pddl_explicit", "math_xfam", "pddl_abstract"):
            row = sca["by_suite"][sk]
            t.append(f"{SUITE_SHORT[sk]} ($N=600$) & " + " & ".join(str(row[c]) for c in st_cols) + " \\\\")
        t.append("\\midrule")
        for tk, tlbl in (("A_open_weight_cc_by_4", "Tier A Local ($N=1{,}000$)"), ("B_closed_api_eval_only", "Tier B API ($N=2{,}000$)")):
            row = sca["by_tier"][tk]
            t.append(f"{tlbl} & " + " & ".join(str(row[c]) for c in st_cols) + " \\\\")
        tot = sca["total"]
        t.append("\\textbf{All 5 Suites ($N=3{,}000$)} & " + " & ".join(str(tot[c]) for c in st_cols) + " \\\\")
        sp = sca["half5050_cal_cell_sparsity"]
        t.append("\\midrule")
        t.append("\\texttt{half5050} Cal Zero Cells ($/30$) & " + " & ".join(str(sp[c]["zero_cells"]) for c in st_cols) + " \\\\")
        t.append("\\texttt{half5050} Cal $<5$ Cells ($/30$) & " + " & ".join(str(sp[c]["lt5_cells"]) for c in st_cols) + " \\\\")
        t.append("\\texttt{half5050} Cal Median $N_z$ & " + " & ".join(f"{sp[c]['median']:.1f}" for c in st_cols) + " \\\\")
        t += [
            "\\midrule",
            "\\multicolumn{6}{@{}l}{\\emph{Panel B: PDDL 0/100 Failure Mechanism Diagnosis ($v_{\\mathrm{pass}}=0, Y=0$, token caps):}} \\\\",
            "Model\\,|\\,Suite (Cap) & \\texttt{v1\\_schema} (R0) & Med Tok & R0 Near Cap & REP[0] Near Cap & Notes \\\\",
            "\\midrule",
        ]
        for p in pfa:
            mlbl = MODEL_SHORT.get(p["model"], p["model"]).replace(" (A)", "").replace(" (B)", "")
            slbl = SUITE_SHORT.get(p["suite"], p["suite"])
            note = "truncation-bound" if p["os_near_cap"] >= 50 else "below-cap schema"
            t.append(
                f"{mlbl}\\,|\\,{slbl} ({p['cap']}) & {p['os_v1_schema']}/100 & {p['os_median_tokens']} & "
                f"{p['os_near_cap']}/100 & {p['rep1_near_cap']}/100 & {note} \\\\"
            )
        if vcl:
            t += [
                "\\midrule",
                "\\multicolumn{6}{@{}l}{\\emph{Panel C: \\texttt{v1.1.0}-Consistent Clean Laundering Sensitivities (Clustered Sign-Flip $p$-Values):}} \\\\",
                "\\multicolumn{2}{@{}l}{Clean Slice ($n_D$, Clusters)} & \\texttt{REP-2} & \\texttt{RED-2} & Diff & 95\\% CI, $p$-value \\\\",
                "\\midrule",
            ]
            for k_lbl, disp_lbl in (("Clean_26_excl_TierA_PDDL", "\\texttt{Clean-26} (excl.\\ 4 Tier~A PDDL)"), ("NonFloor_23_excl_7_zero", "\\texttt{NonFloor-23} (excl.\\ 7 floor cells)")):
                r = vcl[k_lbl]
                ci = f"[{100*r['ci95_cluster'][0]:+.1f},{100*r['ci95_cluster'][1]:+.1f}]"
                t.append(
                    f"\\multicolumn{{2}}{{@{{}}l}}{{{disp_lbl}, $n_D={r['n_D']}$ ({r['n_clusters']} cl.)}} & "
                    f"\\texttt{{REP}} {fmt_pct(r['L_REP'],1)} & \\texttt{{RED}} {fmt_pct(r['L_RED'],1)} & "
                    f"{100*r['mean_diff']:+.2f}\\,pp & {ci}, $p{fmt_p_math(r['p_perm_cluster'])}$ \\\\"
                )
        t += ["\\bottomrule", "\\end{tabular}}"]
        (tab_dir / "tab_s2_stratum_pddl.tex").write_text("\n".join(t) + "\n")


def save_fig(fig, fig_dir: Path, name: str):
    fig.savefig(fig_dir / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_figures(d: dict, fig_dir: Path):
    fig_dir.mkdir(parents=True, exist_ok=True)

    # FIG 1: Laundering across suites & Tier A vs Tier B + BigCodeBench k=1,2,3 verifier-strength sweep
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.55), gridspec_kw={"width_ratios": [1.45, 1.0]})
    lc = d["laundering_contrast_on_D"]
    keys = ["Tier_B_ClosedAPI", "Tier_A_OpenWeight", "pddl_abstract", "lcb_code", "bcb_code", "math_aime_2024_2025", "math_omni_math"]
    labels = ["Tier B\nAPI", "Tier A\nSmall", "PDDL\nAbst.", "LCB-v6", "BCB\n(k=2)", "AIME\n24/25", "Omni-\nMATH"]
    x = np.arange(len(keys))
    w = 0.26
    y_rep = [100 * lc[k]["L_REP"] for k in keys]
    y_rv  = [100 * lc[k]["L_RV"]  for k in keys]
    y_red = [100 * lc[k]["L_RED"] for k in keys]
    ax1.bar(x - w, y_rep, width=w, label="REP-2 (diagnostic repair)", color=PAL["vermilion"], alpha=0.92)
    ax1.bar(x,     y_rv,  width=w, label="RV-2 (binary reject)", color=PAL["amber"], alpha=0.88)
    ax1.bar(x + w, y_red, width=w, label="RED-2 (memoryless redraw)", color=PAL["navy"], alpha=0.92)
    ax1.axvline(1.5, color=PAL["slate"], ls="--", lw=1.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.set_ylabel("Error Laundering Rate on $D$ (%)")
    ax1.set_title("(a) Tier- & Archetype-Dependent Laundering")
    ymax1 = max(y_rep + y_red + y_rv + [30]) * 1.24
    ax1.set_ylim(0, ymax1)
    ax1.text(0.5, ymax1 * 0.94, "Model Tiers", ha="center", va="top", fontsize=7.6, style="italic", color=PAL["slate"])
    ax1.text(4.0, ymax1 * 0.94, "Individual Suites / Subsets", ha="center", va="top", fontsize=7.6, style="italic", color=PAL["slate"])
    ax1.legend(frameon=True, facecolor="white", framealpha=0.94, loc="upper left", bbox_to_anchor=(0.01, 0.87), fontsize=7.3)

    ks = [1, 2, 3]
    bcb_k = d["bcb_visible_test_ablation"]
    p_k = [100 * bcb_k[f"k={k}"]["verifier_precision"] for k in ks]
    rep_k = [100 * bcb_k[f"k={k}"]["L_REP_under_vk"] for k in ks]
    red_k = [100 * bcb_k[f"k={k}"]["L_RED_under_vk"] for k in ks]
    ax2.plot(ks, rep_k, "-o", color=PAL["vermilion"], lw=2.2, ms=7, label="$L_{\\mathrm{REP}|D}$ (%)")
    ax2.plot(ks, red_k, "-s", color=PAL["navy"], lw=2.2, ms=7, label="$L_{\\mathrm{RED}|D}$ (%)")
    ax2.fill_between(ks, rep_k, red_k, color=PAL["sky"], alpha=0.18)
    ax2.set_xticks(ks)
    ax2.set_xticklabels([f"$k={k}$\n(prec {p:.1f}%)" for k, p in zip(ks, p_k)])
    ax2.set_xlabel("Visible Unit Tests $k$ (BigCodeBench, Post-Hoc Re-Gated)")
    ax2.set_ylabel("Laundering Rate on Matched $D$ (%)")
    ax2.set_title("(b) Post-Hoc Re-Gated Verifier Sweep")
    ax2.legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper right")
    ax2.set_ylim(0, max(rep_k + red_k + [15]) * 1.22)
    fig.tight_layout()
    save_fig(fig, fig_dir, "fig1_laundering_regimes")

    # FIG 2: Competing-Risks Hazards + Theoretical Bellman Switching Boundaries
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.45), gridspec_kw={"width_ratios": [1.1, 1.0]})
    hz = d["competing_risks_hazards"]["ALL_SUITES"]
    cats = ["REP R1", "REP R2", "RV R1", "RV R2", "RED R1", "RED R2"]
    a_vals = [100 * hz["REP"]["a1"], 100 * hz["REP"]["a2"], 100 * hz["RV"]["a1"], 100 * hz["RV"]["a2"], 100 * hz["RED"]["a1"], 100 * hz["RED"]["a2"]]
    b_vals = [100 * hz["REP"]["b1"], 100 * hz["REP"]["b2"], 100 * hz["RV"]["b1"], 100 * hz["RV"]["b2"], 100 * hz["RED"]["b1"], 100 * hz["RED"]["b2"]]
    x = np.arange(len(cats))
    ax1.bar(x - 0.18, a_vals, width=0.35, color=PAL["teal"], label="True fix hazard $a_t$")
    ax1.bar(x + 0.18, b_vals, width=0.35, color=PAL["vermilion"], label="Laundering hazard $b_t$")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats)
    ax1.set_ylabel("Conditional Hazard Rate (%)")
    ax1.set_title("(a) Competing-Risks Hazards Across Rounds (All 5 Suites)")
    ax1.legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper right")
    ax1.set_ylim(0, max(a_vals + b_vals + [15]) * 1.25)

    dl = np.linspace(-0.23, 0.25, 200)
    for lam_v, col, ls in [(0.0, PAL["teal"], "-"), (0.5, PAL["sky"], "--"), (1.0, PAL["amber"], "-."), (2.0, PAL["vermilion"], ":")]:
        dp_crit = lam_v * dl
        ax2.plot(dl, dp_crit, color=col, ls=ls, lw=1.8, label=f"$\\Delta p_D = {lam_v:.1f}\\,\\Delta\\ell_D$")
    ax2.axhline(0, color=PAL["light"], lw=0.8)
    ax2.axvline(0, color=PAL["light"], lw=0.8)
    for c in d["cells"]:
        if c["n_D"] >= 15 and c.get("delta_l_D") is not None and c.get("delta_p_D") is not None:
            ax2.scatter(c["delta_l_D"], c["delta_p_D"], s=32, color=PAL["navy"], alpha=0.76, edgecolors="white", lw=0.5, zorder=5)
    ax2.set_xlim(-0.23, 0.25)
    ax2.set_ylim(-0.15, 0.72)
    ax2.set_xlabel("$\\Delta\\ell_D = \\ell_{\\mathrm{REP\\text{-}2}|D} - \\ell_{\\mathrm{RED\\text{-}2}|D}$ (Laundering Excess)")
    ax2.set_ylabel("$\\Delta p_D = p_{\\mathrm{REP\\text{-}2}|D} - p_{\\mathrm{RED\\text{-}2}|D}$ (True-Fix Gain)")
    ax2.set_title("(b) Prop. 1 Switching Boundaries ($\\Delta p_D = \\lambda\\,\\Delta\\ell_D$)")
    ax2.legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper left", fontsize=7.4)
    fig.tight_layout()
    save_fig(fig, fig_dir, "fig2_competing_risks_hazards")

    # FIG 3: Utility vs Total Compute Pareto Frontier (half5050, lam=1.0 and lam=2.0)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.35), sharey=False)
    h = d["controller_evaluations"]["half5050"]
    plot_items = [
        ("CAL-SWITCH-Shrink", True, PAL["vermilion"], "*", 180, "Shrink"),
        ("SPLIT-EB+REP-Cell", True, PAL["amber"], "h", 88, "SPLIT+REP (Cell)"),
        ("CAL-SWITCH-Bet-Z2", True, PAL["teal"], "^", 95, "Bet (OS-G, |Z|=2)"),
        ("CAL-SWITCH-Bet-REP2-Z2", True, PAL["navy"], "v", 95, "Bet (REP-2, |Z|=2)"),
        ("CAL-SWITCH-ZeroTgt+Bet", True, PAL["plum"], "D", 70, "ZT+Bet"),
        ("ABSTAIN-Gate-EB-Cell", True, PAL["sky"], "X", 85, "Abst-EmpBern"),
        ("SPLIT-EB", False, PAL["amber"], "s", 65, "SPLIT-EmpBayes"),
        ("ARR-FixedPoint", False, PAL["navy"], "P", 58, "ARR-FP"),
        ("RED-3", False, PAL["navy"], "d", 55, "RED-3"),
        ("RED-2", False, PAL["navy"], "o", 50, "RED-2"),
        ("REP-2", False, PAL["slate"], "o", 50, "REP-2"),
        ("REP->RED", False, PAL["slate"], "x", 55, "REP->RED"),
        ("SR-Gate", False, PAL["light"], "o", 45, "SR-Gate"),
        ("OS-Gate", False, PAL["slate"], "s", 45, "OS-Gate"),
        ("ABSTAIN", False, PAL["light"], "d", 45, "ABSTAIN"),
    ]
    # Tuned non-overlapping label offsets in display points with crisp leader lines
    offs_1 = {
        "Shrink": (-22, 18), "SPLIT+REP (Cell)": (-92, 8), "Bet (OS-G, |Z|=2)": (-62, 14),
        "Bet (REP-2, |Z|=2)": (34, 14), "ZT+Bet": (-58, -18), "Abst-EmpBern": (-68, 2),
        "SPLIT-EmpBayes": (-64, -20), "ARR-FP": (28, -12), "RED-3": (2, -22), "RED-2": (-4, -24),
        "REP-2": (30, -1), "REP->RED": (28, -24), "SR-Gate": (-60, 4), "OS-Gate": (14, -14), "ABSTAIN": (8, 5),
    }
    offs_2 = {
        "Shrink": (-12, 16), "SPLIT+REP (Cell)": (-92, 8), "Bet (OS-G, |Z|=2)": (-58, 14),
        "Bet (REP-2, |Z|=2)": (30, 18), "ZT+Bet": (-52, 6), "Abst-EmpBern": (-68, 2),
        "SPLIT-EmpBayes": (-38, -22), "ARR-FP": (28, -12), "RED-3": (-14, -20), "RED-2": (10, -18),
        "REP-2": (30, 0), "REP->RED": (20, -24), "SR-Gate": (-62, -6), "OS-Gate": (14, -12), "ABSTAIN": (8, 5),
    }
    for ax, ls, offs, ttl in [
        (axes[0], "1.0", offs_1, "(a) Frozen Test Split ($\\lambda=1.0$, $M_{\\mathrm{test}}=250$)"),
        (axes[1], "2.0", offs_2, "(b) Frozen Test Split ($\\lambda=2.0$, $M_{\\mathrm{test}}=250$)"),
    ]:
        e = h[ls]
        for nm, is_c, col, mk, sz, lbl in plot_items:
            if is_c and nm not in e["controllers"]:
                continue
            v = e["controllers"][nm] if is_c else e["baselines"][nm]
            kw = {"edgecolors": "black", "lw": 0.6} if is_c else ({} if mk == "x" else {"edgecolors": "none"})
            ax.scatter(v["c_total"], v["utility"], color=col, marker=mk, s=sz, zorder=5 if is_c else 3, **kw)
            ox, oy = offs.get(lbl, (5, 5))
            ann_kw = {"arrowprops": dict(arrowstyle="-", color="#999999", lw=0.6, shrinkA=0, shrinkB=3)} if abs(ox) > 10 or abs(oy) > 10 else {}
            ax.annotate(lbl, (v["c_total"], v["utility"]), textcoords="offset points", xytext=(ox, oy),
                        fontsize=7.1, fontweight="bold" if lbl in ("Shrink", "SPLIT+REP (Cell)", "Bet (OS-G, |Z|=2)", "Bet (REP-2, |Z|=2)", "ZT+Bet") else "normal", **ann_kw)
        ax.axhline(0, color=PAL["light"], lw=0.9, ls=":")
        ax.set_xlabel("Total LLM Calls $C_{\\mathrm{Tot}} = C_G + C_V$")
        ax.set_ylabel("Selective Utility $U_\\lambda$")
        ax.set_title(ttl)
        ax.set_xlim(-0.15, 3.65)
        ymin = -0.04
        ymax = max(e["controllers"]["CAL-SWITCH-Shrink"]["utility"], 0.30) + 0.06
        ax.set_ylim(ymin, ymax)
    fig.tight_layout()
    save_fig(fig, fig_dir, "fig3_pareto_utility_compute")

    # FIG 4: Per-Suite Utility Heatmap + Shrink Action Mix
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.78), gridspec_kw={"width_ratios": [1.4, 1.0]})
    suites = ["lcb_code", "bcb_code", "pddl_explicit", "math_xfam", "pddl_abstract"]
    pols = ["CAL-SWITCH-Shrink", "SPLIT-EB+REP-Cell", "CAL-SWITCH-ZeroTgt", "ABSTAIN-Gate-EB-Cell", "SPLIT-EB", "ARR-FixedPoint", "RED-3", "RED-2", "REP-2", "OS-Gate", "OS-Ship"]
    pol_lbls = ["Shrink", "SPLIT+REP (Cell)", "ZeroTgt", "Abst-EmpBern", "SPLIT-EmpBayes", "ARR-FP", "RED-3", "RED-2", "REP-2", "OS-Gate", "OS-Ship"]
    pd1 = d["per_domain_evaluations"]["half5050"]["1.0"]
    mat = np.array([[pd1[s][p] for s in suites] for p in pols])
    im = ax1.imshow(mat, cmap="RdYlGn", vmin=-0.9, vmax=0.7, aspect="auto")
    ax1.set_xticks(range(len(suites)))
    ax1.set_xticklabels([SUITE_SHORT[s] for s in suites], rotation=12)
    ax1.set_yticks(range(len(pols)))
    ax1.set_yticklabels(pol_lbls)
    for i in range(len(pols)):
        for j in range(len(suites)):
            val = mat[i, j]
            ax1.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=7.5, color="black" if -0.5 < val < 0.45 else "white")
    ax1.set_title("(a) Per-Suite Utility $U_{\\lambda=1.0}$ (Frozen Test Split)")
    ax1.grid(False)
    fig.colorbar(im, ax=ax1, fraction=0.045, pad=0.03)

    lams = ["0.0", "0.5", "1.0", "2.0"]
    act_keys = ["OS-Gate", "ABSTAIN", "REP-2", "RED-2", "REP->RED", "SR-Gate", "RV-2", "KEEP-SHIP"]
    act_cols = [PAL["navy"], PAL["vermilion"], PAL["amber"], PAL["teal"], PAL["plum"], PAL["sky"], PAL["slate"], PAL["light"]]
    bottom = np.zeros(len(lams))
    x = np.arange(len(lams))
    for ak, col in zip(act_keys, act_cols):
        vals = np.array([100.0 * h[ls]["controllers"]["CAL-SWITCH-Shrink"]["action_mix"].get(ak, 0.0) for ls in lams])
        if np.any(vals > 0.1):
            ax2.bar(x, vals, bottom=bottom, width=0.55, color=col, label=ak)
            bottom += vals
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"$\\lambda={ls}$" for ls in lams])
    ax2.set_ylabel("Selected Action Share (%)")
    ax2.set_title("(b) CAL-SWITCH-Shrink Action Mix vs. $\\lambda$")
    ax2.legend(frameon=True, facecolor="white", framealpha=0.95, loc="upper center", ncol=3, fontsize=6.9, columnspacing=0.8, handletextpad=0.4)
    ax2.set_ylim(0, 134)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    fig.tight_layout()
    save_fig(fig, fig_dir, "fig4_per_domain_heatmap")

    # FIG 5: Single-Model (|M|=1) Finite-Sample Certificate Curves on Real Organically Collapsed Cell (qwen2.5-7b | math_xfam)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.55))
    ebc = d["eb_activation_curve_single_model"]
    Ks = [20, 50, 100, 250, 500]
    series = [
        ("bet_z2_1_collapsed", "Thm. 3 CAL-SWITCH-Bet ($|Z|=2, \\delta/7$)", PAL["navy"], "^", "-"),
        ("bet_z2_30_collapsed", "Thm. 3 CAL-SWITCH-Bet (Sim-30, $\\delta/210$)", PAL["teal"], "D", "-"),
        ("abstain_bet_30_collapsed", "ABSTAIN-Gate-Bet (Sim-30, $\\delta/30$)", PAL["sky"], "s", "--"),
        ("abstain_eb_1_collapsed", "Cor. 2.1 ABSTAIN-Gate-EmpBern ($L_1$)", PAL["amber"], "o", "-."),
        ("full_eb_26_collapsed", "Thm. 2 CAL-SWITCH-EmpBern (exact 26)", PAL["plum"], "v", ":"),
        ("full_eb_cons_collapsed", "Thm. 2 CAL-SWITCH-EmpBern (cons. 40)", PAL["vermilion"], "x", ":"),
    ]
    for ax, ls, ttl in [
        (ax1, "1.0", "(a) Bootstrap Resamples on Collapsed Verifier ($\\lambda=1.0$)"),
        (ax2, "2.0", "(b) Bootstrap Resamples on Collapsed Verifier ($\\lambda=2.0$)"),
    ]:
        all_g = []
        for key, lbl, col, mk, lstyle in series:
            gn = [ebc[ls][str(k)][key]["gain_over_OS_Gate"] for k in Ks]
            all_g.extend(gn)
            ax.plot(Ks, gn, marker=mk, color=col, ls=lstyle, lw=2.0, ms=5.8, label=lbl)
        ymax = max(max(all_g) * 1.48, 0.22)
        ty = 0.42 * ymax
        ax.axvline(50, color=PAL["slate"], ls=":", lw=1.2)
        ax.text(54.0, ty, "$K_{\\mathrm{cal}}=50$", fontsize=8, color=PAL["slate"], ha="left", va="center",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))
        ax.set_xscale("log")
        ax.set_xticks(Ks)
        ax.set_xticklabels([str(k) for k in Ks])
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.set_ylim(-0.04 * ymax, ymax)
        ax.set_xlabel("Bootstrap Calibration Resamples $K$ from $N=100$ (Single-Model $|M|=1$)")
        ax.set_ylabel("Certified Utility Gain over OS-Gate")
        ax.set_title(ttl)
        ax.legend(frameon=True, facecolor="white", framealpha=0.95, loc="upper left", fontsize=7.3)
    fig.tight_layout()
    save_fig(fig, fig_dir, "fig5_eb_activation_curves")

    # FIG 6: 30-Cell LOCO Audit + Math Verifier Transfer Ablation
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.45))
    loco = d["loco_prediction_transparent_30cells"]
    tasks = [("REP2_vs_SRShip_lam0", "REP2$-$SR-Ship\n($\\lambda=0$)"),
             ("REP2_vs_RED2_lam0", "REP2$-$RED2\n($\\lambda=0$)"),
             ("REP2_vs_RED2_lam1", "REP2$-$RED2\n($\\lambda=1$)")]
    meths = [("P_decomp", "P_decomp", PAL["vermilion"]),
             ("P_diag_eb", "P_diag_eb", PAL["amber"]),
             ("R1_model_pool", "R1_model", PAL["sky"]),
             ("R2_twoway_ols", "R2_ols", PAL["plum"]),
             ("R3_global_mean", "R3_global", PAL["navy"])]
    x = np.arange(len(tasks))
    w = 0.15
    for idx, (mk, mlbl, col) in enumerate(meths):
        vals = [loco[tk]["mae"][mk] for tk, _ in tasks]
        ax1.bar(x + (idx - 2) * w, vals, width=w, color=col, label=mlbl)
    ax1.set_xticks(x)
    ax1.set_xticklabels([tl for _, tl in tasks])
    ax1.set_ylabel("Leave-One-Cell-Out MAE (30 Cells)")
    ax1.set_title("(a) LOCO Scalar Gap Transfer Audit (Proposition 4)")
    ax1.legend(frameon=True, facecolor="white", framealpha=0.92, ncol=2, fontsize=7.4)

    mv = d["math_xfam_verifier_transfer_ablation"]
    cats = ["All 5 Other\nModels", "Same-Verifier\nPartner", "Cross-Verifier\nOnly", "OS-Gate\nBaseline", "RED-2\nBaseline"]
    kmap = ["tierB4_other5_models", "tierB4_same_verifier_partner_only", "tierB4_cross_verifier_only", "tierB4_OS_Gate", "tierB4_RED2"]
    x2 = np.arange(len(cats))
    v1 = [mv["1.0"][k] for k in kmap]
    v2 = [mv["2.0"][k] for k in kmap]
    ax2.bar(x2 - 0.18, v1, width=0.34, color=PAL["navy"], label="$\\lambda=1.0$")
    ax2.bar(x2 + 0.18, v2, width=0.34, color=PAL["vermilion"], label="$\\lambda=2.0$")
    def _r2(val):
        q = Decimal(str(val)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        if q == Decimal("0.00"):
            return "0.00"
        return f"+{q}" if q > 0 else f"{q}"
    for xi, y1, y2 in zip(x2, v1, v2):
        ax2.text(xi - 0.18, y1 + 0.008, _r2(y1), ha="center", va="bottom", fontsize=6.8, color=PAL["navy"])
        if y2 >= 0:
            ax2.text(xi + 0.18, y2 + 0.008, _r2(y2), ha="center", va="bottom", fontsize=6.8, color=PAL["vermilion"])
        else:
            ax2.text(xi + 0.18, y2 - 0.008, _r2(y2), ha="center", va="top", fontsize=6.8, color=PAL["vermilion"])
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, fontsize=8.0)
    ax2.set_ylabel("Out-of-Sample Utility $U_\\lambda$ (Math-xFam)")
    ax2.set_title("(b) Verifier-Transfer Ablation (Tier B Math, CV5)")
    ax2.axhline(0, color=PAL["light"], lw=0.8)
    all_mv = v1 + v2
    ymin_mv = min(0.0, min(all_mv) - 0.045)
    ymax_mv = max(max(all_mv) * 1.40, 0.40)
    ax2.set_ylim(ymin_mv, ymax_mv)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.94, loc="upper right", ncol=2, fontsize=7.6)
    fig.tight_layout()
    save_fig(fig, fig_dir, "fig6_loco_and_transfer")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--latex-dir", required=True)
    args = ap.parse_args()

    d = json.loads(Path(args.results).read_text())
    ldir = Path(args.latex_dir)
    write_macros(d, ldir / "macros_auto.tex", main_tex_path=ldir / "main.tex", extra_tex_paths=[ldir / "datasheet.tex"])
    write_tables(d, ldir / "tables")
    make_figures(d, ldir / "figures")
    print(f"GENERATED macros_auto.tex, 12 tables, and 6 PDF+PNG figures in {ldir}")


if __name__ == "__main__":
    main()
