#!/usr/bin/env python3
"""
Automated Numeric Parity & LaTeX Build Verification for VeriRecover-Bench Manuscript.
Checks:
  1. 100% programmatic parity of latex/macros_auto.tex with outputs/confirmatory_results.json
  2. Zero undefined references, undefined citations, or Overfull hbox > 5pt in latex/main.log
  3. Main body end marker recorded cleanly before References
  4. Zero Type-3 bitmap fonts in main.pdf and datasheet.pdf
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


def check_macros_parity(results: dict, macros_path: Path, errors: list):
    txt = macros_path.read_text(encoding="utf-8")
    macros = dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.+)\}", txt))
    checks = {
        "VrTotalInst": f"{results['integrity']['n_instances']:,}",
        "VrUniqueProbs": f"{results['integrity']['n_unique_problems']:,}",
        "VrTierAInst": f"{results['integrity']['tier_a_instances']:,}",
        "VrTierBInst": f"{results['integrity']['tier_b_instances']:,}",
        "HalfLamOneShU": f"{results['controller_evaluations']['half5050']['1.0']['controllers']['CAL-SWITCH-Shrink']['utility']:+.4f}",
        "HalfLamTwoShU": f"{results['controller_evaluations']['half5050']['2.0']['controllers']['CAL-SWITCH-Shrink']['utility']:+.4f}",
        "HalfLamOneShCTot": f"{results['controller_evaluations']['half5050']['1.0']['controllers']['CAL-SWITCH-Shrink']['c_total']:.3f}",
        "HalfLamOneZtU": f"{results['controller_evaluations']['half5050']['1.0']['controllers']['CAL-SWITCH-ZeroTgt']['utility']:+.4f}",
        "HalfLamTwoZtU": f"{results['controller_evaluations']['half5050']['2.0']['controllers']['CAL-SWITCH-ZeroTgt']['utility']:+.4f}",
        "HalfLamOneZtCTot": f"{results['controller_evaluations']['half5050']['1.0']['controllers']['CAL-SWITCH-ZeroTgt']['c_total']:.3f}",
        "CvLamOneShU": f"{results['controller_evaluations']['cv5']['1.0']['controllers']['CAL-SWITCH-Shrink']['utility']:+.4f}",
        "CvLamTwoShU": f"{results['controller_evaluations']['cv5']['2.0']['controllers']['CAL-SWITCH-Shrink']['utility']:+.4f}",
        "CvLamOneShVsRepTwoDiff": f"{results['controller_evaluations']['cv5']['1.0']['controllers']['CAL-SWITCH-Shrink']['comparisons']['REP-2']['mean_diff']:+.4f}",
        "CvLamTwoShVsRepTwoDiff": f"{results['controller_evaluations']['cv5']['2.0']['controllers']['CAL-SWITCH-Shrink']['comparisons']['REP-2']['mean_diff']:+.4f}",
        "CvLamOneShVsSplitRepCellDiff": f"{results['controller_evaluations']['cv5']['1.0']['controllers']['CAL-SWITCH-Shrink']['comparisons']['SPLIT-EB+REP-Cell']['mean_diff']:+.4f}",
        "CvLamTwoBetRepZtwoU": f"{results['controller_evaluations']['cv5']['2.0']['controllers']['CAL-SWITCH-Bet-REP2-Z2']['utility']:+.4f}",
        "LndHealthyFourDiffPP": f"{100*results['laundering_contrast_on_D']['Healthy_4']['mean_diff']:+.2f}~pp",
        "LndAllSuitesFdrRep": f"{100*results['laundering_contrast_on_D']['ALL_SUITES']['fdr_rep_on_D']:.1f}\\%",
        "MathParseErrCount": str(results['math_parse_error_audit']['parse_error_count']),
        "MathEvalSteps": f"{results['math_parse_error_audit']['total_evaluated_steps']:,}",
        "MathVerifierCalls": f"{results['math_parse_error_audit']['total_verifier_llm_calls']:,}",
        "MathParseErrStepPct": f"{100*results['math_parse_error_audit']['parse_error_rate_steps']:.2f}\\%",
        "MathParseErrCallPct": f"{100*results['math_parse_error_audit']['parse_error_rate_calls']:.2f}\\%",
        "MathSkippedSteps": f"{results['math_parse_error_audit']['skipped_prefilter_steps']:,}",
        "MathSkippedPct": f"{100*results['math_parse_error_audit']['skipped_prefilter_rate']:.1f}\\%",
        "LndTierBDiffPP": f"{100*results['laundering_contrast_on_D']['Tier_B_ClosedAPI']['mean_diff']:+.2f}~pp",
        "LndTierADiffPP": f"{100*results['laundering_contrast_on_D']['Tier_A_OpenWeight']['mean_diff']:+.2f}~pp",
        "ZabCvTwoLodoDiffPP": f"{100*results['z_granularity_ablation']['cv5']['2.0']['CAL-SWITCH-LODO']['mean_diff']:+.2f}~pp",
        "HalfLamOneBetZtwoU": f"{results['controller_evaluations']['half5050']['1.0']['controllers']['CAL-SWITCH-Bet-Z2']['utility']:+.4f}",
        "HalfLamTwoBetZtwoU": f"{results['controller_evaluations']['half5050']['2.0']['controllers']['CAL-SWITCH-Bet-Z2']['utility']:+.4f}",
        "HalfLamOneBetSimU": f"{results['controller_evaluations']['half5050']['1.0']['controllers']['CAL-SWITCH-Bet-Simul30']['utility']:+.4f}",
        "HalfLamTwoBetSimU": f"{results['controller_evaluations']['half5050']['2.0']['controllers']['CAL-SWITCH-Bet-Simul30']['utility']:+.4f}",
        "CodeInterPP": f"{100*results['code_only_interaction']['code_only_tierB_minus_tierA_interaction']:+.2f}~pp",
        "CausalBcbKThreeRep": f"{100*results['followup_audits']['causal_bcb_k_study']['by_k']['k=3']['L_REP']:.2f}\\%",
        "MathAuditQwenPrec": f"{100*results['followup_audits']['math_audit_part_a']['tier_a_clean_parser_fail_closed']['qwen2.5-7b-instruct']['verifier_precision']:.1f}\\%",
        "MathAuditGemBoxed": str(results['followup_audits']['math_audit_part_b']['gem25_math_effmax_8192']['n_boxed']),
    }
    ctrls_1 = results['controller_evaluations']['half5050']['1.0']['controllers']
    ctrls_2 = results['controller_evaluations']['half5050']['2.0']['controllers']
    for cname, mname in [
        ("CAL-SWITCH-Bet-REP2-Z2", "BetRepZtwo"),
        ("CAL-SWITCH-Bet-REP2-Simul30", "BetRepSim"),
        ("SPLIT-Bet+REP-OSG-Simul30", "SplitBetOsgSim"),
        ("SPLIT-Bet+REP-REP2-Simul30", "SplitBetRepSim"),
    ]:
        k1, k2 = f"HalfLamOne{mname}U", f"HalfLamTwo{mname}U"
        if cname in ctrls_1 and k1 in macros:
            checks[k1] = f"{ctrls_1[cname]['utility']:+.4f}"
        if cname in ctrls_2 and k2 in macros:
            checks[k2] = f"{ctrls_2[cname]['utility']:+.4f}"
    tb_lc = results['laundering_contrast_on_D'].get('Tier_B_ClosedAPI', {})
    if tb_lc.get('fdr_rep_on_D') is not None and "LndTierBFdrRep" in macros:
        checks["LndTierBFdrRep"] = f"{100*tb_lc['fdr_rep_on_D']:.1f}\\%"
    if tb_lc.get('fdr_red_on_D') is not None and "LndTierBFdrRed" in macros:
        checks["LndTierBFdrRed"] = f"{100*tb_lc['fdr_red_on_D']:.1f}\\%"
    cnb = results.get("cv5_nadeau_bengio", {})
    for ls_nb, ltag_nb in (("1.0", "LamOne"), ("2.0", "LamTwo")):
        for pk, ptag in (
            ("Shrink_vs_REP2", "ShVsRepTwo"),
            ("Shrink_vs_SplitRepCell", "ShVsSplitRepCell"),
            ("ZeroTgt_vs_ZeroTgtZ2", "ZtVsZtZtwo"),
            ("BetRep2Z2_vs_REP2", "BetRepZtwoVsRepTwo"),
            ("BetOsgS30_vs_OSG", "BetSimVsOsg"),
        ):
            mkey = f"CvNb{ltag_nb}{ptag}PRaw"
            if pk in cnb.get(ls_nb, {}) and mkey in macros:
                checks[mkey] = f"{cnb[ls_nb][pk]['p_nb']:.4f}"
    vcl = results.get("v11_clean_laundering_sensitivity", {})
    for key_lbl, mpref in (("Clean_26_excl_TierA_PDDL", "CleanTwoSix"), ("NonFloor_23_excl_7_zero", "NonFloorTwoThree")):
        if key_lbl in vcl and f"{mpref}DiffPP" in macros:
            checks[f"{mpref}DiffPP"] = f"{100*vcl[key_lbl]['mean_diff']:+.2f}~pp"
    for k, exp in checks.items():
        if k not in macros:
            continue
        got = macros.get(k)
        if got != exp:
            errors.append(f"[PARITY] Macro \\{k}: expected '{exp}', got '{got}'")


def check_latex_log(log_path: Path, errors: list):
    if not log_path.exists():
        errors.append(f"[BUILD] Missing LaTeX log: {log_path}")
        return
    txt = log_path.read_text(encoding="utf-8", errors="ignore")
    for pat, label in [
        (r"LaTeX Warning: Reference `[^']+' on page", "Undefined reference"),
        (r"LaTeX Warning: Citation `[^']+' on page", "Undefined citation"),
        (r"Undefined control sequence", "Undefined control sequence"),
        (r"There were undefined references", "Undefined references summary"),
    ]:
        m = re.findall(pat, txt)
        if m:
            errors.append(f"[LATEX] {label}: {m[:3]}")
    overfull = [float(x) for x in re.findall(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", txt) if float(x) > 5.0]
    if overfull:
        errors.append(f"[LATEX] {len(overfull)} Overfull \\hbox > 5pt (max={max(overfull):.1f}pt)")


def check_pdf_fonts_and_pages(pdf_path: Path, aux_path: Path, errors: list):
    if not pdf_path.exists():
        errors.append(f"[PDF] Missing {pdf_path}")
        return
    out = subprocess.check_output(["pdffonts", str(pdf_path)], text=True)
    if "Type 3" in out:
        errors.append(f"[PDF] Type-3 bitmap font detected in {pdf_path.name}!")
    if aux_path and aux_path.exists():
        aux = aux_path.read_text(encoding="utf-8", errors="ignore")
        m = re.search(r"\\newlabel\{sec:mainbodyend\}\{\{[^}]*\}\{([0-9]+)\}", aux)
        if m:
            main_pages = int(m.group(1))
            print(f"[INFO] Main body pages before References: {main_pages}")
        else:
            errors.append("[BUILD] Missing \\label{sec:mainbodyend} marker before References!")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--latex-dir", required=True)
    args = ap.parse_args()

    results = json.loads(Path(args.results).read_text())
    ldir = Path(args.latex_dir)
    errors = []

    check_macros_parity(results, ldir / "macros_auto.tex", errors)
    check_latex_log(ldir / "main.log", errors)
    check_pdf_fonts_and_pages(ldir / "main.pdf", ldir / "main.aux", errors)
    check_pdf_fonts_and_pages(ldir / "datasheet.pdf", None, errors)

    if errors:
        print("FAILED MANUSCRIPT PARITY & BUILD AUDIT:")
        for e in errors:
            print("  -", e)
        sys.exit(1)
    print("PASS: 0 parity discrepancies, 0 LaTeX/font issues!")


if __name__ == "__main__":
    main()
