# VeriRecover-Bench (v1.1.0)

Official benchmark archive, evaluation harness, and reproducible statistical scripts for:

**When to Repair, When to Redraw, and When to Abstain: Predictive Switching Theory, Error Laundering, and Adaptive Test-Time Recovery Under Imperfect Verifiers**  
Amir Shachar (Riskernel, Toronto, ON, Canada; `amir@riskernel.com`; ORCID `0009-0006-3659-0446`)

---

## Overview

`VeriRecover-Bench` (`v1.1.0`) pairs 3,000 multi-round test-time recovery trajectories across **6 language models from 4 vendors** and **5 real verifiable task suites** (500 independent gold-verified problem clusters):

1. `lcb_code`: LiveCodeBench v6 (2025 `stdin` algorithmic tasks; 26 easy, 25 medium, 49 hard). Verifier: public sample I/O tests; gold oracle: hidden private judge.
2. `bcb_code`: BigCodeBench-Instruct v0.1.4 (100 tasks with at least 4 `unittest` methods). Verifier: first `k=2` `unittest` methods, plus logged `k in {1, 2, 3}` verdicts; gold oracle: full `unittest` suite.
3. `pddl_explicit`: Planetarium explicit-initial-state planning (50 Blocksworld + 50 Gripper tasks). Verifier: deterministic V1-V3 s-expression checker; gold oracle: `planetarium.evaluate` graph isomorphism.
4. `math_xfam`: Olympiad Mathematics (60 AIME 2024/2025 problems + 40 non-overlapping Omni-MATH clean-integer problems, reported per subset). Verifier: strictly cross-vendor neural step verifier with strict fail-closed JSON parsing; gold oracle: deterministic exact integer answer equivalence.
5. `pddl_abstract`: Planetarium abstract-initial-state planning (50 Blocksworld + 50 Gripper disjoint tasks) as a pre-specified low-precision structural stress slice paired with the 4-suite `Healthy-4` slice.

## Two-Tier Data & Code Licensing

| Artifact | Scope | License |
|---|---|---|
| `release/verirecover_tier_a_cc_by_4.jsonl.gz` | 1,000 full raw trajectories from locally self-hosted open-weight models (`qwen2.5-7b-instruct` Apache-2.0, `phi-4-mini-instruct` MIT) | `CC-BY-4.0` (`release/LICENSE_TIER_A_CC_BY_4.txt`) |
| `release/verirecover_tier_b_eval_only.jsonl.gz` | 2,000 structured closed-API telemetry records (verdicts, strata, gold labels, tokens, latency, SHA-256 digests; zero raw completions) | Non-Commercial Evaluation-Only / No-Model-Training (`release/LICENSE_TIER_B_EVAL_ONLY.txt`) |
| `release/verirecover_eval/` and `scripts/` | Offline evaluation harness, theory verification, statistical pipeline, upstream revision-pinned fetcher | `Apache-2.0` (`release/verirecover_eval/LICENSE`) |
| `release/verirecover_ids_manifest.json` | Task IDs, frozen splits (`seed 20261127`), and immutable SHA-256 hashes (no third-party copyrighted prose) | Metadata / Verification Hashes |

## Offline Reproduction (Zero Network Required)

All tables, statistical tests (4,000 paired cluster bootstrap resamples, 100,000 paired cluster sign-flip permutations, Holm-14 and global Holm-56 adjustments), and figures in the paper reproduce completely offline from the released archives:

```bash
# 1. Verify cryptographic integrity of all released files
cd release && shasum -a 256 -c SHA256SUMS.txt && cd ..

# 2. Verify theoretical identities and bounds numerically
python3 scripts/verify_theory.py

# 3. Run the complete confirmatory analysis pipeline
python3 scripts/analyze_confirmatory.py --data-dir release --out outputs/confirmatory_results.json

# 4. Install and run the standalone Apache-2.0 evaluation harness
pip install -e release/verirecover_eval
verirecover-eval --tier-a release/verirecover_tier_a_cc_by_4.jsonl.gz \
                 --tier-b release/verirecover_tier_b_eval_only.jsonl.gz \
                 --verify-manifest release/verirecover_ids_manifest.json
```

Full proofs, protocol equations, verbatim prompts, full 30-cell metrics, dataset datasheet, and Croissant 1.0 metadata appear in [`datasheet.pdf`](datasheet.pdf) (Online Resource 1), [`REGISTRATION.md`](REGISTRATION.md), and [`release/croissant.json`](release/croissant.json).

## Version History (`v1.1.0` Confirmatory Math Regeneration, December 6, 2026)

- **Unified `math_xfam` Protocol & Strict Fail-Closed Verification:** All 600 `math_xfam` trajectories across all 6 models (Tier A MLX and Tier B API) were freshly regenerated under equalized generation token budgets (`max_tokens = 2,000`, `eff_max = 8,192` for `gemini-2.5-flash` thinking mode; verifier `max_tokens = 1,000` / `4,096`) and a strict fail-closed JSON parser (`0` fail-open fallbacks across all 3,000 trajectories). All 2,400 non-math trajectories (`lcb_code`, `bcb_code`, `pddl_explicit`, `pddl_abstract`) remain bit-identical to `v1.0.0`.
- **Headline `v1.1.0` Findings (`outputs/confirmatory_results.json`):**
  - Across all 5 suites ($n_D = 1,852$), diagnostic repair shows higher laundering recall than memoryless redraw (`6.70%` vs. `4.75%`, `+1.94 pp`, $p = 0.0057$), driven by Tier B API models (`10.21%` vs. `5.35%`, `+4.86 pp`, $p < 0.001$; `Clean-26` `8.40%` vs. `6.06%`, `+2.34 pp`, $p = 0.0083$; `NonFloor-23` `9.44%` vs. `7.36%`, `+2.08 pp`, $p = 0.0476$; `Clean-Matched Tier B` `11.73%` vs. `6.98%`, $p = 0.0006$; `Clean-Cells Tier B` `10.43%` vs. `5.53%`, $p < 0.001$; `Clean-Cells Pooled` `8.49%` vs. `6.21%`, $p = 0.0127$; `LCB+BCB` Tier B minus Tier A interaction `+7.30 pp`, $p = 0.0036$; `Healthy-4` is null at `5.98%` vs. `5.34%`, $p = 0.4545$), while Tier A local models invert (`2.49%` vs. `4.03%`, $p = 0.0590$). Crucially, `REP-2` achieves lower conditional post-recovery FDR (`25.4%` vs. `35.2%` pooled, `22.8%` vs. `28.0%` Tier B), whereas cross-vendor neural math critics exceed `74%` FDR (`11/3,825 = 0.29%` strict parse errors across unique evaluated steps; `11/2,722 = 0.40%` across live critic calls; `1,103/3,825 = 28.8%` pre-filter skips).
  - Calibration-scale trade-off & inference separation: on our sole independent confirmatory holdout `half5050` ($M_{\mathrm{test}}=250$, $K_{\mathrm{cal}}=50$), compact `|Z| in {1, 2}` (`SPLIT-EmpBayes+REP-Cell` `+0.3647` / `+0.2953` at `11.6%` fewer calls; `Shrink-Z2` `+0.3673` / `+0.3047`) matches hierarchical `|Z|=5` `CAL-SWITCH-Shrink` (`+0.3700` / `+0.2967`), concentrated in `Math-xFam` abstention without significantly beating `REP-2`. In exploratory overlapping 5-fold `cv5` ($K_{\mathrm{cal}}=80$/cell, `75%` shared calibration clusters) evaluated via Nadeau-Bengio corrected $t$-tests ($\mathrm{df}=4$), `|Z|=5` adds no significant gain over `|Z| in {1, 2}` ($p_{\mathrm{NB}} \ge 0.156$), while `Shrink` beats `REP-2` at $\lambda=2.0$ (`+0.0457`, $p_{\mathrm{NB}}=0.0476$; $\lambda=1.0$ $p_{\mathrm{NB}}=0.1717$).
  - Expectation Pareto safety vs. realized splits under simultaneous 30-cell control ($\delta/210$): post-registration `CAL-SWITCH-Bet` (`|Z|=2`) certifies at $K_{\mathrm{cal}}=50$ over `OS-Gate` (`+0.2300`, gain `+0.0247`, $p_{G56}=0.00056$ at $\lambda=2.0$; $\delta/7$: `+0.2533`, gain `+0.0480`; `0/30` realized `half5050` deficits across all $\lambda$), keeps `0/30` switches over `REP-2` at $K_{\mathrm{cal}}=50$ under $\delta/210$ (while per-cell $\delta/7$ reaches `+0.2707`, gain `+0.0047`), and reaches `+0.2410` in `cv5` ($\lambda=2.0$), while simultaneous $\delta/210$ `|Z|=1` `SPLIT-Bet+REP` and per-cell $\delta/7$ `CAL-SWITCH-Bet` beat `REP-2` (`+0.2587` vs. `+0.2400`, gain `+0.0187`, $p_{\mathrm{NB}}=0.0016$; `0/30` realized deficits, noting `1/30` finite-fold sampling deficit on three `cv5` `Bet(OSG)` slices).
- **Follow-Up Audits (`data/followups/`, `outputs/causal_bcb_k_summary.json`):** Exploratory 3-model live causal `k in {1, 3}` BigCodeBench re-prompting sweep (`qwen2.5-7b-instruct` reusing frozen Round-0 drafts, `gemini-3.1-flash-lite`, and `gemini-2.5-flash` at `eff_max = 2,400`; `600` trajectories, `phi-4-mini-instruct` MLX excluded due to execution timeout) shows `L_REP < L_RED` at $k=1$ (`7.27%` vs. `9.09%`, $p=0.7245$; Tier B `10.00%` vs. `8.33%`) and `0.00%` repair laundering at $k=3$ (`0.00%` vs. `3.01%`, $p=0.1246$, `4` nonzero clusters giving permutation floor `2/2^4 = 0.125`).
