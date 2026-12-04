# VeriRecover-Bench (v1.0.0)

Official benchmark archive, evaluation harness, and reproducible statistical scripts for:

**When to Repair, When to Redraw, and When to Abstain: Predictive Switching Theory, Error Laundering, and Adaptive Test-Time Recovery Under Imperfect Verifiers**  
Amir Shachar (Riskernel, Toronto, Canada; `amir@riskernel.com`; ORCID `0009-0006-3659-0446`)

---

## Overview

`VeriRecover-Bench` (`v1.0.0`) pairs 3,000 multi-round test-time recovery trajectories across **6 language models from 4 vendors** and **5 real verifiable task suites** (500 independent gold-verified problem clusters):

1. `lcb_code`: LiveCodeBench v6 (2025 `stdin` algorithmic tasks; 26 easy, 25 medium, 49 hard). Verifier: public sample I/O tests; gold oracle: hidden private judge.
2. `bcb_code`: BigCodeBench-Instruct v0.1.4 (100 tasks with at least 4 `unittest` methods). Verifier: first `k=2` `unittest` methods, plus logged `k in {1, 2, 3}` verdicts; gold oracle: full `unittest` suite.
3. `pddl_explicit`: Planetarium explicit-initial-state planning (50 Blocksworld + 50 Gripper tasks). Verifier: deterministic V1-V3 s-expression checker; gold oracle: `planetarium.evaluate` graph isomorphism.
4. `math_xfam`: Olympiad Mathematics (60 AIME 2024/2025 problems + 40 non-overlapping Omni-MATH clean-integer problems, reported per subset). Verifier: cross-vendor neural step verifier; gold oracle: deterministic exact integer answer equivalence.
5. `pddl_abstract`: Planetarium abstract-initial-state planning (50 Blocksworld + 50 Gripper disjoint tasks) as a pre-specified low-precision structural stress slice paired with the 4-suite `Healthy-4` slice.

## Two-Tier Data & Code Licensing

| Artifact | Scope | License |
|---|---|---|
| `release/verirecover_tier_a_cc_by_4.jsonl.gz` | 1,000 full raw trajectories from locally self-hosted open-weight models (`qwen2.5-7b-instruct` Apache-2.0, `phi-4-mini-instruct` MIT) | `CC-BY-4.0` (`release/LICENSE_TIER_A_CC_BY_4.txt`) |
| `release/verirecover_tier_b_eval_only.jsonl.gz` | 2,000 structured closed-API telemetry records (verdicts, strata, gold labels, tokens, latency, SHA-256 digests; zero raw completions) | Non-Commercial Evaluation-Only / No-Model-Training (`release/LICENSE_TIER_B_EVAL_ONLY.txt`) |
| `release/verirecover_eval/` and `scripts/` | Offline evaluation harness, theory verification, statistical pipeline, upstream revision-pinned fetcher | `Apache-2.0` (`release/verirecover_eval/LICENSE`) |
| `release/verirecover_ids_manifest.json` | Task IDs, frozen splits (`seed 20261127`), and immutable SHA-256 hashes (no third-party copyrighted prose) | Metadata / Verification Hashes |

## Offline Reproduction (Zero Network Required)

All tables, statistical tests (4,000 paired cluster bootstrap resamples, 10,000 paired cluster sign-flip permutations, Holm-14 and global Holm-56 adjustments), and figures in the paper reproduce completely offline from the released archives:

```bash
# 1. Verify cryptographic integrity of all released files
cd release && shasum -a 256 -c SHA256SUMS.txt && cd ..

# 2. Verify theoretical identities and bounds numerically
python3 scripts/verify_theory.py

# 3. Install and run the standalone Apache-2.0 evaluation harness
pip install -e release/verirecover_eval
verirecover-eval --tier-a release/verirecover_tier_a_cc_by_4.jsonl.gz \
                 --tier-b release/verirecover_tier_b_eval_only.jsonl.gz \
                 --verify-manifest release/verirecover_ids_manifest.json
```

Full dataset documentation, pre-specified protocol freeze, and Croissant 1.0 metadata appear in [`datasheet.pdf`](datasheet.pdf), [`REGISTRATION.md`](REGISTRATION.md), and [`release/croissant.json`](release/croissant.json).

## Round 3 Updates (`CAL-SWITCH-Bet` & Follow-Up Audits)

- **Theorem 4 Exact Anytime/Order-Invariant Betting Gate (`CAL-SWITCH-Bet`):** Included in `scripts/analyze_confirmatory.py` and verified in `scripts/verify_theory.py` (`theorem_3b_betting_evalue`), achieving live zero-slack activation at $K_{\mathrm{cal}}=50$ under simultaneous 30-cell control ($\delta/210$).
- **Follow-Up Audits (`data/followups/`, `outputs/causal_bcb_k_summary.json`):** Causal `k in {1, 3}` BigCodeBench study across 3 models (`600` trajectories, structured outcome fields only; `phi-4-mini-instruct` MLX excluded due to execution timeout) via `scripts/run_causal_bcb_k_study.py`, plus extended-cap math verifier audit (`scripts/run_math_parser_audit.py`).
