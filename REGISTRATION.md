# Pre-Specified Confirmatory Protocol: VeriRecover-Bench (`verirecover-bench`)

- **Timestamp (Frozen Prior to Confirmatory Execution):** `2026-11-27T18:43:00Z`
- **Author:** Amir Shachar | Riskernel, Toronto, Canada | `amir@riskernel.com` | ORCID: `0009-0006-3659-0446`
- **Target Venue:** *Machine Learning* (Springer Nature, Traditional Subscription $0 APC, Single-Blind; venue label updated 2026-12-04 without altering any pre-registered split, hypothesis, manifest hash, or analysis rule)
- **Canonical 500-Problem Gold-Verified Manifest SHA-256:**
  - Execution Cache (`data/confirmatory/problems_manifest_full.jsonl`): `d86c1c207ed1e48a8a39e182d1b21f2ee5ef4c264f73c620d2c2f7f72f9de25c`
  - Public Redistributable ID/Hash Manifest (`release/verirecover_ids_manifest.json`): `c69b9d50e82529d623ac72133db7bd3a50e5bf306af0f18c16ff33b6f367f8a0`
- **Random Split Seed:** `20261127` (strictly stratified 50/50 problem-disjoint `cal` / `test` split: `K_cal = 50` and `K_test = 50` per suite -> `M_test = 250` unseen 5-suite test clusters, `M_test = 200` unseen `Healthy-4` test clusters; plus 5-fold problem-grouped CV `K = 500` / `K = 400`).

---

## 1. Pre-Specified 6-Model, 4-Vendor Roster & Licensing Boundaries
- **Tier A (Locally Self-Hosted Open-Weight Models; 100% Unrestricted `CC-BY-4.0` Full Raw Traces + Raw Diagnostics, Executed Locally via Apple MLX 4-bit on Apple M3 Max 48 GB, ZERO Third-Party API ToS):**
  1. `qwen2.5-7b-instruct` (`mlx-community/Qwen2.5-7B-Instruct-4bit`, Alibaba Qwen, `Apache-2.0` weights)
  2. `phi-4-mini-instruct` (`mlx-community/Phi-4-mini-instruct-4bit`, Microsoft Research, `MIT` weights)
  - *Pre-Completion Hardware Addendum (`2026-11-27T20:34Z`):* Initial 14B local runs (`qwen3:14b` / `phi4:14b`) projected >10h wall-clock on single M3 Max; prior to completing any Tier A cell or inspecting any confirmatory outcomes, Tier A was cleanly restarted from 0 on the exact same two non-Google open-weight vendors (`Apache-2.0` Alibaba Qwen2.5-7B-Instruct + `MIT` Microsoft Phi-4-mini-instruct) via uniform batched Apple MLX (`mlx-lm 0.32.2`, 4-bit) so all 1,000 Tier A trajectories follow one identical protocol.
  - *Tier A `math_xfam` Verifier Hygiene:* `phi-4-mini-instruct` verifies `qwen2.5-7b-instruct` and `qwen2.5-7b-instruct` verifies `phi-4-mini-instruct` locally, keeping Tier A `CC-BY-4.0` 100% free of third-party closed-API critique prose while maintaining strict cross-vendor verification.
- **Tier B (Proprietary API Models; Structured Evaluation-Only / No-Model-Training Telemetry + `Apache-2.0` `verirecover-eval` Harness):**
  3. `claude-haiku-4-5-20251001` (Anthropic), verified on `math_xfam` by `gemini-2.5-flash`
  4. `claude-sonnet-4-6` (Anthropic), verified on `math_xfam` by `gemini-2.5-flash`
  5. `gemini-3.1-flash-lite` (Google), verified on `math_xfam` by `claude-haiku-4-5-20251001`
  6. `gemini-2.5-flash` (Google), verified on `math_xfam` by `claude-haiku-4-5-20251001`

## 2. Pre-Specified 5-Regime Heterogeneous Suites (`500` Unique Problems x `6` Models = `3,000` Paired Trajectories)
1. **`lcb_code` (`LiveCodeBench v6`, 2025 `stdin`: 26 easy, 25 medium, 49 hard):** Public sample I/O tests ($V$, `0` LLM calls) vs private judge ($Y$). IDs + hashes + fetch script ONLY.
2. **`bcb_code` (`BigCodeBench-Instruct v0.1.4`, `>= 4` unittest methods):** First 2 `unittest` methods ($V$, `0` LLM calls) vs full `unittest` suite ($Y$), logging per-test outcomes on every attempt for pre-specified $k \in \{1, 2, 3\}$ visible-test strength ablation. `Apache-2.0`.
3. **`pddl_explicit` (`Planetarium`, 50 Blocksworld + 50 Gripper explicit-init, 20 to 30 objects):** S-expression `V1-V3` structural PDDL verifier (`r0 = 0.00`, `0` LLM calls) vs official `planetarium.evaluate` graph isomorphism ($Y$). `CC-BY-4.0` data / `BSD-3-Clause` code.
4. **`math_xfam` (`60` AIME 2024/2025 + `40` `Omni-MATH` clean-integer difficulty 4.0 to 6.5, ALWAYS reported per-subset):** Strictly cross-vendor two-sided noisy neural step-verifier ($V$, `1` LLM verifier call/check) vs exact integer gold ($Y$). IDs + answer hashes + fetch script ONLY for ALL math subsets.
5. **`pddl_abstract` (`Planetarium`, 50 Blocksworld + 50 Gripper abstract-init, 14 to 28 objects, disjoint gold PDDL from `pddl_explicit`):** Same s-expression `V1-V3` structural PDDL verifier vs official `planetarium.evaluate` graph isomorphism ($Y$), serving as the pre-specified low-precision / high-laundering structural-verifier stress regime inside the 5-suite pool (with 4-suite `Healthy-4` ALWAYS reported alongside).

## 3. Pre-Specified Utility, Action Space, Baselines & Primary Hypotheses
- **Strict Selective Utility:** $U_\lambda(\pi) = \Pr(A(\pi)=1, Y(\hat{y}_\pi)=1) - \lambda \Pr(A(\pi)=1, Y(\hat{y}_\pi)=0) \in [-\lambda, 1]$ for $\lambda \in \{0.0, 0.5, 1.0, 2.0\}$.
- **Fixed Observable Strata ($\mathcal{Z}$, fixed $|\mathcal{Z}| = 5$, zero gold labels):** `ACCEPTED`, `structural_syntax`, `assertion_semantic`, `incomplete_timeout`, `lowconf_reject`.
- **Action Space ($\mathcal{A}$, $|\mathcal{A}| = 8$):** $\mathcal{A}_{\text{acc}} = \{\text{OS-Gate}, \text{SR-Gate}, \text{ABSTAIN}\}$; $\mathcal{A}_{\text{rej}} = \{\text{OS-Gate}, \text{REP-2}, \text{RED-2}, \text{REP}\!\to\!\text{RED}, \text{RV-2}, \text{KEEP-SHIP}, \text{ABSTAIN}\}$.
- **Complete Pre-Specified Baseline Grid (`14` Baselines):**
  - 11 Fixed Baselines: `OS-Ship`, `OS-Gate`, `SR-Ship`, `SR-Gate`, `REP-1`, `REP-2`, `RV-2`, `RED-1`, `RED-2`, `REP->RED`, `ABSTAIN`.
  - Matched-Total-Cost Resampling Baseline: `RED-3` (`Best-of-3` verifier-gated memoryless redraw).
  - **`SPLIT-EB` (faithful black-box adaptation of Iyengar, `arXiv:2610.23255`):** Empirical-Bayes calibration allocator over the FULL non-repair resampling/verification action grid `{OS-Gate, RED-1, RED-2, RED-3, SR-Gate, ABSTAIN}` optimizing $U_\lambda$ directly per domain.
  - **`ARR-FixedPoint` (faithful black-box adaptation of Bilal et al., `arXiv:2610.28294`):** Revision-vs-resampling policy running `REP` round 1 and switching to fresh redraw `RED` on round 2 whenever diagnostic error class or output structure stagnates (fixed-point trigger without laundering penalty or selective abstention).
- **Pre-Specified Adaptive Controllers:**
  - `CAL-SWITCH-ZeroTgt` (same-domain cross-model transfer, zero target-model gold, zero hyperparameters)
  - `CAL-SWITCH-Shrink` (within-cell hierarchical empirical-Bayes, `m0 = 4.0`, `beta_shrink = 0.10`)
  - `CAL-SWITCH-EB` (exact problem-clustered Theorem 3 Maurer-Pontil gate, `|Z|=5`, `|A|=8`, `L = ln(4|Z||A|/delta)`)
  - `ABSTAIN-Gate-EB` (exact problem-clustered Corollary 3.1 one-sided binary safety gate on `ACCEPTED`, `B_abst = 1 + lam`, `L1 = ln(2/delta)` single-domain and `L1_D = ln(2D/delta)` simultaneous multi-domain)
- **Primary Pre-Specified Confirmatory Hypotheses (Problem-Clustered Bootstrap 95% CIs + Paired Cluster Sign-Flip Permutation Tests + Holm-Bonferroni Control):**
  - **H1 (Diagnostic Repair Laundering Amplification):** On weak partial unit tests (`bcb_code`) and strictly cross-vendor neural math verification (`math_xfam`), $L_{\text{REP}|D} > L_{\text{RED}|D}$, contrasted against stronger natural specs (`lcb_code`) and the $k \in \{1, 2, 3\}$ BigCodeBench visible-test ablation.
  - **H2 (Heterogeneous Multi-Regime Controller Dominance on Frozen `half5050` $M_{\text{test}} = 250$):** At $\lambda \in \{1.0, 2.0\}$, `CAL-SWITCH-ZeroTgt` strictly outperforms all fixed baselines plus `RED-3`, `SPLIT-EB`, and `ARR-FixedPoint` (Holm-adjusted $p < 0.05$) at strictly lower total LLM compute (`C_G + C_V`) than all multi-round and self-refine baselines, while reporting `Healthy-4` ($M_{\text{test}} = 200$ / `cv5` $K = 400$), `LODO`, and `math_xfam` same-verifier vs cross-verifier ablations transparently alongside.
  - **H3 (Problem-Clustered Zero-Slack Safety & Activation):** `ABSTAIN-Gate-EB` (Corollary 3.1) achieves `0` Pareto safety violations vs `OS-Gate` across all 5 suites on `test` while certifying abstention on collapsed-verifier strata where precision falls below $\lambda / (1 + \lambda)$ at $K_{\text{cal}} = 50$ independent problems/suite.
  - **H4 (LOCO Transfer Failure Audit):** Report all 3 LOCO scalar gap prediction tasks across all 5 predictors (`P_decomp`, `P_diag_eb`, `R1`, `R2`, `R3_global_mean`) uncensored for both MAE and sign accuracy.
