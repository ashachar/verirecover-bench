#!/usr/bin/env python3
"""
Confirmatory Statistical Analysis & JSON Freezer for VeriRecover-Bench.
Reads either the released compressed archives (`verirecover_tier_a_cc_by_4.jsonl.gz` and
`verirecover_tier_b_eval_only.jsonl.gz`, auto-detected in `--data-dir` or passed via
`--tier-a` / `--tier-b`) or the 6 per-model `traces_<model>.jsonl` files (3,000 paired
multi-round trajectories across 6 models x 5 suites x 100 unique problems = 500 independent
problem clusters) and writes the single source of truth `outputs/confirmatory_results.json`.

Strictly follows pre-registered `REGISTRATION.md`:
  - Uses frozen manifest `split_5050` ('cal'/'test') and `cv5_fold` (0..4), zero re-randomization
  - Zero-loophole selective-prediction utility U_lambda(pi) = Pr(A=1, Y=1) - lambda * Pr(A=1, Y=0)
  - Full 14 baselines (11 fixed + RED-3 + SPLIT-EB [full non-repair grid] + ARR-FixedPoint)
  - Full 4 adaptive/certified controllers (CAL-SWITCH-ZeroTgt, CAL-SWITCH-Shrink, ABSTAIN-Gate-EB
    [single-domain L1 and simultaneous 5-domain L1_D], CAL-SWITCH-EB [conservative 40-pair & exact 26-pair])
    plus transparent LODO (zero target-domain gold) and math_xfam verifier-transfer ablations
  - Complete dual compute accounting: C_G, C_V, C_Tot, generator+verifier tokens, and wall-clock ms
  - Problem-clustered bootstrap 95% CIs (4,000 resamples) + paired cluster sign-flip permutation
    tests (100,000 permutations) + per-lambda Holm-14 and global Holm-56 adjustments
  - Complete BigCodeBench k in {1, 2, 3} visible-test ablation, per-subset math_xfam breakdown
    (AIME 2024/2025 vs Omni-MATH), per-domain PDDL breakdown (blocksworld vs gripper), Healthy-4
    slice, Tier A vs Tier B slice, and 30-cell transparent LOCO audit.
"""
import argparse
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

NEURAL_VERIFIER_SUITES = {"math_xfam"}
ALL_STRATA_FIXED = (
    "ACCEPTED",
    "structural_syntax",
    "assertion_semantic",
    "incomplete_timeout",
    "lowconf_reject",
)
ACC_ACTIONS = ("OS-Gate", "SR-Gate", "ABSTAIN")
REJ_ACTIONS = ("OS-Gate", "REP-2", "RED-2", "REP->RED", "RV-2", "KEEP-SHIP", "ABSTAIN")
ALL_ACTIONS = tuple(sorted(set(ACC_ACTIONS + REJ_ACTIONS)))  # 8 actions
SPLIT_EB_GRID = ("OS-Gate", "RED-1", "RED-2", "RED-3", "SR-Gate", "ABSTAIN")  # full non-repair baseline grid
SPLIT_EB_REP_GRID = ("OS-Gate", "SR-Gate", "REP-1", "REP-2", "RV-2", "RED-1", "RED-2", "RED-3", "REP->RED", "ABSTAIN")  # post-hoc full standalone grid incl. repair
FIXED_BASELINES = (
    "OS-Ship", "OS-Gate", "SR-Ship", "SR-Gate",
    "REP-1", "REP-2", "RV-2", "RED-1", "RED-2", "RED-3",
    "REP->RED", "ARR-FixedPoint", "ABSTAIN",
)
ALL_14_BASELINES = (
    "OS-Ship", "OS-Gate", "SR-Ship", "SR-Gate",
    "REP-1", "REP-2", "RV-2", "RED-1", "RED-2", "RED-3",
    "REP->RED", "ARR-FixedPoint", "SPLIT-EB", "ABSTAIN",
)
LAMBDAS = (0.0, 0.5, 1.0, 2.0)

MODEL_ORDER = (
    "qwen2.5-7b-instruct",
    "phi-4-mini-instruct",
    "claude-haiku-4-5",
    "claude-sonnet-4-6",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash",
)
SUITE_ORDER = (
    "lcb_code",
    "bcb_code",
    "pddl_explicit",
    "math_xfam",
    "pddl_abstract",
)


def _iter_jsonl(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load_traces(data_dir: Path | None = None, tier_a: Path | None = None, tier_b: Path | None = None, expected_models=MODEL_ORDER):
    rows = []
    seen = {}
    api_err_skipped = 0
    missing_ygold = 0

    source_paths = []
    if tier_a is not None or tier_b is not None:
        if tier_a is None or tier_b is None:
            raise ValueError("Provide both --tier-a and --tier-b together.")
        source_paths = [Path(tier_a), Path(tier_b)]
    elif data_dir is not None:
        cand_a = data_dir / "verirecover_tier_a_cc_by_4.jsonl.gz"
        cand_b = data_dir / "verirecover_tier_b_eval_only.jsonl.gz"
        if cand_a.exists() and cand_b.exists():
            source_paths = [cand_a, cand_b]
        else:
            for m in expected_models:
                safe = m.replace(":", "_")
                p = data_dir / f"traces_{safe}.jsonl"
                if not p.exists():
                    raise FileNotFoundError(
                        f"Missing trace file: {p} (nor released archives {cand_a.name} & {cand_b.name} in {data_dir})"
                    )
                source_paths.append(p)
    else:
        raise ValueError("Either data_dir or (--tier-a and --tier-b) must be specified.")

    for p in source_paths:
        if not p.exists():
            raise FileNotFoundError(f"Missing trace archive: {p}")
        for r in _iter_jsonl(p):
            if not r.get("os", {}).get("ok"):
                api_err_skipped += 1
                continue
            k = (r["model"], r["suite"], r["task_id"])
            seen[k] = r
    for k in sorted(seen.keys()):
        r = seen[k]
        # Verify y_gold present on every step
        for f in ("os", "sr1", "rep_then_red", "arr_fixed_point"):
            if r.get(f, {}).get("y_gold") is None:
                missing_ygold += 1
        for f in ("rep", "rv", "red"):
            for st in r.get(f, []):
                if st.get("y_gold") is None:
                    missing_ygold += 1
        rows.append(r)
    return rows, api_err_skipped, missing_ygold


def step_tok_lat(step, include_verifier=True):
    gt = int(step.get("prompt_tokens", 0) or 0) + int(step.get("completion_tokens", 0) or 0)
    gl = float(step.get("latency_ms", 0.0) or 0.0)
    vt = int(step.get("v_tokens", 0) or 0) if include_verifier else 0
    vl = float(step.get("v_latency_ms", 0.0) or 0.0) if include_verifier else 0.0
    return gt + vt, gl + vl


def outcome(rec, policy, conditional=False):
    """
    Zero-loophole selective-prediction outcome with exact dual compute, token, and latency accounting.
    Returns (shipped, y_correct_shipped, wrong_shipped, c_g, c_v, tokens, latency_ms).
    Conservative-to-baselines compute convention:
      - Standalone ABSTAIN charges (0, 0, 0, 0.0); conditional ABSTAIN inside CAL-SWITCH charges os + V(os).
      - Standalone SR-Gate charges os(no V) + sr1(with V); conditional SR-Gate charges os(with V) + sr1(with V).
    """
    os_d = rec["os"]
    is_nv = 1 if rec["suite"] in NEURAL_VERIFIER_SUITES else 0

    if policy == "ABSTAIN":
        if conditional:
            tok, lat = step_tok_lat(os_d, include_verifier=True)
            return 0, 0, 0, 1, is_nv, tok, lat
        return 0, 0, 0, 0, 0, 0, 0.0

    if policy == "OS-Ship":
        y = int(bool(os_d["y_gold"]))
        tok, lat = step_tok_lat(os_d, include_verifier=False)
        return 1, y, 1 - y, 1, 0, tok, lat

    if policy == "KEEP-SHIP":
        y = int(bool(os_d["y_gold"]))
        tok, lat = step_tok_lat(os_d, include_verifier=True)
        return 1, y, 1 - y, 1, is_nv, tok, lat

    if policy == "OS-Gate":
        tok, lat = step_tok_lat(os_d, include_verifier=True)
        if os_d["v_pass"]:
            y = int(bool(os_d["y_gold"]))
            return 1, y, 1 - y, 1, is_nv, tok, lat
        return 0, 0, 0, 1, is_nv, tok, lat

    if policy == "SR-Ship":
        d = rec["sr1"]
        y = int(bool(d["y_gold"]))
        t0, l0 = step_tok_lat(os_d, include_verifier=False)
        t1, l1 = step_tok_lat(d, include_verifier=False)
        return 1, y, 1 - y, 2, 0, t0 + t1, l0 + l1

    if policy == "SR-Gate":
        d = rec["sr1"]
        t0, l0 = step_tok_lat(os_d, include_verifier=conditional)
        t1, l1 = step_tok_lat(d, include_verifier=True)
        cv_cost = (2 * is_nv) if conditional else is_nv
        if d["v_pass"]:
            y = int(bool(d["y_gold"]))
            return 1, y, 1 - y, 2, cv_cost, t0 + t1, l0 + l1
        return 0, 0, 0, 2, cv_cost, t0 + t1, l0 + l1

    # Verifier-gated recovery arms: retain y0 immediately if V(y0)=1
    t0, l0 = step_tok_lat(os_d, include_verifier=True)
    if os_d["v_pass"]:
        y = int(bool(os_d["y_gold"]))
        return 1, y, 1 - y, 1, is_nv, t0, l0

    def _trace_arm(steps, max_rounds):
        used = steps[:max_rounds]
        tok, lat = t0, l0
        final = used[0]
        rounds_run = 0
        for st in used:
            st_t, st_l = step_tok_lat(st, include_verifier=True)
            tok += st_t
            lat += st_l
            rounds_run += 1
            final = st
            if st["v_pass"]:
                break
        a = int(bool(final["v_pass"]))
        y = int(bool(a and final["y_gold"]))
        return a, y, a - y, 1 + rounds_run, (1 + rounds_run) * is_nv, tok, lat

    if policy == "REP-1":
        return _trace_arm(rec["rep"], 1)
    if policy == "REP-2":
        return _trace_arm(rec["rep"], 2)
    if policy == "RV-2":
        return _trace_arm(rec["rv"], 2)
    if policy == "RED-1":
        return _trace_arm(rec["red"], 1)
    if policy == "RED-2":
        return _trace_arm(rec["red"], 2)
    if policy == "RED-3":
        return _trace_arm(rec["red"], 3)

    if policy == "REP->RED":
        r1 = rec["rep"][0]
        t1, l1 = step_tok_lat(r1, include_verifier=True)
        if r1["v_pass"]:
            y = int(bool(r1["y_gold"]))
            return 1, y, 1 - y, 2, 2 * is_nv, t0 + t1, l0 + l1
        d2 = rec["red"][0]
        t2, l2 = step_tok_lat(d2, include_verifier=True)
        a = int(bool(d2["v_pass"]))
        y = int(bool(a and d2["y_gold"]))
        return a, y, a - y, 3, 3 * is_nv, t0 + t1 + t2, l0 + l1 + l2

    if policy == "ARR-FixedPoint":
        r1 = rec["rep"][0]
        t1, l1 = step_tok_lat(r1, include_verifier=True)
        if r1["v_pass"]:
            y = int(bool(r1["y_gold"]))
            return 1, y, 1 - y, 2, 2 * is_nv, t0 + t1, l0 + l1
        stagnated = (
            r1.get("err_class") == os_d.get("err_class")
            or r1.get("output_sha256") == os_d.get("output_sha256")
        )
        d2 = rec["red"][0] if stagnated else rec["rep"][-1]
        t2, l2 = step_tok_lat(d2, include_verifier=True)
        a = int(bool(d2["v_pass"]))
        y = int(bool(a and d2["y_gold"]))
        return a, y, a - y, 3, 3 * is_nv, t0 + t1 + t2, l0 + l1 + l2

    raise ValueError(f"Unknown policy: {policy}")


def utility(rec, policy, lam=0.0, conditional=False):
    _, yc, ws, *_ = outcome(rec, policy, conditional=conditional)
    return yc - lam * ws


def coarse_state(rec):
    """Fixed 5-stratum observable verifier-side partition Z (|Z|=5, ZERO gold labels)."""
    os_d = rec["os"]
    if os_d["v_pass"]:
        return "ACCEPTED"
    ecls = os_d.get("err_class", "other")
    if rec["suite"] in NEURAL_VERIFIER_SUITES and float(os_d.get("v_conf", 0.85)) < 0.80:
        return "lowconf_reject"
    if ecls in ("syntax_runtime", "v1_schema", "v2_grounding"):
        return "structural_syntax"
    if ecls in ("incomplete", "timeout", "parse_error"):
        return "incomplete_timeout"
    return "assertion_semantic"


def binary_state(rec):
    """Binary 2-stratum partition Z_2 (ACCEPTED vs REJECTED only, |Z|=2 ablation)."""
    return "ACCEPTED" if rec["os"]["v_pass"] else "REJECTED"


def cluster_paired_stats(rows, vals_a, vals_b, B_boot=4000, B_perm=100000, seed=20261127):
    """
    Problem-clustered paired inference targeting the exact instance-weighted estimand:
      - Ratio cluster bootstrap: sum_{k in B*} S_k / sum_{k in B*} W_k
      - Weighted cluster sign-flip permutation: sum_k eps_k S_k / sum_k W_k
    When all clusters have equal weight W_k (e.g., all 6 models per cluster), this reduces
    identically to unweighted cluster-mean inference while eliminating estimand mismatches
    on unbalanced D-subsets.
    """
    cluster_diffs = defaultdict(list)
    for r, va, vb in zip(rows, vals_a, vals_b):
        cluster_diffs[(r["suite"], r["task_id"])].append(float(va) - float(vb))
    c_keys = sorted(cluster_diffs.keys())
    c_sums = np.array([float(np.sum(cluster_diffs[k])) for k in c_keys], dtype=float)
    c_weights = np.array([float(len(cluster_diffs[k])) for k in c_keys], dtype=float)
    c_means = c_sums / np.maximum(c_weights, 1.0)
    n_c = len(c_keys)
    total_w = float(c_weights.sum())
    point = float(c_sums.sum() / total_w) if total_w > 0 else 0.0
    c_point = float(c_means.mean()) if n_c > 0 else 0.0
    c_sd = float(c_means.std(ddof=1)) if n_c > 1 else 0.0

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_c, size=(B_boot, n_c))
    b_means = c_sums[idx].sum(axis=1) / np.maximum(c_weights[idx].sum(axis=1), 1.0)
    lo, hi = np.percentile(b_means, [2.5, 97.5])

    ge_cnt = 0
    chunk = 25000
    for start in range(0, B_perm, chunk):
        m = min(chunk, B_perm - start)
        signs = (rng.integers(0, 2, size=(m, n_c), dtype=np.int8) * 2 - 1).astype(float)
        perm_means = (signs @ c_sums) / max(total_w, 1.0)
        ge_cnt += int(np.sum(np.abs(perm_means) >= abs(point) - 1e-12))
    p_perm = float((1 + ge_cnt) / (B_perm + 1))

    n_nz = int(np.sum(np.abs(c_sums) > 1e-12))
    perm_floor = round(min(1.0, 2.0 / (2 ** min(n_nz, 50))), 6) if n_nz > 0 else 1.0

    return {
        "mean_diff": round(point, 4),
        "cluster_mean_diff": round(c_point, 4),
        "n_clusters": n_c,
        "n_nonzero_clusters": n_nz,
        "perm_floor_exact": perm_floor,
        "cluster_sd": round(c_sd, 4),
        "ci95_cluster": [round(float(lo), 4), round(float(hi), 4)],
        "p_perm_cluster": round(p_perm, 6),
    }


def apply_holm(p_dict):
    items = sorted(p_dict.items(), key=lambda x: x[1])
    m = len(items)
    out = {}
    rmax = 0.0
    for rank, (k, pv) in enumerate(items):
        adj = min(1.0, pv * (m - rank))
        rmax = max(rmax, adj)
        out[k] = round(rmax, 6)
    return out


_BET_GRID_FRACS = np.linspace(0.05, 0.95, 19)


def betting_evalue_certifies(Ds, lo: float, hi: float, alpha: float) -> bool:
    """
    Order-invariant finite-sample mixture betting E-value test (Theorem 3).
    Given i.i.d. cluster means Ds bounded in [lo, hi], tests H0: E[D] <= 0.
    Uses 3-branch piecewise rule:
      1) u <= 0 (hi <= 0): E_K := 0 -> False
      2) l >= 0 (m0 = 0): E_K := inf iff max(Ds) > 0 else 0
      3) m0 in (0, 1): uniform convex mixture over 19 fixed nonnegative test martingales
    """
    if len(Ds) == 0 or hi <= 0.0:
        return False
    rng = hi - lo
    if rng <= 1e-12:
        return False
    D_arr = np.asarray(Ds, dtype=float)
    X = (D_arr - lo) / rng
    m0 = (0.0 - lo) / rng
    if m0 <= 1e-12:
        return bool(np.any(D_arr > 1e-12))
    if m0 >= 1.0 - 1e-12:
        return False
    vals = []
    for lg in (_BET_GRID_FRACS / m0):
        terms = 1.0 + lg * (X - m0)
        if np.all(terms > 0.0):
            vals.append(float(np.sum(np.log(terms))))
        else:
            vals.append(-1e18)
    mx = max(vals)
    if mx < -1e10:
        return False
    log_E = mx + math.log(sum(math.exp(v - mx) for v in vals) / len(vals))
    return log_E >= math.log(1.0 / alpha)


def select_shrink_action(c, s, cands, st_key, c_map, d_map, cell_u, pi0, m0, beta_shrink, R):
    """Select hierarchical empirical-Bayes Shrink action for cell c=(model,suite), stratum st_key."""
    if st_key == "ACCEPTED":
        sa = pi0
    else:
        sa = pi0
        if any(cell_u[c][a] for a in cands):
            sa = max(cands, key=lambda a: float(np.mean(cell_u[c][a])) if cell_u[c][a] else -1e9)

    def _sc(a):
        cs = c_map[(c, st_key)][a]
        ds = d_map[(s, st_key)][a]
        gl = cell_u[c][a] if st_key != "ACCEPTED" else ds
        g_m = float(np.mean(gl)) if gl else 0.0
        d_m = float(np.mean(ds)) if ds else g_m
        prior = (len(ds) * d_m + m0 * g_m) / (len(ds) + m0)
        mu = (len(cs) * float(np.mean(cs)) + m0 * prior) / (len(cs) + m0) if cs else prior
        obs = cs if len(cs) >= 3 else (ds if len(ds) >= 3 else gl)
        sd = float(np.std(obs, ddof=1)) if len(obs) >= 2 else (0.5 * R)
        pen = 0.0 if a == sa else beta_shrink * sd / math.sqrt(len(cs) + 0.5 * len(ds) + 1.0)
        return mu - pen

    b_a, b_v = sa, _sc(sa)
    for a in cands:
        sc = _sc(a)
        if sc > b_v:
            b_v, b_a = sc, a
    return b_a


def eval_all_policies_and_controllers(rows, lam=0.0, split_mode="half5050", pi0="OS-Gate", delta=0.05, m0=4.0, beta_shrink=0.10, strata=ALL_STRATA_FIXED, state_fn=coarse_state):
    """
    Uses strictly PRE-REGISTERED frozen manifest splits:
      - split_mode='half5050': train on split_5050=='cal' (K_cal=50/suite), evaluate on split_5050=='test' (K_test=50/suite)
      - split_mode='cv5'     : problem-grouped 5-fold CV using frozen cv5_fold in {0..4}
    Evaluates:
      - All 13 fixed policies + SPLIT-EB (full non-repair grid over {OS-Gate, RED-1, RED-2, RED-3, SR-Gate, ABSTAIN})
      - CAL-SWITCH-ZeroTgt (same-domain cross-model transfer, zero target-model gold)
      - CAL-SWITCH-Shrink (within-cell hierarchical empirical-Bayes)
      - CAL-SWITCH-LODO (leave-one-domain-out transfer, zero target-domain gold)
      - ABSTAIN-Gate-EB (Corollary 2.1 single-domain L1 = ln(2/delta))
      - ABSTAIN-Gate-EB-Simul (Corollary 2.1 simultaneous D=5 domains L1_D = ln(2D/delta))
      - CAL-SWITCH-EB (Theorem 2 conservative 40-pair L = ln(4*|Z|*|A|/delta))
      - CAL-SWITCH-EB-Exact26 (Theorem 2 exact 26 constrained non-pi0 pairs L = ln(4*26/delta))
    """
    R = 1.0 + lam
    B_D = 2.0 * R
    B_abst = R
    D_suites = len(SUITE_ORDER)

    L_cons = math.log(4.0 * len(ALL_STRATA_FIXED) * len(ALL_ACTIONS) / delta)  # 4*5*8 = 160
    # Exact constrained non-pi0 pairs: ACCEPTED has 2 non-pi0 (SR-Gate, ABSTAIN); 4 rej strata x 6 non-pi0 = 24 -> total 26!
    L_exact26 = math.log(4.0 * 26.0 / delta)
    L_abst_1 = math.log(2.0 / delta)
    L_abst_D = math.log(2.0 * D_suites / delta)

    if split_mode == "half5050":
        folds = [("cal", "test")]
    elif split_mode == "cv5":
        folds = [(f"not_{k}", k) for k in range(5)]
    else:
        raise ValueError(split_mode)

    ctrl_names = (
        "CAL-SWITCH-ZeroTgt",
        "CAL-SWITCH-ZeroTgt+EB",
        "CAL-SWITCH-ZeroTgt+Bet",
        "CAL-SWITCH-Shrink",
        "CAL-SWITCH-Shrink-Z2",
        "CAL-SWITCH-LODO",
        "ABSTAIN-Gate-EB",
        "ABSTAIN-Gate-EB-Simul",
        "ABSTAIN-Gate-EB-Cell",
        "ABSTAIN-Gate-EmpBern-Simul30",
        "ABSTAIN-Gate-Bet-Simul30",
        "CAL-SWITCH-EB",
        "CAL-SWITCH-EB-Exact26",
        "CAL-SWITCH-EB-Tight",
        "CAL-SWITCH-Bet-Z2",
        "CAL-SWITCH-Bet-Simul30",
        "CAL-SWITCH-Bet-REP2-Z2",
        "CAL-SWITCH-Bet-REP2-Simul30",
        "SPLIT-Bet+REP-OSG-Simul30",
        "SPLIT-Bet+REP-REP2-Simul30",
        "SPLIT-EB",
        "SPLIT-EB+REP",
        "SPLIT-EB+REP-Cell",
    )
    res_map = {
        nm: {"y": [], "ws": [], "u": [], "cg": [], "cv": [], "tok": [], "lat": [], "acts": []}
        for nm in ctrl_names
    }
    eval_idx = []
    abstain_decisions_cal = {}  # track per-suite certified decisions on half5050

    for f_tr, f_te in folds:
        if split_mode == "half5050":
            tr_idx = [i for i, r in enumerate(rows) if r["split_5050"] == "cal"]
            te_idx = [i for i, r in enumerate(rows) if r["split_5050"] == "test"]
        else:
            tr_idx = [i for i, r in enumerate(rows) if r["cv5_fold"] != f_te]
            te_idx = [i for i, r in enumerate(rows) if r["cv5_fold"] == f_te]

        tr_by_suite = defaultdict(list)
        for i in tr_idx:
            tr_by_suite[rows[i]["suite"]].append(i)

        # (A) Fit SPLIT-EB per suite over FULL non-repair grid {OS-Gate, RED-1, RED-2, RED-3, SR-Gate, ABSTAIN}
        # Empirical-Bayes per-suite policy maximizing expected U_lambda on calibration split (shrunk toward pooled prior m=4)
        global_grid_u = {a: float(np.mean([utility(rows[i], a, lam) for i in tr_idx])) for a in SPLIT_EB_GRID}
        split_eb_dom = {}
        for s, idxs in tr_by_suite.items():
            best_a, best_v = "OS-Gate", -1e9
            for a in SPLIT_EB_GRID:
                vals = [utility(rows[i], a, lam) for i in idxs]
                eb_mu = (len(vals) * float(np.mean(vals)) + m0 * global_grid_u[a]) / (len(vals) + m0)
                if eb_mu > best_v:
                    best_v = eb_mu
                    best_a = a
            split_eb_dom[s] = best_a

        # (A2) Post-hoc full standalone grid incl. repair (SPLIT-EB+REP, |Z|=1)
        global_grid_rep_u = {a: float(np.mean([utility(rows[i], a, lam) for i in tr_idx])) for a in SPLIT_EB_REP_GRID}
        split_eb_rep_dom = {}
        for s, idxs in tr_by_suite.items():
            best_ar, best_vr = "OS-Gate", -1e9
            for a in SPLIT_EB_REP_GRID:
                vals = [utility(rows[i], a, lam) for i in idxs]
                eb_mu = (len(vals) * float(np.mean(vals)) + m0 * global_grid_rep_u[a]) / (len(vals) + m0)
                if eb_mu > best_vr:
                    best_vr = eb_mu
                    best_ar = a
            split_eb_rep_dom[s] = best_ar

        # (B) Fit Problem-Clustered Theorem 2 CAL-SWITCH-EB (cons & exact26) and Corollary 2.1 ABSTAIN-Gate-EB (1-dom & D-dom)
        eb_cons_dom, eb_26_dom = {}, {}
        abst_1_dom, abst_D_dom = {}, {}
        for s, idxs in tr_by_suite.items():
            cl_map = defaultdict(list)
            for i in idxs:
                cl_map[rows[i]["task_id"]].append(i)
            cl_keys = sorted(cl_map.keys())
            K_cl = len(cl_keys)

            dom_cons, dom_26 = {}, {}
            for st in strata:
                cands = ACC_ACTIONS if st == "ACCEPTED" else REJ_ACTIONS
                best_c, lcb_c = pi0, 0.0
                best_26, lcb_26 = pi0, 0.0
                if K_cl >= 2:
                    for a in cands:
                        if a == pi0:
                            continue
                        D_cl = np.array([
                            float(np.mean([
                                (utility(rows[i], a, lam) - utility(rows[i], pi0, lam)) if state_fn(rows[i]) == st else 0.0
                                for i in cl_map[tid]
                            ]))
                            for tid in cl_keys
                        ], dtype=float)
                        mu = float(D_cl.mean())
                        var = float(D_cl.var(ddof=1))
                        rad_c = math.sqrt(2.0 * var * L_cons / K_cl) + (7.0 * B_D * L_cons) / (3.0 * (K_cl - 1))
                        rad_26 = math.sqrt(2.0 * var * L_exact26 / K_cl) + (7.0 * B_D * L_exact26) / (3.0 * (K_cl - 1))
                        if mu - rad_c > lcb_c:
                            lcb_c, best_c = mu - rad_c, a
                        if mu - rad_26 > lcb_26:
                            lcb_26, best_26 = mu - rad_26, a
                dom_cons[st] = best_c
                dom_26[st] = best_26
            eb_cons_dom[s] = dom_cons
            eb_26_dom[s] = dom_26

            # Corollary 2.1 ABSTAIN-Gate-EB on ACCEPTED (exact range B_abst = 1 + lam)
            D_ab = np.array([
                float(np.mean([
                    (0.0 - utility(rows[i], pi0, lam)) if state_fn(rows[i]) == "ACCEPTED" else 0.0
                    for i in cl_map[tid]
                ]))
                for tid in cl_keys
            ], dtype=float)
            mu_ab = float(D_ab.mean())
            var_ab = float(D_ab.var(ddof=1)) if K_cl >= 2 else 0.0
            rad_1 = math.sqrt(2.0 * var_ab * L_abst_1 / K_cl) + (7.0 * B_abst * L_abst_1) / (3.0 * max(K_cl - 1, 1))
            rad_D = math.sqrt(2.0 * var_ab * L_abst_D / K_cl) + (7.0 * B_abst * L_abst_D) / (3.0 * max(K_cl - 1, 1))
            abst_1_dom[s] = "ABSTAIN" if (mu_ab - rad_1 > 0.0) else pi0
            abst_D_dom[s] = "ABSTAIN" if (mu_ab - rad_D > 0.0) else pi0
            if split_mode == "half5050":
                abstain_decisions_cal[s] = {
                    "K_cal": K_cl,
                    "mean_D_ab": round(mu_ab, 4),
                    "sd_D_ab": round(math.sqrt(var_ab), 4),
                    "lcb_single_dom": round(mu_ab - rad_1, 4),
                    "lcb_simul_5dom": round(mu_ab - rad_D, 4),
                    "action_single_dom": abst_1_dom[s],
                    "action_simul_5dom": abst_D_dom[s],
                    "cal_switch_eb_cons_accepted": dom_cons["ACCEPTED"],
                    "cal_switch_eb_exact26_accepted": dom_26["ACCEPTED"],
                }

        # (B2) Per-cell (|M|=1): Corollary 2.1 ABSTAIN-Gate-EB, Tightened |Z|=2 Maurer-Pontil EB,
        #      Exact Theorem 3 Betting E-Value Gates (delta/7 single-deploy & delta/210 Simul-30, plus ABSTAIN-Gate-Bet Simul-30),
        #      and fair Per-Cell |Z|=1 SPLIT-EB+REP
        tr_by_cell = defaultdict(list)
        for i in tr_idx:
            tr_by_cell[(rows[i]["model"], rows[i]["suite"])].append(i)
        dom_full_rep_u = defaultdict(lambda: defaultdict(list))
        for i in tr_idx:
            for a in SPLIT_EB_REP_GRID:
                dom_full_rep_u[rows[i]["suite"]][a].append(utility(rows[i], a, lam))
        abst_cell = {}
        abst_eb_30_cell = {}
        abst_bet_30_cell = {}
        eb_tight_cell = {}
        bet_z2_cell = {}
        bet_sim30_cell = {}
        bet_rep2_z2_cell = {}
        bet_rep2_sim30_cell = {}
        split_bet_osg_sim30_cell = {}
        split_bet_rep2_sim30_cell = {}
        split_eb_rep_cell = {}
        L_tight_mp = math.log(2.0 * 7.0 / delta)  # 1-sided safety over M_eff=7 binary pairs
        L_abst_30_cell = math.log(2.0 * 30.0 / delta)  # Corollary 2.1 simultaneous 30-cell control
        for (m, s), idxs in tr_by_cell.items():
            # Fair per-cell |Z|=1 SPLIT-EB+REP (shrunk toward domain mean with m0=4.0, zero stratum context)
            best_c_sr, best_c_srv = pi0, -1e9
            for a in SPLIT_EB_REP_GRID:
                cvals = [utility(rows[i], a, lam) for i in idxs]
                dvals = dom_full_rep_u[s][a]
                dm = float(np.mean(dvals)) if dvals else 0.0
                cm = (len(cvals) * float(np.mean(cvals)) + m0 * dm) / (len(cvals) + m0)
                if cm > best_c_srv:
                    best_c_srv, best_c_sr = cm, a
            split_eb_rep_cell[(m, s)] = best_c_sr

            D_c = np.array([
                (0.0 - utility(rows[i], pi0, lam)) if state_fn(rows[i]) == "ACCEPTED" else 0.0
                for i in idxs
            ], dtype=float)
            Kc = len(D_c)
            mu_c = float(D_c.mean())
            var_c = float(D_c.var(ddof=1)) if Kc >= 2 else 0.0
            rad_c1 = math.sqrt(2.0 * var_c * L_abst_1 / max(Kc, 1)) + (7.0 * B_abst * L_abst_1) / (3.0 * max(Kc - 1, 1))
            rad_c30 = math.sqrt(2.0 * var_c * L_abst_30_cell / max(Kc, 1)) + (7.0 * B_abst * L_abst_30_cell) / (3.0 * max(Kc - 1, 1))
            abst_cell[(m, s)] = "ABSTAIN" if (mu_c - rad_c1 > 0.0) else pi0
            abst_eb_30_cell[(m, s)] = "ABSTAIN" if (mu_c - rad_c30 > 0.0) else pi0
            abst_bet_30_cell[(m, s)] = "ABSTAIN" if betting_evalue_certifies(D_c, -1.0, lam, delta / 30.0) else pi0

            eb_tight_cell[(m, s)] = {}
            bet_z2_cell[(m, s)] = {}
            bet_sim30_cell[(m, s)] = {}
            bet_rep2_z2_cell[(m, s)] = {}
            bet_rep2_sim30_cell[(m, s)] = {}
            for st_bin in ("ACCEPTED", "REJECTED"):
                cands_b = ACC_ACTIONS if st_bin == "ACCEPTED" else REJ_ACTIONS
                bt, lbt = pi0, 0.0
                bb1, mub1 = pi0, 0.0
                bb30, mub30 = pi0, 0.0
                for a in cands_b:
                    if a == pi0 or (st_bin != "ACCEPTED" and a == "ABSTAIN"):
                        continue
                    if st_bin == "ACCEPTED" and a == "ABSTAIN":
                        lo, hi, B_za = -1.0, lam, R
                    elif st_bin == "ACCEPTED" and a == "SR-Gate":
                        lo, hi, B_za = -R, R, 2.0 * R
                    else:
                        lo, hi, B_za = -lam, 1.0, R
                    Db = np.array([
                        (utility(rows[i], a, lam) - utility(rows[i], pi0, lam))
                        if (("ACCEPTED" if rows[i]["os"]["v_pass"] else "REJECTED") == st_bin) else 0.0
                        for i in idxs
                    ], dtype=float)
                    mub = float(Db.mean())
                    vb = float(Db.var(ddof=1)) if Kc >= 2 else 0.0
                    rad_t = math.sqrt(2.0 * vb * L_tight_mp / max(Kc, 1)) + (7.0 * B_za * L_tight_mp) / (3.0 * max(Kc - 1, 1))
                    if mub - rad_t > lbt:
                        lbt, bt = mub - rad_t, a
                    if betting_evalue_certifies(Db, lo, hi, delta / 7.0) and mub > mub1:
                        mub1, bb1 = mub, a
                    if betting_evalue_certifies(Db, lo, hi, delta / 210.0) and mub > mub30:
                        mub30, bb30 = mub, a
                eb_tight_cell[(m, s)][st_bin] = bt
                bet_z2_cell[(m, s)][st_bin] = bb1
                bet_sim30_cell[(m, s)][st_bin] = bb30

                # General incumbent pi0_r = "REP-2" (Theorem 3 generalized; M_eff = 7 per cell -> delta/7 & delta/210)
                cands_r2 = ["SR-Gate", "ABSTAIN"] if st_bin == "ACCEPTED" else ["OS-Gate", "RED-2", "REP->RED", "RV-2", "KEEP-SHIP"]
                br1, mur1 = "REP-2", 0.0
                br30, mur30 = "REP-2", 0.0
                for a in cands_r2:
                    if (st_bin == "ACCEPTED" and a == "ABSTAIN") or (st_bin == "REJECTED" and a == "OS-Gate"):
                        lo_r, hi_r = -1.0, lam
                    else:
                        lo_r, hi_r = -R, R
                    Dr = np.array([
                        (utility(rows[i], a, lam) - utility(rows[i], "REP-2", lam))
                        if (("ACCEPTED" if rows[i]["os"]["v_pass"] else "REJECTED") == st_bin) else 0.0
                        for i in idxs
                    ], dtype=float)
                    mur = float(Dr.mean())
                    if betting_evalue_certifies(Dr, lo_r, hi_r, delta / 7.0) and mur > mur1:
                        mur1, br1 = mur, a
                    if betting_evalue_certifies(Dr, lo_r, hi_r, delta / 210.0) and mur > mur30:
                        mur30, br30 = mur, a
                bet_rep2_z2_cell[(m, s)][st_bin] = br1
                bet_rep2_sim30_cell[(m, s)][st_bin] = br30

            # Apples-to-apples |Z|=1 non-contextual Theorem 3 betting comparators (delta/210)
            s_osg_act, s_osg_mu = pi0, 0.0
            for a in ("SR-Gate", "REP-2", "RED-2", "REP->RED", "RV-2", "KEEP-SHIP", "ABSTAIN"):
                lo_s, hi_s = (-1.0, lam) if a == "ABSTAIN" else ((-R, R) if a == "SR-Gate" else (-lam, 1.0))
                Ds_1 = np.array([utility(rows[i], a, lam) - utility(rows[i], pi0, lam) for i in idxs], dtype=float)
                mus_1 = float(Ds_1.mean())
                if betting_evalue_certifies(Ds_1, lo_s, hi_s, delta / 210.0) and mus_1 > s_osg_mu:
                    s_osg_mu, s_osg_act = mus_1, a
            split_bet_osg_sim30_cell[(m, s)] = s_osg_act

            s_rep2_act, s_rep2_mu = "REP-2", 0.0
            for a in ("OS-Gate", "SR-Gate", "RED-2", "REP->RED", "RV-2", "KEEP-SHIP", "ABSTAIN"):
                lo_s2, hi_s2 = (-1.0, lam) if a in ("ABSTAIN", "OS-Gate") else (-R, R)
                Ds_2 = np.array([utility(rows[i], a, lam) - utility(rows[i], "REP-2", lam) for i in idxs], dtype=float)
                mus_2 = float(Ds_2.mean())
                if betting_evalue_certifies(Ds_2, lo_s2, hi_s2, delta / 210.0) and mus_2 > s_rep2_mu:
                    s_rep2_mu, s_rep2_act = mus_2, a
            split_bet_rep2_sim30_cell[(m, s)] = s_rep2_act

            if split_mode == "half5050":
                abstain_decisions_cal[f"cell::{m}|{s}"] = {
                    "K_cal": Kc,
                    "mean_D_ab": round(mu_c, 4),
                    "sd_D_ab": round(math.sqrt(var_c), 4),
                    "lcb_single_cell": round(mu_c - rad_c1, 4),
                    "action": abst_cell[(m, s)],
                    "action_bet_simul30": abst_bet_30_cell[(m, s)],
                    "bet_z2_policies": dict(bet_z2_cell[(m, s)]),
                    "bet_simul30_policies": dict(bet_sim30_cell[(m, s)]),
                }

        # (C) Precompute lookup tables for Shrink (|Z|=5 and |Z|=2), ZeroTgt, and LODO
        cell_st_u = defaultdict(lambda: defaultdict(list))
        dom_st_u = defaultdict(lambda: defaultdict(list))
        cell_st_u_z2 = defaultdict(lambda: defaultdict(list))
        dom_st_u_z2 = defaultdict(lambda: defaultdict(list))
        cell_u = defaultdict(lambda: defaultdict(list))
        mod_dom_st_u = defaultdict(lambda: defaultdict(list))
        for i in tr_idx:
            r = rows[i]
            c = (r["model"], r["suite"])
            st = state_fn(r)
            st2 = "ACCEPTED" if r["os"]["v_pass"] else "REJECTED"
            cands = ACC_ACTIONS if st == "ACCEPTED" else REJ_ACTIONS
            for a in cands:
                u = utility(r, a, lam)
                cell_st_u[(c, st)][a].append(u)
                dom_st_u[(r["suite"], st)][a].append(u)
                cell_st_u_z2[(c, st2)][a].append(u)
                dom_st_u_z2[(r["suite"], st2)][a].append(u)
                mod_dom_st_u[(r["suite"], r["model"], st)][a].append(u)
                if st != "ACCEPTED":
                    cell_u[c][a].append(u)

        # Precompute LODO action per (target_suite, st) using strictly OTHER 4 suites in tr_idx
        lodo_pol = {}
        for tgt_s in SUITE_ORDER:
            for st in strata:
                cands = ACC_ACTIONS if st == "ACCEPTED" else REJ_ACTIONS
                best_a, best_v = pi0, -1e9
                for a in cands:
                    vals = []
                    for s2 in SUITE_ORDER:
                        if s2 != tgt_s:
                            vals.extend(dom_st_u[(s2, st)].get(a, []))
                    mv = float(np.mean(vals)) if vals else -1e9
                    if mv > best_v:
                        best_v = mv
                        best_a = a
                lodo_pol[(tgt_s, st)] = best_a

        # Evaluate strictly on held-out te_idx
        for i in te_idx:
            r = rows[i]
            s = r["suite"]
            c = (r["model"], s)
            st = state_fn(r)
            cands = ACC_ACTIONS if st == "ACCEPTED" else REJ_ACTIONS
            eval_idx.append(i)

            # 1. ZeroTgt (other models in same suite)
            best_zt, best_zt_v = pi0, -1e9
            for a in cands:
                vals = []
                for m2 in MODEL_ORDER:
                    if m2 != r["model"]:
                        vals.extend(mod_dom_st_u[(s, m2, st)].get(a, []))
                mv = float(np.mean(vals)) if vals else -1e9
                if mv > best_zt_v:
                    best_zt_v, best_zt = mv, a

            # 2. Shrink (hierarchical empirical-Bayes, both |Z|=5 and binary |Z|=2)
            best_sh = select_shrink_action(c, s, cands, st, cell_st_u, dom_st_u, cell_u, pi0, m0, beta_shrink, R)
            st_bin = "ACCEPTED" if r["os"]["v_pass"] else "REJECTED"
            best_sh_z2 = select_shrink_action(c, s, cands, st_bin, cell_st_u_z2, dom_st_u_z2, cell_u, pi0, m0, beta_shrink, R)

            # 3. LODO
            act_lodo = lodo_pol[(s, st)]

            # 4. Certified Gates (Maurer-Pontil + Theorem 3 Betting E-Value Gates)
            act_ab1 = abst_1_dom[s] if st == "ACCEPTED" else pi0
            act_abD = abst_D_dom[s] if st == "ACCEPTED" else pi0
            act_abC = abst_cell[(r["model"], s)] if st == "ACCEPTED" else pi0
            act_ab_eb30 = abst_eb_30_cell[(r["model"], s)] if st == "ACCEPTED" else pi0
            act_ab_bet30 = abst_bet_30_cell[(r["model"], s)] if st == "ACCEPTED" else pi0
            act_ebc = eb_cons_dom[s][st]
            act_eb26 = eb_26_dom[s][st]
            act_eb_tight = eb_tight_cell[(r["model"], s)][st_bin]
            act_bet_z2 = bet_z2_cell[(r["model"], s)][st_bin]
            act_bet_sim30 = bet_sim30_cell[(r["model"], s)][st_bin]
            act_bet_rep2_z2 = bet_rep2_z2_cell[(r["model"], s)][st_bin]
            act_bet_rep2_sim30 = bet_rep2_sim30_cell[(r["model"], s)][st_bin]

            # 5. SPLIT-EB, SPLIT-EB+REP (domain & per-cell |Z|=1), SPLIT-Bet+REP (|Z|=1), and hybrid ZeroTgt
            act_split = split_eb_dom[s]
            act_split_rep = split_eb_rep_dom[s]
            act_split_rep_cell = split_eb_rep_cell[(r["model"], s)]
            act_split_bet_osg = split_bet_osg_sim30_cell[(r["model"], s)]
            act_split_bet_rep2 = split_bet_rep2_sim30_cell[(r["model"], s)]
            act_zt_eb = "ABSTAIN" if (st == "ACCEPTED" and abst_cell[(r["model"], s)] == "ABSTAIN") else best_zt
            act_zt_bet = "ABSTAIN" if (st == "ACCEPTED" and abst_bet_30_cell[(r["model"], s)] == "ABSTAIN") else best_zt

            pairs = [
                ("CAL-SWITCH-ZeroTgt", best_zt, True),
                ("CAL-SWITCH-ZeroTgt+EB", act_zt_eb, True),
                ("CAL-SWITCH-ZeroTgt+Bet", act_zt_bet, True),
                ("CAL-SWITCH-Shrink", best_sh, True),
                ("CAL-SWITCH-Shrink-Z2", best_sh_z2, True),
                ("CAL-SWITCH-LODO", act_lodo, True),
                ("ABSTAIN-Gate-EB", act_ab1, True),
                ("ABSTAIN-Gate-EB-Simul", act_abD, True),
                ("ABSTAIN-Gate-EB-Cell", act_abC, True),
                ("ABSTAIN-Gate-EmpBern-Simul30", act_ab_eb30, True),
                ("ABSTAIN-Gate-Bet-Simul30", act_ab_bet30, True),
                ("CAL-SWITCH-EB", act_ebc, True),
                ("CAL-SWITCH-EB-Exact26", act_eb26, True),
                ("CAL-SWITCH-EB-Tight", act_eb_tight, True),
                ("CAL-SWITCH-Bet-Z2", act_bet_z2, True),
                ("CAL-SWITCH-Bet-Simul30", act_bet_sim30, True),
                ("CAL-SWITCH-Bet-REP2-Z2", act_bet_rep2_z2, True),
                ("CAL-SWITCH-Bet-REP2-Simul30", act_bet_rep2_sim30, True),
                ("SPLIT-Bet+REP-OSG-Simul30", act_split_bet_osg, False),
                ("SPLIT-Bet+REP-REP2-Simul30", act_split_bet_rep2, False),
                ("SPLIT-EB", act_split, False),
                ("SPLIT-EB+REP", act_split_rep, False),
                ("SPLIT-EB+REP-Cell", act_split_rep_cell, False),
            ]
            for nm, act, is_cond in pairs:
                _, yc, ws, cg, cv, tok, lat = outcome(r, act, conditional=is_cond)
                res_map[nm]["y"].append(yc)
                res_map[nm]["ws"].append(ws)
                res_map[nm]["u"].append(yc - lam * ws)
                res_map[nm]["cg"].append(cg)
                res_map[nm]["cv"].append(cv)
                res_map[nm]["tok"].append(tok)
                res_map[nm]["lat"].append(lat)
                res_map[nm]["acts"].append(act)

    eval_rows = [rows[i] for i in eval_idx]
    return eval_rows, res_map, abstain_decisions_cal


def summarize_vec(d):
    return {
        "acc_shipped": round(float(np.mean(d["y"])), 4),
        "wrong_shipped": round(float(np.mean(d["ws"])), 4),
        "utility": round(float(np.mean(d["u"])), 4),
        "c_g": round(float(np.mean(d["cg"])), 3),
        "c_v": round(float(np.mean(d["cv"])), 3),
        "c_total": round(float(np.mean(d["cg"])) + float(np.mean(d["cv"])), 3),
        "mean_tokens": round(float(np.mean(d["tok"])), 1),
        "mean_latency_ms": round(float(np.mean(d["lat"])), 1),
    }


def eval_bcb_k_ablation(rows):
    """
    Controlled BigCodeBench visible-test strength ablation for k in {1, 2, 3}.
    Computes partition masses, verifier precision, and REP-2 vs RED-2 laundering on D_k
    using logged per-step (v_k1, v_k2, v_k3, y_gold) across all 600 bcb_code trajectories.
    """
    bcb = [r for r in rows if r["suite"] == "bcb_code"]
    out = {}
    for k in (1, 2, 3):
        vk = f"v_k{k}"
        c0 = float(np.mean([bool(r["os"][vk]) and bool(r["os"]["y_gold"]) for r in bcb]))
        u0 = float(np.mean([bool(r["os"][vk]) and not bool(r["os"]["y_gold"]) for r in bcb]))
        d0 = float(np.mean([not bool(r["os"][vk]) and not bool(r["os"]["y_gold"]) for r in bcb]))
        r0 = float(np.mean([not bool(r["os"][vk]) and bool(r["os"]["y_gold"]) for r in bcb]))
        prec = c0 / (c0 + u0) if (c0 + u0) > 0 else 0.0
        # For rejected errors under k: note rep/red trajectories were run when v_k2 was False;
        # we report BOTH (a) full D_k where recovery exists (exact for k=2; for k=1,3 conditioned on os rejected under v_k2 & v_k),
        # AND (b) exact fixed-D2 set evaluated under verifier threshold v_k1/v_k2/v_k3 so candidate trajectories are 100% matched!
        d2_sub = [r for r in bcb if not bool(r["os"]["v_k2"]) and not bool(r["os"]["y_gold"])]
        def _launder_under_k(steps, max_r):
            for st in steps[:max_r]:
                if bool(st[vk]):
                    return 0 if bool(st["y_gold"]) else 1
            return 0
        lr_d2 = [_launder_under_k(r["rep"], 2) for r in d2_sub]
        ld_d2 = [_launder_under_k(r["red"], 2) for r in d2_sub]
        st_d2 = cluster_paired_stats(d2_sub, lr_d2, ld_d2)
        out[f"k={k}"] = {
            "k_visible_tests": k,
            "n_instances": len(bcb),
            "c0": round(c0, 4),
            "u0": round(u0, 4),
            "d0": round(d0, 4),
            "r0": round(r0, 4),
            "verifier_precision": round(prec, 4),
            "matched_D2_n": len(d2_sub),
            "L_REP_under_vk": round(float(np.mean(lr_d2)), 4),
            "L_RED_under_vk": round(float(np.mean(ld_d2)), 4),
            **st_d2,
        }
    return out


def eval_loco_transparent(rows, target_pair=("REP-2", "SR-Ship"), lam=0.0):
    A, B = target_pair
    by_cell = defaultdict(list)
    for r in rows:
        by_cell[(r["model"], r["suite"])].append(r)
    cells = sorted(by_cell.keys())
    models = sorted({m for m, _ in cells})
    suites = sorted({s for _, s in cells})
    obs_map = {c: float(np.mean([utility(r, A, lam) - utility(r, B, lam) for r in rs])) for c, rs in by_cell.items()}

    methods = ("P_decomp", "P_diag_eb", "R1_model_pool", "R2_twoway_ols", "R3_global_mean")
    errs = {m: [] for m in methods}
    signs = {m: [] for m in methods}
    per_cell = []

    for tgt in cells:
        tm, td = tgt
        others = [c for c in cells if c != tgt]
        same_dom = [c for c in others if c[1] == td]
        same_mod = [c for c in others if c[0] == tm]
        src_dom = same_dom if same_dom else others

        acc_src = [utility(r, A, lam) - utility(r, B, lam) for c in src_dom for r in by_cell[c] if r["os"]["v_pass"]]
        rej_src = [utility(r, A, lam) - utility(r, B, lam) for c in src_dom for r in by_cell[c] if not r["os"]["v_pass"]]
        g_acc = float(np.mean(acc_src)) if acc_src else 0.0
        g_rej = float(np.mean(rej_src)) if rej_src else 0.0
        va = float(np.mean([r["os"]["v_pass"] for r in by_cell[tgt]]))
        p_dec = va * g_acc + (1.0 - va) * g_rej

        g_glob = float(np.mean([obs_map[c] for c in others]))
        st_src = defaultdict(list)
        for c in src_dom:
            for r in by_cell[c]:
                st_src[coarse_state(r)].append(utility(r, A, lam) - utility(r, B, lam))
        p_diag_vals = []
        for r in by_cell[tgt]:
            st = coarse_state(r)
            vs = st_src.get(st, [])
            mu_st = (len(vs) * float(np.mean(vs)) + 8.0 * g_glob) / (len(vs) + 8.0) if vs else g_glob
            p_diag_vals.append(mu_st)
        p_diag = float(np.mean(p_diag_vals))

        r1 = float(np.mean([obs_map[c] for c in same_mod])) if same_mod else g_glob
        X, y = [], []
        for c in others:
            X.append([1.0] + [1.0 if c[0] == m else 0.0 for m in models[1:]] + [1.0 if c[1] == d else 0.0 for d in suites[1:]])
            y.append(obs_map[c])
        coef, *_ = np.linalg.lstsq(np.array(X), np.array(y), rcond=None)
        xt = np.array([1.0] + [1.0 if tm == m else 0.0 for m in models[1:]] + [1.0 if td == d else 0.0 for d in suites[1:]])
        r2 = float(xt @ coef)
        r3 = g_glob

        obs = obs_map[tgt]
        preds = {"P_decomp": p_dec, "P_diag_eb": p_diag, "R1_model_pool": r1, "R2_twoway_ols": r2, "R3_global_mean": r3}
        for k, v in preds.items():
            errs[k].append(abs(v - obs))
            signs[k].append(int((v >= 0 and obs >= 0) or (v < 0 and obs < 0)))
        per_cell.append({"cell": f"{tm}|{td}", "obs": round(obs, 4), **{k: round(v, 4) for k, v in preds.items()}})

    return {
        "pair": f"{A} - {B}",
        "lambda": lam,
        "n_cells": len(cells),
        "mae": {k: round(float(np.mean(v)), 4) for k, v in errs.items()},
        "sign_acc": {k: round(float(np.mean(v)), 4) for k, v in signs.items()},
        "per_cell": per_cell,
    }


def eval_eb_bootstrap_curve(rows, lam_eb=2.0, delta=0.05, trials_eb=600, seed=20261127):
    """
    Whole-problem bootstrap activation & safety curve across K in {20, 50, 100, 250, 500}
    independent problems for single-model (|M|=1) deployment:
      - Organically collapsed verifier cell: qwen2.5-7b-instruct | math_xfam (real verifier precision = 12%!)
      - Other 29 cells averaged (non-collapsed healthy/moderate verifiers: verifying 0% false abstention & 100% safety!)
    Evaluates both lam=1.0 and lam=2.0 for Corollary 2.1 ABSTAIN-Gate-EB (1-cell L1 and 30-cell simultaneous L30)
    and Theorem 2 CAL-SWITCH-EB (conservative 40-pair and exact 26-pair).
    """
    out_by_lam = {}
    for lam_v in (1.0, 2.0):
        rng = np.random.default_rng(seed + int(lam_v * 100))
        R = 1.0 + lam_v
        B_D = 2.0 * R
        B_abst = R
        L_cons = math.log(4.0 * len(ALL_STRATA_FIXED) * len(ALL_ACTIONS) / delta)
        L_26 = math.log(4.0 * 26.0 / delta)
        L_abst_1 = math.log(2.0 / delta)
        L_abst_30 = math.log(2.0 * 30.0 / delta)

        by_cell = defaultdict(list)
        for r in rows:
            by_cell[(r["model"], r["suite"])].append(r)

        precomp = {}
        for ck, crs in sorted(by_cell.items()):
            u_pi0 = float(np.mean([utility(r, "OS-Gate", lam_v) for r in crs]))
            st_u_pop, st_sw_pop, D_cl = {}, {}, {}
            for st in ALL_STRATA_FIXED:
                st_rows = [r for r in crs if coarse_state(r) == st]
                cands = ACC_ACTIONS if st == "ACCEPTED" else REJ_ACTIONS
                st_u_pop[st], st_sw_pop[st], D_cl[st] = {}, {}, {}
                for a in cands:
                    st_u_pop[st][a] = sum(utility(r, a, lam_v) for r in st_rows) / len(crs)
                    st_sw_pop[st][a] = (len(st_rows) / len(crs)) if a != "OS-Gate" else 0.0
                    if a != "OS-Gate":
                        D_cl[st][a] = np.array([
                            (utility(r, a, lam_v) - utility(r, "OS-Gate", lam_v)) if coarse_state(r) == st else 0.0
                            for r in crs
                        ], dtype=float)
            # Binary |Z|=2 precomputed cluster vectors for CAL-SWITCH-Bet
            st2_u_pop, st2_sw_pop, D2_cl = {}, {}, {}
            for st2 in ("ACCEPTED", "REJECTED"):
                st2_rows = [r for r in crs if ("ACCEPTED" if r["os"]["v_pass"] else "REJECTED") == st2]
                cands2 = ACC_ACTIONS if st2 == "ACCEPTED" else REJ_ACTIONS
                st2_u_pop[st2], st2_sw_pop[st2], D2_cl[st2] = {}, {}, {}
                for a in cands2:
                    st2_u_pop[st2][a] = sum(utility(r, a, lam_v) for r in st2_rows) / len(crs)
                    st2_sw_pop[st2][a] = (len(st2_rows) / len(crs)) if a != "OS-Gate" else 0.0
                    if a != "OS-Gate":
                        D2_cl[st2][a] = np.array([
                            (utility(r, a, lam_v) - utility(r, "OS-Gate", lam_v))
                            if (("ACCEPTED" if r["os"]["v_pass"] else "REJECTED") == st2) else 0.0
                            for r in crs
                        ], dtype=float)
            precomp[ck] = {
                "n": len(crs), "u_pi0": u_pi0, "st_u_pop": st_u_pop, "st_sw_pop": st_sw_pop,
                "D_cl": D_cl, "D_ab": D_cl["ACCEPTED"]["ABSTAIN"],
                "st2_u_pop": st2_u_pop, "st2_sw_pop": st2_sw_pop, "D2_cl": D2_cl,
            }

        collapsed_key = ("qwen2.5-7b-instruct", "math_xfam")
        other_keys = [k for k in sorted(precomp.keys()) if k != collapsed_key]
        curve = {}
        for K_cl in (20, 50, 100, 250, 500):
            bucket = {
                nm: {"sw": [], "gain": [], "safe": 0, "fires": 0}
                for nm in (
                    "full_eb_cons_collapsed", "full_eb_26_collapsed",
                    "abstain_eb_1_collapsed", "abstain_eb_30_collapsed",
                    "bet_z2_1_collapsed", "bet_z2_30_collapsed",
                    "abstain_bet_1_collapsed", "abstain_bet_30_collapsed",
                    "abstain_eb_1_healthy29", "abstain_eb_30_healthy29",
                    "bet_z2_30_healthy29",
                )
            }
            for _ in range(trials_eb):
                pc = precomp[collapsed_key]
                idx = rng.integers(0, pc["n"], size=K_cl)
                def _run_full(p_obj, ix, Lv):
                    up, sw = 0.0, 0.0
                    for st in ALL_STRATA_FIXED:
                        cands = ACC_ACTIONS if st == "ACCEPTED" else REJ_ACTIONS
                        ba, bl = "OS-Gate", 0.0
                        for a in cands:
                            if a == "OS-Gate": continue
                            Ds = p_obj["D_cl"][st][a][ix]
                            rad = math.sqrt(2.0 * float(Ds.var(ddof=1)) * Lv / K_cl) + (7.0 * B_D * Lv) / (3.0 * (K_cl - 1))
                            if float(Ds.mean()) - rad > bl:
                                bl, ba = float(Ds.mean()) - rad, a
                        up += p_obj["st_u_pop"][st][ba]
                        sw += p_obj["st_sw_pop"][st][ba]
                    return sw, up - p_obj["u_pi0"]

                def _run_ab(p_obj, ix, Lv):
                    Dab = p_obj["D_ab"][ix]
                    rad = math.sqrt(2.0 * float(Dab.var(ddof=1)) * Lv / K_cl) + (7.0 * B_abst * Lv) / (3.0 * (K_cl - 1))
                    act = "ABSTAIN" if (float(Dab.mean()) - rad > 0.0) else "OS-Gate"
                    up = p_obj["st_u_pop"]["ACCEPTED"][act] + sum(p_obj["st_u_pop"][st]["OS-Gate"] for st in ALL_STRATA_FIXED if st != "ACCEPTED")
                    return p_obj["st_sw_pop"]["ACCEPTED"][act], up - p_obj["u_pi0"]

                def _run_bet_z2(p_obj, ix, alpha_v, only_abstain=False):
                    up, sw = 0.0, 0.0
                    for st2 in ("ACCEPTED", "REJECTED"):
                        if only_abstain and st2 != "ACCEPTED":
                            up += p_obj["st2_u_pop"][st2]["OS-Gate"]
                            continue
                        cands2 = ("ABSTAIN",) if only_abstain else (ACC_ACTIONS if st2 == "ACCEPTED" else REJ_ACTIONS)
                        ba, bm = "OS-Gate", 0.0
                        for a in cands2:
                            if a == "OS-Gate" or (st2 != "ACCEPTED" and a == "ABSTAIN"):
                                continue
                            lo, hi = (-1.0, lam_v) if (st2 == "ACCEPTED" and a == "ABSTAIN") else ((-R, R) if st2 == "ACCEPTED" else (-lam_v, 1.0))
                            Ds = p_obj["D2_cl"][st2][a][ix]
                            if betting_evalue_certifies(Ds, lo, hi, alpha_v) and float(Ds.mean()) > bm:
                                bm, ba = float(Ds.mean()), a
                        up += p_obj["st2_u_pop"][st2][ba]
                        sw += p_obj["st2_sw_pop"][st2][ba]
                    return sw, up - p_obj["u_pi0"]

                for key, (sw_v, g_v) in [
                    ("full_eb_cons_collapsed", _run_full(pc, idx, L_cons)),
                    ("full_eb_26_collapsed", _run_full(pc, idx, L_26)),
                    ("abstain_eb_1_collapsed", _run_ab(pc, idx, L_abst_1)),
                    ("abstain_eb_30_collapsed", _run_ab(pc, idx, L_abst_30)),
                    ("bet_z2_1_collapsed", _run_bet_z2(pc, idx, delta / 7.0, False)),
                    ("bet_z2_30_collapsed", _run_bet_z2(pc, idx, delta / 210.0, False)),
                    ("abstain_bet_1_collapsed", _run_bet_z2(pc, idx, delta, True)),
                    ("abstain_bet_30_collapsed", _run_bet_z2(pc, idx, delta / 30.0, True)),
                ]:
                    bucket[key]["sw"].append(sw_v)
                    bucket[key]["gain"].append(g_v)
                    if sw_v > 1e-12:
                        bucket[key]["fires"] += 1
                    if g_v >= -1e-12:
                        bucket[key]["safe"] += 1

                sw1_s, g1_s, safe1_all = 0.0, 0.0, True
                sw30_s, g30_s, safe30_all = 0.0, 0.0, True
                swb30_s, gb30_s, safeb30_all = 0.0, 0.0, True
                for ok in other_keys:
                    po = precomp[ok]
                    ixo = rng.integers(0, po["n"], size=K_cl)
                    s1, g1 = _run_ab(po, ixo, L_abst_1)
                    s30, g30 = _run_ab(po, ixo, L_abst_30)
                    sb30, gb30 = _run_bet_z2(po, ixo, delta / 210.0, False)
                    sw1_s += s1 / len(other_keys); g1_s += g1 / len(other_keys)
                    sw30_s += s30 / len(other_keys); g30_s += g30 / len(other_keys)
                    swb30_s += sb30 / len(other_keys); gb30_s += gb30 / len(other_keys)
                    if g1 < -1e-12: safe1_all = False
                    if g30 < -1e-12: safe30_all = False
                    if gb30 < -1e-12: safeb30_all = False
                bucket["abstain_eb_1_healthy29"]["sw"].append(sw1_s)
                bucket["abstain_eb_1_healthy29"]["gain"].append(g1_s)
                if safe1_all: bucket["abstain_eb_1_healthy29"]["safe"] += 1
                bucket["abstain_eb_30_healthy29"]["sw"].append(sw30_s)
                bucket["abstain_eb_30_healthy29"]["gain"].append(g30_s)
                if safe30_all: bucket["abstain_eb_30_healthy29"]["safe"] += 1
                bucket["bet_z2_30_healthy29"]["sw"].append(swb30_s)
                bucket["bet_z2_30_healthy29"]["gain"].append(gb30_s)
                if safeb30_all: bucket["bet_z2_30_healthy29"]["safe"] += 1

            curve[str(K_cl)] = {
                "K_independent_problems": K_cl,
                **{
                    k: {
                        "switch_rate": round(float(np.mean(v["sw"])), 4),
                        "trial_activation_rate": round(v["fires"] / trials_eb, 4),
                        "gain_over_OS_Gate": round(float(np.mean(v["gain"])), 4),
                        "zero_slack_safety": round(v["safe"] / trials_eb, 4),
                    }
                    for k, v in bucket.items()
                },
            }
        out_by_lam[str(lam_v)] = curve
    return out_by_lam


def eval_math_verifier_transfer(rows):
    """
    math_xfam verifier transfer ablation using frozen cv5 folds:
      - All 6 models: all 5 other models vs cross-verifier models only
      - Tier B 4 models (which have exact same-verifier partners: Claude<->Gemini-2.5-Flash, Gemini<->Claude-Haiku-4-5):
        all 5 other models vs same-verifier partner only vs cross-verifier models only
    """
    mrows = [r for r in rows if r["suite"] == "math_xfam"]
    out = {}
    for lam in (1.0, 2.0):
        all6_other, all6_cross = [], []
        tb_all, tb_same, tb_cross = [], [], []
        tb_os, tb_red2 = [], []
        for k in range(5):
            tr = [r for r in mrows if r["cv5_fold"] != k]
            te = [r for r in mrows if r["cv5_fold"] == k]
            for r in te:
                st = coarse_state(r)
                cands = ACC_ACTIONS if st == "ACCEPTED" else REJ_ACTIONS
                vid = r["verifier_id"]
                def _pick(pred):
                    ba, bv = "OS-Gate", -1e9
                    for a in cands:
                        vs = [utility(tr_r, a, lam) for tr_r in tr if pred(tr_r) and coarse_state(tr_r) == st]
                        mv = float(np.mean(vs)) if vs else -1e9
                        if mv > bv:
                            bv, ba = mv, a
                    return utility(r, ba, lam)
                u_oth = _pick(lambda x: x["model"] != r["model"])
                u_xver = _pick(lambda x: x["model"] != r["model"] and x["verifier_id"] != vid)
                all6_other.append(u_oth)
                all6_cross.append(u_xver)
                if r["tier"].startswith("B_"):
                    u_same = _pick(lambda x: x["model"] != r["model"] and x["verifier_id"] == vid)
                    tb_all.append(u_oth)
                    tb_same.append(u_same)
                    tb_cross.append(u_xver)
                    tb_os.append(utility(r, "OS-Gate", lam))
                    tb_red2.append(utility(r, "RED-2", lam))
        out[str(lam)] = {
            "all6_other5_models": round(float(np.mean(all6_other)), 4),
            "all6_cross_verifier_only": round(float(np.mean(all6_cross)), 4),
            "all6_OS_Gate": round(float(np.mean([utility(r, "OS-Gate", lam) for r in mrows])), 4),
            "all6_RED2": round(float(np.mean([utility(r, "RED-2", lam) for r in mrows])), 4),
            "tierB4_other5_models": round(float(np.mean(tb_all)), 4),
            "tierB4_same_verifier_partner_only": round(float(np.mean(tb_same)), 4),
            "tierB4_cross_verifier_only": round(float(np.mean(tb_cross)), 4),
            "tierB4_OS_Gate": round(float(np.mean(tb_os)), 4),
            "tierB4_RED2": round(float(np.mean(tb_red2)), 4),
        }
    return out


def eval_z_granularity_ablation(rows):
    """
    Offline ablation comparing |Z|=5 (coarse_state) vs |Z|=2 (ACCEPTED vs REJECTED only per cell)
    across CAL-SWITCH-Shrink, CAL-SWITCH-ZeroTgt, and CAL-SWITCH-LODO on both half5050 and cv5,
    plus per-suite half5050 breakdown (code vs math/PDDL).
    """
    out = {}
    for mode in ("half5050", "cv5"):
        out[mode] = {}
        for lam in LAMBDAS:
            erows5, rmap5, _ = eval_all_policies_and_controllers(rows, lam=lam, split_mode=mode, strata=ALL_STRATA_FIXED, state_fn=coarse_state)
            erows2, rmap2, _ = eval_all_policies_and_controllers(rows, lam=lam, split_mode=mode, strata=("ACCEPTED", "REJECTED"), state_fn=binary_state)
            entry = {}
            for cn in ("CAL-SWITCH-Shrink", "CAL-SWITCH-ZeroTgt", "CAL-SWITCH-LODO"):
                u5 = rmap5[cn]["u"]
                u2 = rmap2[cn]["u"]
                st = cluster_paired_stats(erows5, u5, u2)
                entry[cn] = {
                    "u_z5": round(float(np.mean(u5)), 4),
                    "u_z2": round(float(np.mean(u2)), 4),
                    "acc_z2": round(float(np.mean(rmap2[cn]["y"])), 4),
                    "ws_z2": round(float(np.mean(rmap2[cn]["ws"])), 4),
                    "c_tot_z5": round(float(np.mean(rmap5[cn]["cg"]) + np.mean(rmap5[cn]["cv"])), 3),
                    "c_tot_z2": round(float(np.mean(rmap2[cn]["cg"]) + np.mean(rmap2[cn]["cv"])), 3),
                    **st,
                }
            # Per-suite breakdown for Shrink & ZeroTgt
            per_suite = {}
            for s in SUITE_ORDER:
                s_idx = [i for i, r in enumerate(erows5) if r["suite"] == s]
                s_rows = [erows5[i] for i in s_idx]
                per_suite[s] = {}
                for cn in ("CAL-SWITCH-Shrink", "CAL-SWITCH-ZeroTgt", "CAL-SWITCH-LODO"):
                    u5_s = [rmap5[cn]["u"][i] for i in s_idx]
                    u2_s = [rmap2[cn]["u"][i] for i in s_idx]
                    st_s = cluster_paired_stats(s_rows, u5_s, u2_s, B_boot=2000, B_perm=5000)
                    per_suite[s][cn] = {
                        "u_z5": round(float(np.mean(u5_s)), 4),
                        "u_z2": round(float(np.mean(u2_s)), 4),
                        "diff": st_s["mean_diff"],
                        "p_perm_cluster": st_s["p_perm_cluster"],
                    }
            entry["per_suite"] = per_suite
            out[mode][str(lam)] = entry
    return out


def eval_code_interaction_and_clean_matched(rows):
    """Exact Tier B vs Tier A interaction on Code-Only (LCB+BCB) and symmetric Clean-Matched slices."""
    code_D = [r for r in rows if r["suite"] in ("lcb_code", "bcb_code") and not r["os"]["v_pass"] and not r["os"]["y_gold"]]
    by_task = defaultdict(lambda: {"A": [], "B": []})
    for r in code_D:
        diff = outcome(r, "REP-2")[2] - outcome(r, "RED-2")[2]
        by_task[(r["suite"], r["task_id"])]["B" if r["tier"].startswith("B_") else "A"].append(diff)
    rng = np.random.default_rng(20261204)
    tasks = sorted(by_task.keys())

    def _int_stat(tlist):
        bv = [x for t in tlist for x in by_task[t]["B"]]
        av = [x for t in tlist for x in by_task[t]["A"]]
        return float(np.mean(bv) - np.mean(av))

    obs_int = _int_stat(tasks)
    boots = [_int_stat([tasks[i] for i in rng.integers(0, len(tasks), size=len(tasks))]) for _ in range(4000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    # Cluster permutation flipping tier labels only inside tasks having both tiers on D
    both_tasks = [t for t in tasks if by_task[t]["A"] and by_task[t]["B"]]
    perm_diffs = []
    for _ in range(10000):
        bv, av = [], []
        for t in tasks:
            if t in both_tasks and rng.random() < 0.5:
                bv.extend(by_task[t]["A"])
                av.extend(by_task[t]["B"])
            else:
                bv.extend(by_task[t]["B"])
                av.extend(by_task[t]["A"])
        perm_diffs.append(float(np.mean(bv) - np.mean(av)))
    p_perm = float((1 + sum(1 for v in perm_diffs if abs(v) >= abs(obs_int) - 1e-12)) / 10001.0)
    return {
        "code_only_tierB_minus_tierA_interaction": round(obs_int, 4),
        "ci95_cluster": [round(float(lo), 4), round(float(hi), 4)],
        "p_perm_cluster": round(p_perm, 6),
        "n_code_clusters": len(tasks),
    }


def eval_cor21_nonstationary_count(rows):
    """Exact cell count out of 30 where non-stationary REP->RED strictly beats both REP-2 and RED-2."""
    by_cell = defaultdict(list)
    for r in rows:
        by_cell[(r["model"], r["suite"])].append(r)
    out = {}
    for lam in (0.0, 1.0, 2.0):
        wins = []
        for c, crs in sorted(by_cell.items()):
            u_rr = float(np.mean([utility(r, "REP->RED", lam) for r in crs]))
            u_r2 = float(np.mean([utility(r, "REP-2", lam) for r in crs]))
            u_d2 = float(np.mean([utility(r, "RED-2", lam) for r in crs]))
            if u_rr > u_r2 + 1e-9 and u_rr > u_d2 + 1e-9:
                wins.append({"cell": f"{c[0]}|{c[1]}", "REP->RED": round(u_rr, 4), "REP-2": round(u_r2, 4), "RED-2": round(u_d2, 4)})
        out[str(lam)] = {"n_cells_strictly_dominant": len(wins), "cells": wins}
    return out


def eval_math_fail_closed_counterfactual(rows):
    """Audit malformed-JSON fallback counts on math_xfam and recompute half5050 under Fail-Closed (parse fail -> v_pass=False)."""
    import copy

    def is_fb(st):
        return bool(st and st.get("v_pass") and abs((st.get("v_conf") or -1.0) - 0.5) < 1e-6 and st.get("diag", "") == "")

    fb_counts = {}
    for m in MODEL_ORDER:
        rs = [r for r in rows if r["suite"] == "math_xfam" and r["model"] == m]
        os_fb = sum(1 for r in rs if is_fb(r["os"]))
        rep_steps = [st for r in rs for st in r["rep"]]
        red_steps = [st for r in rs for st in r["red"][:2]]
        fb_counts[m] = {
            "os_fb": os_fb,
            "rep_fb": sum(1 for st in rep_steps if is_fb(st)),
            "rep_steps": len(rep_steps),
            "red_fb": sum(1 for st in red_steps if is_fb(st)),
            "red_steps": len(red_steps),
        }

    fc_rows = copy.deepcopy(rows)
    for r in fc_rows:
        if r["suite"] != "math_xfam":
            continue
        for k in ("os", "sr1", "rep_then_red", "arr_fixed_point"):
            st = r.get(k)
            if isinstance(st, dict) and is_fb(st):
                st["v_pass"] = False
                st["err_class"] = "incomplete"
                st["v_conf"] = 0.0
        for arm in ("rep", "rv", "red"):
            for st in r.get(arm, []):
                if is_fb(st):
                    st["v_pass"] = False
                    st["err_class"] = "incomplete"
                    st["v_conf"] = 0.0

    fc_eval = {}
    for lam in LAMBDAS:
        erows, rmap, _ = eval_all_policies_and_controllers(fc_rows, lam=lam, split_mode="half5050")
        fc_eval[str(lam)] = {
            "OS-Gate": round(float(np.mean([utility(r, "OS-Gate", lam) for r in erows])), 4),
            "REP-2": round(float(np.mean([utility(r, "REP-2", lam) for r in erows])), 4),
            "SPLIT-EB+REP-Cell": summarize_vec(rmap["SPLIT-EB+REP-Cell"])["utility"],
            "CAL-SWITCH-Bet-Z2": summarize_vec(rmap["CAL-SWITCH-Bet-Z2"])["utility"],
            "CAL-SWITCH-Bet-Simul30": summarize_vec(rmap["CAL-SWITCH-Bet-Simul30"])["utility"],
            "ABSTAIN-Gate-Bet-Simul30": summarize_vec(rmap["ABSTAIN-Gate-Bet-Simul30"])["utility"],
            "CAL-SWITCH-Shrink-Z2": summarize_vec(rmap["CAL-SWITCH-Shrink-Z2"])["utility"],
            "CAL-SWITCH-Shrink": summarize_vec(rmap["CAL-SWITCH-Shrink"])["utility"],
        }
    return {"fallback_counts": fb_counts, "half5050_fail_closed": fc_eval}


def eval_math_parse_error_audit(rows):
    """Exact non-aliased strict fail-closed math_xfam parse_error denominators across unique steps and live critic API calls."""
    evaluated_steps = 0
    verifier_calls = 0
    skipped_steps = 0
    parse_errors = 0
    for r in rows:
        if r["suite"] != "math_xfam":
            continue
        os_s = r.get("os")
        steps = [os_s, r.get("sr1")]
        if not (isinstance(os_s, dict) and os_s.get("v_pass")):
            for k in ("rep", "rv", "red"):
                v = r.get(k)
                if isinstance(v, list):
                    steps.extend(v)
        for st in steps:
            if not isinstance(st, dict) or "v_pass" not in st:
                continue
            evaluated_steps += 1
            if st.get("v_tokens", 0) or st.get("v_latency_ms", 0) or st.get("err_class") == "parse_error":
                verifier_calls += 1
                if st.get("err_class") == "parse_error":
                    parse_errors += 1
            else:
                skipped_steps += 1
    return {
        "total_evaluated_steps": evaluated_steps,
        "total_verifier_llm_calls": verifier_calls,
        "skipped_prefilter_steps": skipped_steps,
        "skipped_prefilter_rate": round(skipped_steps / max(evaluated_steps, 1), 4),
        "parse_error_count": parse_errors,
        "parse_error_rate_steps": round(parse_errors / max(evaluated_steps, 1), 4),
        "parse_error_rate_calls": round(parse_errors / max(verifier_calls, 1), 4),
    }


def eval_causal_bcb_per_model(causal_path: Path):
    """Per-model x k breakdown (with clustered CIs/p-values) from causal_bcb_k_study.jsonl."""
    raw = [json.loads(line) for line in causal_path.read_text().splitlines() if line.strip()]
    def _final_step(arm_list):
        for st in arm_list:
            if st["v_pass"]:
                return st
        return arm_list[-1]
    out = {}
    for m in sorted({r["model"] for r in raw}):
        for k in (1, 3):
            sub = [r for r in raw if r["model"] == m and r["k"] == k]
            d_sub = [r for r in sub if not r["os"]["v_pass"] and not r["os"]["y_gold"]]
            v_acc = [r for r in sub if r["os"]["v_pass"]]
            prec = sum(1 for r in v_acc if r["os"]["y_gold"]) / max(len(v_acc), 1)
            lr = [1 if (_final_step(r["rep"])["v_pass"] and not _final_step(r["rep"])["y_gold"]) else 0 for r in d_sub]
            ld = [1 if (_final_step(r["red"])["v_pass"] and not _final_step(r["red"])["y_gold"]) else 0 for r in d_sub]
            st = cluster_paired_stats([{"suite": "bcb_code", "task_id": r["task_id"]} for r in d_sub], lr, ld, B_boot=4000, B_perm=20000)
            out[f"{m}_k={k}"] = {
                "model": m,
                "k": k,
                "n_total": len(sub),
                "n_D": len(d_sub),
                "verifier_precision": round(prec, 4),
                "L_REP": round(float(np.mean(lr)), 4) if lr else 0.0,
                "L_RED": round(float(np.mean(ld)), 4) if ld else 0.0,
                **st,
            }
    return out


def eval_shrink_hyperparam_sensitivity(rows, pi0="OS-Gate"):
    """Offline sensitivity grid over (m0, beta_shrink) for CAL-SWITCH-Shrink (|Z|=5 and |Z|=2)."""
    m0_grid = (1.0, 2.0, 4.0, 8.0, 16.0)
    beta_grid = (0.0, 0.05, 0.10, 0.25, 0.50)
    out = {}
    for mode in ("half5050", "cv5"):
        folds = [("cal", "test")] if mode == "half5050" else [(f"not_{k}", k) for k in range(5)]
        out[mode] = {}
        for lam in (1.0, 2.0):
            R = 1.0 + lam
            acc_z5 = {(m0, b): [] for m0 in m0_grid for b in beta_grid}
            acc_z2 = {(m0, b): [] for m0 in m0_grid for b in beta_grid}
            for _, f_te in folds:
                if mode == "half5050":
                    tr_idx = [i for i, r in enumerate(rows) if r["split_5050"] == "cal"]
                    te_idx = [i for i, r in enumerate(rows) if r["split_5050"] == "test"]
                else:
                    tr_idx = [i for i, r in enumerate(rows) if r["cv5_fold"] != f_te]
                    te_idx = [i for i, r in enumerate(rows) if r["cv5_fold"] == f_te]
                cell_st_u = defaultdict(lambda: defaultdict(list))
                dom_st_u = defaultdict(lambda: defaultdict(list))
                cell_st_u_z2 = defaultdict(lambda: defaultdict(list))
                dom_st_u_z2 = defaultdict(lambda: defaultdict(list))
                cell_u = defaultdict(lambda: defaultdict(list))
                for i in tr_idx:
                    r = rows[i]
                    c = (r["model"], r["suite"])
                    st = coarse_state(r)
                    st2 = "ACCEPTED" if r["os"]["v_pass"] else "REJECTED"
                    cands = ACC_ACTIONS if st == "ACCEPTED" else REJ_ACTIONS
                    for a in cands:
                        u = utility(r, a, lam)
                        cell_st_u[(c, st)][a].append(u)
                        dom_st_u[(r["suite"], st)][a].append(u)
                        cell_st_u_z2[(c, st2)][a].append(u)
                        dom_st_u_z2[(r["suite"], st2)][a].append(u)
                        if st != "ACCEPTED":
                            cell_u[c][a].append(u)
                for m0 in m0_grid:
                    for b in beta_grid:
                        pol5, pol2 = {}, {}
                        for i in te_idx:
                            r = rows[i]
                            c = (r["model"], r["suite"])
                            s = r["suite"]
                            st = coarse_state(r)
                            st2 = "ACCEPTED" if r["os"]["v_pass"] else "REJECTED"
                            cands = ACC_ACTIONS if st == "ACCEPTED" else REJ_ACTIONS
                            if (c, st) not in pol5:
                                pol5[(c, st)] = select_shrink_action(c, s, cands, st, cell_st_u, dom_st_u, cell_u, pi0, m0, b, R)
                            if (c, st2) not in pol2:
                                pol2[(c, st2)] = select_shrink_action(c, s, cands, st2, cell_st_u_z2, dom_st_u_z2, cell_u, pi0, m0, b, R)
                            acc_z5[(m0, b)].append(utility(r, pol5[(c, st)], lam))
                            acc_z2[(m0, b)].append(utility(r, pol2[(c, st2)], lam))
            grid_rows = {}
            for m0 in m0_grid:
                for b in beta_grid:
                    grid_rows[f"m0={m0:g},beta={b:.2f}"] = {
                        "m0": m0,
                        "beta_shrink": b,
                        "u_z5": round(float(np.mean(acc_z5[(m0, b)])), 4),
                        "u_z2": round(float(np.mean(acc_z2[(m0, b)])), 4),
                    }
            out[mode][str(lam)] = grid_rows
    return out


def eval_compute_cost_sensitivity(eval_results):
    """Compute-priced utility U_lam - c * C_Tot across cost weights c in {0, 0.005, 0.01, 0.02, 0.05}."""
    costs = (0.0, 0.005, 0.01, 0.02, 0.05)
    methods = (
        "CAL-SWITCH-Shrink", "CAL-SWITCH-Shrink-Z2", "SPLIT-EB+REP-Cell",
        "CAL-SWITCH-Bet-Z2", "CAL-SWITCH-Bet-Simul30",
        "CAL-SWITCH-Bet-REP2-Z2", "SPLIT-Bet+REP-REP2-Simul30",
        "CAL-SWITCH-ZeroTgt+Bet", "REP-1", "REP-2", "OS-Gate",
    )
    out = {}
    for mode in ("half5050", "cv5"):
        out[mode] = {}
        for lam_s in ("1.0", "2.0"):
            e = eval_results[mode][lam_s]
            m_dict = {}
            for nm in methods:
                rec = e["controllers"][nm] if nm in e["controllers"] else e["baselines"][nm]
                m_dict[nm] = {
                    "c_total": rec["c_total"],
                    **{f"c={c_w}": round(rec["utility"] - c_w * rec["c_total"], 4) for c_w in costs},
                }
            out[mode][lam_s] = m_dict
    return out


def _p_student_t_df4(t: float) -> float:
    """Exact analytical two-sided Student-t p-value with df=4."""
    t_abs = abs(float(t))
    cdf = 0.5 + (t_abs / (2.0 * math.sqrt(t_abs * t_abs + 4.0))) * (1.0 + 2.0 / (t_abs * t_abs + 4.0))
    return max(0.0, min(1.0, 2.0 * (1.0 - cdf)))


def eval_cv5_nadeau_bengio_and_bet_deficits(rows, delta: float = 0.05):
    """
    Compute deterministic Nadeau-Bengio (2003) fold-level corrected paired t-tests
    (df=4, variance multiplier 1/5 + n_test/n_train = 0.45 for 75%-overlapping cv5 folds)
    and exact per-cell realized test-split deficits for Theorem 3 / SPLIT-Bet+REP gates,
    plus the qwen2.5-7b-instruct | math_xfam lam=2.0 stratum-pooling fold breakdown.
    """
    cv5_nb = {}
    deficits_audit = {"half5050": {}, "cv5": {}}
    bet_specs = [
        ("CAL-SWITCH-Bet-Z2", "OS-Gate", True),
        ("CAL-SWITCH-Bet-Simul30", "OS-Gate", True),
        ("SPLIT-Bet+REP-OSG-Simul30", "OS-Gate", False),
        ("CAL-SWITCH-Bet-REP2-Z2", "REP-2", True),
        ("CAL-SWITCH-Bet-REP2-Simul30", "REP-2", True),
        ("SPLIT-Bet+REP-REP2-Simul30", "REP-2", False),
    ]

    for lam in (0.0, 0.5, 1.0, 2.0):
        ls = str(lam)
        ev_rows, res_cv, _ = eval_all_policies_and_controllers(rows, lam=lam, split_mode="cv5")
        ev_rows_z2, res_cv_z2, _ = eval_all_policies_and_controllers(
            rows, lam=lam, split_mode="cv5", strata=("ACCEPTED", "REJECTED"), state_fn=binary_state
        )
        folds = np.array([r["cv5_fold"] for r in ev_rows])
        u_rep2 = np.array([utility(r, "REP-2", lam) for r in ev_rows], dtype=float)
        u_osg = np.array([utility(r, "OS-Gate", lam) for r in ev_rows], dtype=float)
        comps = [
            ("Shrink_vs_REP2", np.array(res_cv["CAL-SWITCH-Shrink"]["u"], dtype=float) - u_rep2),
            ("ShrinkZ2_vs_REP2", np.array(res_cv["CAL-SWITCH-Shrink-Z2"]["u"], dtype=float) - u_rep2),
            ("SplitRepCell_vs_REP2", np.array(res_cv["SPLIT-EB+REP-Cell"]["u"], dtype=float) - u_rep2),
            ("Shrink_vs_SplitRepCell", np.array(res_cv["CAL-SWITCH-Shrink"]["u"], dtype=float) - np.array(res_cv["SPLIT-EB+REP-Cell"]["u"], dtype=float)),
            ("Shrink_vs_ShrinkZ2", np.array(res_cv["CAL-SWITCH-Shrink"]["u"], dtype=float) - np.array(res_cv["CAL-SWITCH-Shrink-Z2"]["u"], dtype=float)),
            ("ZeroTgt_vs_ZeroTgtZ2", np.array(res_cv["CAL-SWITCH-ZeroTgt"]["u"], dtype=float) - np.array(res_cv_z2["CAL-SWITCH-ZeroTgt"]["u"], dtype=float)),
            ("LODO_vs_LODOZ2", np.array(res_cv["CAL-SWITCH-LODO"]["u"], dtype=float) - np.array(res_cv_z2["CAL-SWITCH-LODO"]["u"], dtype=float)),
            ("BetRep2Z2_vs_REP2", np.array(res_cv["CAL-SWITCH-Bet-REP2-Z2"]["u"], dtype=float) - u_rep2),
            ("SplitBetRep2S30_vs_REP2", np.array(res_cv["SPLIT-Bet+REP-REP2-Simul30"]["u"], dtype=float) - u_rep2),
            ("BetRep2S30_vs_REP2", np.array(res_cv["CAL-SWITCH-Bet-REP2-Simul30"]["u"], dtype=float) - u_rep2),
            ("BetOsgS30_vs_OSG", np.array(res_cv["CAL-SWITCH-Bet-Simul30"]["u"], dtype=float) - u_osg),
            ("BetOsgZ2_vs_OSG", np.array(res_cv["CAL-SWITCH-Bet-Z2"]["u"], dtype=float) - u_osg),
        ]
        lam_nb = {}
        for cname, diff in comps:
            fmeans = [float(diff[folds == f].mean()) for f in range(5)]
            arr = np.array(fmeans, dtype=float)
            m = float(arr.mean())
            v = float(arr.var(ddof=1))
            se_nb = math.sqrt((1.0 / 5.0 + 1.0 / 4.0) * v)
            t_nb = m / se_nb if se_nb > 1e-12 else 0.0
            p_nb = _p_student_t_df4(t_nb) if se_nb > 1e-12 else 1.0
            lam_nb[cname] = {
                "pooled_diff": round(float(diff.mean()), 4),
                "fold_means": [round(x, 4) for x in fmeans],
                "n_pos_folds": sum(1 for x in fmeans if x > 1e-12),
                "n_neg_folds": sum(1 for x in fmeans if x < -1e-12),
                "t_nb": round(t_nb, 3),
                "p_nb": round(p_nb, 4),
            }
        cv5_nb[ls] = lam_nb

        # Per-cell realized deficit checks across both splits
        ev_half, res_half, _ = eval_all_policies_and_controllers(rows, lam=lam, split_mode="half5050")
        for sname, e_rows, r_map in (("half5050", ev_half, res_half), ("cv5", ev_rows, res_cv)):
            s_out = {}
            by_cell_full = defaultdict(list)
            for rr in rows:
                by_cell_full[(rr["model"], rr["suite"])].append(rr)
            by_cell_eval = defaultdict(list)
            for k_idx, rr in enumerate(e_rows):
                by_cell_eval[(rr["model"], rr["suite"])].append(k_idx)
            for nm, inc_nm, is_cond in bet_specs:
                defs = []
                for (m_c, s_c), k_idxs in sorted(by_cell_eval.items()):
                    diffs_c = [r_map[nm]["u"][k] - utility(e_rows[k], inc_nm, lam) for k in k_idxs]
                    d_mean = float(np.mean(diffs_c))
                    if d_mean < -1e-12:
                        acts = sorted({r_map[nm]["acts"][k] for k in k_idxs if r_map[nm]["acts"][k] != inc_nm})
                        full_rs = by_cell_full[(m_c, s_c)]
                        full_diff = float(np.mean([
                            utility(rr, acts[0], lam, conditional=is_cond) - utility(rr, inc_nm, lam)
                            for rr in full_rs
                        ])) if len(acts) == 1 else None
                        rec_d = {
                            "model": m_c,
                            "suite": s_c,
                            "pooled_diff": round(d_mean, 4),
                            "switched_actions": acts,
                            "full_N100_cell_mean_diff": round(full_diff, 4) if full_diff is not None else None,
                        }
                        if sname == "cv5":
                            rec_d["fold_diffs"] = [
                                round(float(np.mean([r_map[nm]["u"][k] - utility(e_rows[k], inc_nm, lam) for k in k_idxs if e_rows[k]["cv5_fold"] == f])), 4)
                                for f in range(5)
                            ]
                        defs.append(rec_d)
                s_out[nm] = {"n_deficits": len(defs), "deficits": defs}
            deficits_audit[sname][ls] = s_out

    # Per-fold pooling mechanism on collapsed qwen2.5-7b-instruct | math_xfam at lam=2.0
    q_rows = [r for r in rows if r["model"] == "qwen2.5-7b-instruct" and r["suite"] == "math_xfam"]
    q_folds = []
    for f in range(5):
        tr = [r for r in q_rows if r["cv5_fold"] != f]
        ds_pool = np.array([utility(r, "ABSTAIN", 2.0) - utility(r, "REP-2", 2.0) for r in tr], dtype=float)
        ds_acc = np.array([(utility(r, "ABSTAIN", 2.0, True) - utility(r, "REP-2", 2.0, True)) if r["os"]["v_pass"] else 0.0 for r in tr], dtype=float)
        ds_rej = np.array([(utility(r, "ABSTAIN", 2.0, True) - utility(r, "REP-2", 2.0, True)) if not r["os"]["v_pass"] else 0.0 for r in tr], dtype=float)
        q_folds.append({
            "fold": f,
            "K_cal": len(tr),
            "pooled_mean": round(float(ds_pool.mean()), 4),
            "pooled_cert_210": bool(betting_evalue_certifies(ds_pool, -1.0, 2.0, delta / 210.0)),
            "accepted_mean": round(float(ds_acc.mean()), 4),
            "accepted_cert_210": bool(betting_evalue_certifies(ds_acc, -1.0, 2.0, delta / 210.0)),
            "accepted_cert_7": bool(betting_evalue_certifies(ds_acc, -1.0, 2.0, delta / 7.0)),
            "rejected_mean": round(float(ds_rej.mean()), 4),
            "rejected_cert_210": bool(betting_evalue_certifies(ds_rej, -1.0, 2.0, delta / 210.0)),
            "rejected_cert_7": bool(betting_evalue_certifies(ds_rej, -1.0, 2.0, delta / 7.0)),
        })
    deficits_audit["qwen_math_lam2_pooling_folds"] = q_folds

    # Empirical observable stratum frequencies N_z (overall, by suite, by tier, and half5050 cal cell sparsity)
    strata_ord = ("ACCEPTED", "structural_syntax", "assertion_semantic", "incomplete_timeout", "lowconf_reject")
    st_tot = Counter()
    st_suite = defaultdict(Counter)
    st_tier = defaultdict(Counter)
    st_cell_cal = defaultdict(Counter)
    for r in rows:
        z = coarse_state(r)
        st_tot[z] += 1
        st_suite[r["suite"]][z] += 1
        st_tier[r["tier"]][z] += 1
        if r["split_5050"] == "cal":
            st_cell_cal[(r["model"], r["suite"])][z] += 1
    stratum_audit = {
        "total": {z: int(st_tot[z]) for z in strata_ord},
        "by_suite": {s: {z: int(st_suite[s][z]) for z in strata_ord} for s in SUITE_ORDER},
        "by_tier": {t: {z: int(st_tier[t][z]) for z in strata_ord} for t in sorted(st_tier.keys())},
        "half5050_cal_cell_sparsity": {
            z: {
                "zero_cells": int(sum(1 for c in sorted(st_cell_cal.keys()) if st_cell_cal[c][z] == 0)),
                "lt5_cells": int(sum(1 for c in sorted(st_cell_cal.keys()) if st_cell_cal[c][z] < 5)),
                "median": float(np.median([st_cell_cal[c][z] for c in sorted(st_cell_cal.keys())])),
                "max": int(max(st_cell_cal[c][z] for c in sorted(st_cell_cal.keys()))),
            }
            for z in strata_ord
        },
    }

    # Tier A & Claude Haiku PDDL failure mechanism diagnosis (err_class and near-cap truncation)
    pddl_audit = []
    for m in ("qwen2.5-7b-instruct", "phi-4-mini-instruct", "claude-haiku-4-5"):
        cap = 1000 if m in ("qwen2.5-7b-instruct", "phi-4-mini-instruct") else 1300
        for s in ("pddl_explicit", "pddl_abstract"):
            sub = [r for r in rows if r["model"] == m and r["suite"] == s]
            os_ec = Counter(r["os"]["err_class"] for r in sub)
            os_toks = [r["os"].get("completion_tokens", 0) or 0 for r in sub]
            rep1_ec = Counter(r["rep"][0]["err_class"] for r in sub if r.get("rep"))
            rep1_toks = [r["rep"][0].get("completion_tokens", 0) or 0 for r in sub if r.get("rep")]
            pddl_audit.append({
                "model": m,
                "suite": s,
                "cap": cap,
                "os_v_pass": int(sum(1 for r in sub if r["os"]["v_pass"])),
                "os_y_gold": int(sum(1 for r in sub if r["os"]["y_gold"])),
                "os_v1_schema": int(os_ec.get("v1_schema", 0)),
                "os_median_tokens": int(round(float(np.median(os_toks)))),
                "os_max_tokens": int(max(os_toks)),
                "os_near_cap": int(sum(1 for tk in os_toks if tk >= cap - 15)),
                "rep1_v1_schema": int(rep1_ec.get("v1_schema", 0)),
                "rep1_near_cap": int(sum(1 for tk in rep1_toks if tk >= cap - 15)),
            })

    # v1.1.0-consistent clean subsets (retaining fixed gemini-2.5-flash | math_xfam)
    floor4 = {
        ("qwen2.5-7b-instruct", "pddl_explicit"),
        ("qwen2.5-7b-instruct", "pddl_abstract"),
        ("phi-4-mini-instruct", "pddl_explicit"),
        ("phi-4-mini-instruct", "pddl_abstract"),
    }
    floor7 = floor4 | {
        ("phi-4-mini-instruct", "math_xfam"),
        ("claude-haiku-4-5", "pddl_explicit"),
        ("claude-haiku-4-5", "pddl_abstract"),
    }
    v11_clean_sens = {}
    for key_lbl, excl in (("Clean_26_excl_TierA_PDDL", floor4), ("NonFloor_23_excl_7_zero", floor7)):
        d_sub = [
            r for r in rows
            if (r["model"], r["suite"]) not in excl and not r["os"]["v_pass"] and not r["os"]["y_gold"]
        ]
        l_rep = np.array([outcome(r, "REP-2")[2] for r in d_sub], dtype=float)
        l_red = np.array([outcome(r, "RED-2")[2] for r in d_sub], dtype=float)
        st = cluster_paired_stats(d_sub, l_rep, l_red, B_boot=4000, B_perm=100000, seed=20261127)
        v11_clean_sens[key_lbl] = {
            "n_D": len(d_sub),
            "n_clusters": st["n_clusters"],
            "L_REP": round(float(l_rep.mean()), 4),
            "L_RED": round(float(l_red.mean()), 4),
            "mean_diff": st["mean_diff"],
            "ci95_cluster": st["ci95_cluster"],
            "p_perm_cluster": st["p_perm_cluster"],
        }

    return cv5_nb, deficits_audit, stratum_audit, pddl_audit, v11_clean_sens


def main():
    ap = argparse.ArgumentParser(
        description="Reproduce frozen VeriRecover-Bench confirmatory results from released Tier A/B archives or raw traces."
    )
    ap.add_argument("--data-dir", default="release", help="Directory containing released .jsonl.gz archives or traces_*.jsonl (default: release)")
    ap.add_argument("--tier-a", default=None, help="Optional explicit path to verirecover_tier_a_cc_by_4.jsonl.gz")
    ap.add_argument("--tier-b", default=None, help="Optional explicit path to verirecover_tier_b_eval_only.jsonl.gz")
    ap.add_argument("--out", default="outputs/confirmatory_results.json", help="Output JSON path (default: outputs/confirmatory_results.json)")
    ap.add_argument("--append-cv5-nb", action="store_true", help="Compute and inject deterministic cv5_nadeau_bengio and bet_realized_deficits_audit into existing --out JSON without re-sampling Monte Carlo draws")
    args = ap.parse_args()

    rows, api_err_skipped, missing_ygold = load_traces(
        data_dir=Path(args.data_dir) if args.data_dir else None,
        tier_a=Path(args.tier_a) if args.tier_a else None,
        tier_b=Path(args.tier_b) if args.tier_b else None,
    )
    if args.append_cv5_nb:
        out_p = Path(args.out)
        obj = json.loads(out_p.read_text())
        cv5_nb, deficits_audit, stratum_audit, pddl_audit, v11_clean_sens = eval_cv5_nadeau_bengio_and_bet_deficits(rows)
        obj["cv5_nadeau_bengio"] = cv5_nb
        obj["bet_realized_deficits_audit"] = deficits_audit
        obj["stratum_counts_audit"] = stratum_audit
        obj["pddl_floor_mechanism_audit"] = pddl_audit
        obj["v11_clean_laundering_sensitivity"] = v11_clean_sens
        out_p.write_text(json.dumps(obj, indent=2))
        print(f"Injected cv5_nadeau_bengio, bet_realized_deficits_audit, stratum_counts_audit, pddl_floor_mechanism_audit, and v11_clean_laundering_sensitivity -> {out_p}")
        return
    unique_probs = sorted({(r["suite"], r["task_id"]) for r in rows})
    models_present = sorted({r["model"] for r in rows}, key=lambda x: MODEL_ORDER.index(x))
    suites_present = sorted({r["suite"] for r in rows}, key=lambda x: SUITE_ORDER.index(x))
    print(f"Loaded {len(rows)} trajectories | {len(unique_probs)} unique problems | {len(models_present)} models x {len(suites_present)} suites | api_err_skipped={api_err_skipped} | missing_ygold={missing_ygold}")
    assert len(rows) == 3000, f"Expected 3000 trajectories, got {len(rows)}"
    assert len(unique_probs) == 500, f"Expected 500 unique problems, got {len(unique_probs)}"
    assert missing_ygold == 0, f"Found {missing_ygold} missing y_gold entries!"

    # 1. All 30 cells + explicit subset breakdowns
    by_cell = defaultdict(list)
    for r in rows:
        by_cell[(r["model"], r["suite"])].append(r)

    cells = []
    for m in MODEL_ORDER:
        for s in SUITE_ORDER:
            rs = by_cell[(m, s)]
            c0 = float(np.mean([r["os"]["v_pass"] and r["os"]["y_gold"] for r in rs]))
            u0 = float(np.mean([r["os"]["v_pass"] and not r["os"]["y_gold"] for r in rs]))
            d0 = float(np.mean([not r["os"]["v_pass"] and not r["os"]["y_gold"] for r in rs]))
            r0 = float(np.mean([not r["os"]["v_pass"] and r["os"]["y_gold"] for r in rs]))
            accs = {p: round(float(np.mean([outcome(r, p)[1] for r in rs])), 4) for p in ("OS-Ship", "OS-Gate", "SR-Ship", "SR-Gate", "REP-2", "RV-2", "RED-2", "RED-3", "REP->RED", "ARR-FixedPoint")}
            d_rows = [r for r in rs if not r["os"]["v_pass"] and not r["os"]["y_gold"]]
            o_rep_d = [outcome(r, "REP-2") for r in d_rows]
            o_red_d = [outcome(r, "RED-2") for r in d_rows]
            p_rep = round(float(np.mean([o[1] for o in o_rep_d])), 4) if d_rows else None
            p_red = round(float(np.mean([o[1] for o in o_red_d])), 4) if d_rows else None
            l_rep = round(float(np.mean([o[2] for o in o_rep_d])), 4) if d_rows else None
            l_red = round(float(np.mean([o[2] for o in o_red_d])), 4) if d_rows else None
            l_rv = round(float(np.mean([outcome(r, "RV-2")[2] for r in d_rows])), 4) if d_rows else None
            acc_rep_d = sum(o[0] for o in o_rep_d)
            acc_red_d = sum(o[0] for o in o_red_d)
            fdr_rep = round(sum(o[2] for o in o_rep_d) / acc_rep_d, 4) if acc_rep_d > 0 else None
            fdr_red = round(sum(o[2] for o in o_red_d) / acc_red_d, 4) if acc_red_d > 0 else None
            dp_d = round(p_rep - p_red, 4) if (p_rep is not None and p_red is not None) else None
            dl_d = round(l_rep - l_red, 4) if (l_rep is not None and l_red is not None) else None
            prec = round(c0 / (c0 + u0), 4) if (c0 + u0) > 0 else None
            cells.append({
                "model": m, "tier": rs[0]["tier"], "suite": s, "verifier_id": rs[0]["verifier_id"], "n": len(rs),
                "c0": round(c0, 4), "u0": round(u0, 4), "d0": round(d0, 4), "r0": round(r0, 4),
                "verifier_precision": prec,
                "acc_shipped": accs,
                "n_D": len(d_rows),
                "p_REP_given_D": p_rep,
                "p_RED_given_D": p_red,
                "L_REP_given_D": l_rep,
                "L_RED_given_D": l_red,
                "L_RV_given_D": l_rv,
                "FDR_REP_given_D": fdr_rep,
                "FDR_RED_given_D": fdr_red,
                "delta_p_D": dp_d,
                "delta_l_D": dl_d,
            })

    # Per-suite and per-subset summary (explicitly separating AIME 2024/2025 vs Omni-MATH and blocksworld vs gripper!)
    suite_summaries = {}
    subset_groups = [(s, [r for r in rows if r["suite"] == s]) for s in SUITE_ORDER]
    subset_groups += [
        ("math_aime_2024_2025", [r for r in rows if r["suite"] == "math_xfam" and r["subset"].startswith("aime")]),
        ("math_omni_math", [r for r in rows if r["suite"] == "math_xfam" and r["subset"].startswith("omnimath")]),
        ("pddl_explicit_blocksworld", [r for r in rows if r["suite"] == "pddl_explicit" and "blocksworld" in r["subset"]]),
        ("pddl_explicit_gripper", [r for r in rows if r["suite"] == "pddl_explicit" and "gripper" in r["subset"]]),
        ("pddl_abstract_blocksworld", [r for r in rows if r["suite"] == "pddl_abstract" and "blocksworld" in r["subset"]]),
        ("pddl_abstract_gripper", [r for r in rows if r["suite"] == "pddl_abstract" and "gripper" in r["subset"]]),
        ("Tier_A_OpenWeight", [r for r in rows if r["tier"].startswith("A_")]),
        ("Tier_B_ClosedAPI", [r for r in rows if r["tier"].startswith("B_")]),
        ("Healthy_4", [r for r in rows if r["suite"] != "pddl_abstract"]),
        ("ALL_SUITES", rows),
    ]
    for gname, grs in subset_groups:
        c0 = float(np.mean([r["os"]["v_pass"] and r["os"]["y_gold"] for r in grs]))
        u0 = float(np.mean([r["os"]["v_pass"] and not r["os"]["y_gold"] for r in grs]))
        d0 = float(np.mean([not r["os"]["v_pass"] and not r["os"]["y_gold"] for r in grs]))
        r0 = float(np.mean([not r["os"]["v_pass"] and r["os"]["y_gold"] for r in grs]))
        suite_summaries[gname] = {
            "n_instances": len(grs),
            "n_unique_problems": len({(r["suite"], r["task_id"]) for r in grs}),
            "c0": round(c0, 4), "u0": round(u0, 4), "d0": round(d0, 4), "r0": round(r0, 4),
            "verifier_precision": round(c0 / (c0 + u0), 4) if (c0 + u0) > 0 else None,
        }

    # 2. Laundering contrasts on D (REP-2 vs RED-2 AND REP-2 vs RV-2)
    laundering = {}
    laundering_rv = {}
    l_groups = [(s, [r for r in rows if r["suite"] == s]) for s in SUITE_ORDER]
    l_groups += [
        ("math_aime_2024_2025", [r for r in rows if r["suite"] == "math_xfam" and r["subset"].startswith("aime")]),
        ("math_omni_math", [r for r in rows if r["suite"] == "math_xfam" and r["subset"].startswith("omnimath")]),
        ("ALL_CODE_LCB_BCB", [r for r in rows if r["suite"] in ("lcb_code", "bcb_code")]),
        ("pddl_stratified", [r for r in rows if r["suite"] in ("pddl_explicit", "pddl_abstract")]),
        ("Healthy_4", [r for r in rows if r["suite"] != "pddl_abstract"]),
        ("Tier_A_OpenWeight", [r for r in rows if r["tier"].startswith("A_")]),
        ("Tier_B_ClosedAPI", [r for r in rows if r["tier"].startswith("B_")]),
        ("Tier_B_pddl_abstract", [r for r in rows if r["tier"].startswith("B_") and r["suite"] == "pddl_abstract"]),
        ("Tier_B_lcb_code", [r for r in rows if r["tier"].startswith("B_") and r["suite"] == "lcb_code"]),
        ("Tier_B_bcb_code", [r for r in rows if r["tier"].startswith("B_") and r["suite"] == "bcb_code"]),
        ("Clean_Cells_Pooled", [r for r in rows if not ((r["model"] == "gemini-2.5-flash" and r["suite"] == "math_xfam") or (r["tier"].startswith("A_") and r["suite"].startswith("pddl_")))]),
        ("Clean_Cells_Tier_B", [r for r in rows if r["tier"].startswith("B_") and not (r["model"] == "gemini-2.5-flash" and r["suite"] == "math_xfam")]),
        ("Clean_Matched_Tier_B", [r for r in rows if r["tier"].startswith("B_") and not (r["model"] == "claude-haiku-4-5" and r["suite"].startswith("pddl_")) and not (r["model"] == "gemini-2.5-flash" and r["suite"] == "math_xfam")]),
        ("Code_Only_Tier_B", [r for r in rows if r["tier"].startswith("B_") and r["suite"] in ("lcb_code", "bcb_code")]),
        ("Code_Only_Tier_A", [r for r in rows if r["tier"].startswith("A_") and r["suite"] in ("lcb_code", "bcb_code")]),
        ("Clean_Cells_Tier_A", [r for r in rows if r["tier"].startswith("A_") and not r["suite"].startswith("pddl_")]),
        ("ALL_SUITES", rows),
    ]
    print("\n=== LAUNDERING CONTRAST ON D (REP-2 vs RED-2) ===")
    for gname, grs in l_groups:
        d_sub = [r for r in grs if not r["os"]["v_pass"] and not r["os"]["y_gold"]]
        if not d_sub:
            continue
        outs_rep = [outcome(r, "REP-2") for r in d_sub]
        outs_red = [outcome(r, "RED-2") for r in d_sub]
        outs_rv = [outcome(r, "RV-2") for r in d_sub]
        lr = [o[2] for o in outs_rep]
        ld = [o[2] for o in outs_red]
        lrv = [o[2] for o in outs_rv]
        n_acc_rep = sum(o[0] for o in outs_rep)
        n_acc_red = sum(o[0] for o in outs_red)
        n_acc_rv = sum(o[0] for o in outs_rv)
        fdr_rep = round(sum(lr) / n_acc_rep, 4) if n_acc_rep > 0 else 0.0
        fdr_red = round(sum(ld) / n_acc_red, 4) if n_acc_red > 0 else 0.0
        fdr_rv = round(sum(lrv) / n_acc_rv, 4) if n_acc_rv > 0 else 0.0
        p_rep_raw = (n_acc_rep / len(d_sub)) - float(np.mean(lr))
        p_red_raw = (n_acc_red / len(d_sub)) - float(np.mean(ld))
        dl_raw = float(np.mean(lr)) - float(np.mean(ld))
        lam_star = round((p_rep_raw - p_red_raw) / dl_raw, 2) if dl_raw > 1e-9 else None
        st = cluster_paired_stats(d_sub, lr, ld)
        st_rv = cluster_paired_stats(d_sub, lr, lrv)
        laundering[gname] = {
            "n_D": len(d_sub), "L_REP": round(float(np.mean(lr)), 4), "L_RED": round(float(np.mean(ld)), 4),
            "L_RV": round(float(np.mean(lrv)), 4),
            "p_REP_on_D": round(p_rep_raw, 4), "p_RED_on_D": round(p_red_raw, 4),
            "implied_lambda_star": lam_star,
            "n_acc_REP": n_acc_rep, "n_acc_RED": n_acc_red, "n_acc_RV": n_acc_rv,
            "fdr_rep_on_D": fdr_rep, "fdr_red_on_D": fdr_red, "fdr_rv_on_D": fdr_rv,
            "fdr_diff": round(fdr_rep - fdr_red, 4), **st,
        }
        laundering_rv[gname] = {
            "n_D": len(d_sub), "L_REP": round(float(np.mean(lr)), 4), "L_RV": round(float(np.mean(lrv)), 4),
            "fdr_rep_on_D": fdr_rep, "fdr_rv_on_D": fdr_rv, **st_rv,
        }
        print(f"  {gname:<22} n_D={len(d_sub):4d} (cl={st['n_clusters']:3d}): L_REP={np.mean(lr):.4f} L_RED={np.mean(ld):.4f} FDR=({fdr_rep:.3f} vs {fdr_red:.3f}) | diff={st['mean_diff']:+.4f} CI={st['ci95_cluster']} p={st['p_perm_cluster']:.4g}")

    # BigCodeBench k in {1, 2, 3} ablation
    bcb_k_ablation = eval_bcb_k_ablation(rows)
    print("\n=== BIGCODEBENCH VISIBLE-TEST ABLATION (k in {1,2,3}) ===")
    for kk, v in bcb_k_ablation.items():
        print(f"  {kk}: prec={v['verifier_precision']:.4f} c0={v['c0']:.4f} u0={v['u0']:.4f} | L_REP={v['L_REP_under_vk']:.4f} L_RED={v['L_RED_under_vk']:.4f} diff={v['mean_diff']:+.4f} p={v['p_perm_cluster']:.4g}")

    # 3. Competing-risks hazards overall + per suite
    def _haz(sub_rows):
        rej = [r for r in sub_rows if not r["os"]["v_pass"]]
        res = {"n_rej": len(rej)}
        for arm, key in (("REP", "rep"), ("RV", "rv"), ("RED", "red")):
            a1 = float(np.mean([r[key][0]["v_pass"] and r[key][0]["y_gold"] for r in rej])) if rej else 0.0
            b1 = float(np.mean([r[key][0]["v_pass"] and not r[key][0]["y_gold"] for r in rej])) if rej else 0.0
            s2 = [r for r in rej if not r[key][0]["v_pass"] and len(r[key]) >= 2]
            a2 = float(np.mean([r[key][1]["v_pass"] and r[key][1]["y_gold"] for r in s2])) if s2 else 0.0
            b2 = float(np.mean([r[key][1]["v_pass"] and not r[key][1]["y_gold"] for r in s2])) if s2 else 0.0
            entry = {"n_r1": len(rej), "a1": round(a1, 4), "b1": round(b1, 4), "n_r2": len(s2), "a2": round(a2, 4), "b2": round(b2, 4)}
            if arm == "RED":
                s3 = [r for r in s2 if not r[key][1]["v_pass"] and len(r[key]) >= 3]
                entry["n_r3"] = len(s3)
                entry["a3"] = round(float(np.mean([r[key][2]["v_pass"] and r[key][2]["y_gold"] for r in s3])), 4) if s3 else 0.0
                entry["b3"] = round(float(np.mean([r[key][2]["v_pass"] and not r[key][2]["y_gold"] for r in s3])), 4) if s3 else 0.0
            res[arm] = entry
        return res

    hazards = {"ALL_SUITES": _haz(rows), **{s: _haz([r for r in rows if r["suite"] == s]) for s in SUITE_ORDER}}

    # 4. Main Policy & Controller Evaluations (half5050 frozen + cv5) + Healthy-4 + Tier A/B + NonFloor-23 slices
    eval_results = {}
    healthy4_results = {}
    tier_results = {}
    nonfloor23_results = {}
    abstain_cal_half5050 = {}
    per_domain_eval = {}

    floor7_cells = {
        ("qwen2.5-7b-instruct", "pddl_explicit"),
        ("qwen2.5-7b-instruct", "pddl_abstract"),
        ("phi-4-mini-instruct", "pddl_explicit"),
        ("phi-4-mini-instruct", "pddl_abstract"),
        ("phi-4-mini-instruct", "math_xfam"),
        ("claude-haiku-4-5", "pddl_explicit"),
        ("claude-haiku-4-5", "pddl_abstract"),
    }

    for mode in ("half5050", "cv5"):
        eval_results[mode] = {}
        healthy4_results[mode] = {}
        tier_results[mode] = {}
        nonfloor23_results[mode] = {}
        per_domain_eval[mode] = {}
        global_p_ctrl = {cn: {} for cn in (
            "CAL-SWITCH-ZeroTgt", "CAL-SWITCH-ZeroTgt+Bet", "CAL-SWITCH-Shrink", "CAL-SWITCH-Shrink-Z2",
            "ABSTAIN-Gate-EB", "ABSTAIN-Gate-EB-Simul", "ABSTAIN-Gate-EB-Cell",
            "ABSTAIN-Gate-EmpBern-Simul30", "ABSTAIN-Gate-Bet-Simul30",
            "CAL-SWITCH-Bet-Z2", "CAL-SWITCH-Bet-Simul30",
            "CAL-SWITCH-Bet-REP2-Z2", "CAL-SWITCH-Bet-REP2-Simul30",
            "SPLIT-Bet+REP-OSG-Simul30", "SPLIT-Bet+REP-REP2-Simul30",
            "SPLIT-EB+REP-Cell",
        )}
        raw_tables = {}

        for lam in LAMBDAS:
            erows, rmap, abst_cal = eval_all_policies_and_controllers(rows, lam=lam, split_mode=mode)
            if mode == "half5050":
                abstain_cal_half5050[str(lam)] = abst_cal

            # Precompute all 14 baselines on erows
            base_vecs = {}
            for pol in FIXED_BASELINES:
                outs = [outcome(r, pol, conditional=False) for r in erows]
                base_vecs[pol] = {
                    "y": [o[1] for o in outs],
                    "ws": [o[2] for o in outs],
                    "u": [o[1] - lam * o[2] for o in outs],
                    "cg": [o[3] for o in outs],
                    "cv": [o[4] for o in outs],
                    "tok": [o[5] for o in outs],
                    "lat": [o[6] for o in outs],
                }
            base_vecs["SPLIT-EB"] = rmap["SPLIT-EB"]

            lam_entry = {
                "n_eval_instances": len(erows),
                "n_eval_clusters": len({(r["suite"], r["task_id"]) for r in erows}),
                "baselines": {pol: summarize_vec(base_vecs[pol]) for pol in ALL_14_BASELINES},
                "controllers": {},
            }
            all_ctrl_names = (
                "CAL-SWITCH-ZeroTgt", "CAL-SWITCH-ZeroTgt+EB", "CAL-SWITCH-ZeroTgt+Bet",
                "CAL-SWITCH-Shrink", "CAL-SWITCH-Shrink-Z2", "CAL-SWITCH-LODO",
                "ABSTAIN-Gate-EB", "ABSTAIN-Gate-EB-Simul", "ABSTAIN-Gate-EB-Cell",
                "ABSTAIN-Gate-EmpBern-Simul30", "ABSTAIN-Gate-Bet-Simul30",
                "CAL-SWITCH-EB", "CAL-SWITCH-EB-Exact26", "CAL-SWITCH-EB-Tight",
                "CAL-SWITCH-Bet-Z2", "CAL-SWITCH-Bet-Simul30",
                "CAL-SWITCH-Bet-REP2-Z2", "CAL-SWITCH-Bet-REP2-Simul30",
                "SPLIT-Bet+REP-OSG-Simul30", "SPLIT-Bet+REP-REP2-Simul30",
                "SPLIT-EB+REP-Cell",
            )
            for cn in all_ctrl_names:
                cd = rmap[cn]
                comp = {}
                p_lam = {}
                for pol in ALL_14_BASELINES:
                    st = cluster_paired_stats(erows, cd["u"], base_vecs[pol]["u"])
                    comp[pol] = st
                    p_lam[pol] = st["p_perm_cluster"]
                    if cn in global_p_ctrl:
                        global_p_ctrl[cn][(str(lam), pol)] = st["p_perm_cluster"]
                holm_lam = apply_holm(p_lam)
                for pol in ALL_14_BASELINES:
                    comp[pol]["p_holm_per_lam"] = holm_lam[pol]
                comp["CAL-SWITCH-ZeroTgt+EB"] = cluster_paired_stats(erows, cd["u"], rmap["CAL-SWITCH-ZeroTgt+EB"]["u"])
                comp["SPLIT-EB+REP"] = cluster_paired_stats(erows, cd["u"], rmap["SPLIT-EB+REP"]["u"])
                comp["SPLIT-EB+REP-Cell"] = cluster_paired_stats(erows, cd["u"], rmap["SPLIT-EB+REP-Cell"]["u"])
                comp["CAL-SWITCH-Shrink-Z2"] = cluster_paired_stats(erows, cd["u"], rmap["CAL-SWITCH-Shrink-Z2"]["u"])
                if cn == "CAL-SWITCH-Shrink":
                    for cn2 in all_ctrl_names:
                        if cn2 != cn and cn2 not in comp:
                            comp[cn2] = cluster_paired_stats(erows, cd["u"], rmap[cn2]["u"])
                lam_entry["controllers"][cn] = {
                    **summarize_vec(cd),
                    "action_mix": {a: round(cd["acts"].count(a) / max(len(cd["acts"]), 1), 4) for a in sorted(set(cd["acts"]))},
                    "comparisons": comp,
                }
            lam_entry["posthoc_baselines"] = {
                "SPLIT-EB+REP": summarize_vec(rmap["SPLIT-EB+REP"]),
                "SPLIT-EB+REP-Cell": summarize_vec(rmap["SPLIT-EB+REP-Cell"]),
            }
            raw_tables[str(lam)] = lam_entry

            # Per-domain breakdown
            per_domain_eval[mode][str(lam)] = {}
            for s in SUITE_ORDER:
                s_idx = [i for i, r in enumerate(erows) if r["suite"] == s]
                per_domain_eval[mode][str(lam)][s] = {
                    "n": len(s_idx),
                    **{cn: round(float(np.mean([rmap[cn]["u"][i] for i in s_idx])), 4) for cn in all_ctrl_names},
                    "SPLIT-EB+REP": round(float(np.mean([rmap["SPLIT-EB+REP"]["u"][i] for i in s_idx])), 4),
                    **{pol: round(float(np.mean([base_vecs[pol]["u"][i] for i in s_idx])), 4) for pol in ALL_14_BASELINES},
                }

            # Post-hoc Clean-Cells slice (excl. gemini-2.5-flash|math_xfam truncation and Tier A PDDL 0/400 floor)
            if mode == "half5050":
                c_idx = [i for i, r in enumerate(erows) if not ((r["model"] == "gemini-2.5-flash" and r["suite"] == "math_xfam") or (r["tier"].startswith("A_") and r["suite"].startswith("pddl_")))]
                raw_tables[str(lam)]["clean_cells_posthoc"] = {
                    "n_instances": len(c_idx),
                    "CAL-SWITCH-Shrink": round(float(np.mean([rmap["CAL-SWITCH-Shrink"]["u"][i] for i in c_idx])), 4),
                    "CAL-SWITCH-Bet-Z2": round(float(np.mean([rmap["CAL-SWITCH-Bet-Z2"]["u"][i] for i in c_idx])), 4),
                    "CAL-SWITCH-ZeroTgt+EB": round(float(np.mean([rmap["CAL-SWITCH-ZeroTgt+EB"]["u"][i] for i in c_idx])), 4),
                    "SPLIT-EB+REP": round(float(np.mean([rmap["SPLIT-EB+REP"]["u"][i] for i in c_idx])), 4),
                    "SPLIT-EB+REP-Cell": round(float(np.mean([rmap["SPLIT-EB+REP-Cell"]["u"][i] for i in c_idx])), 4),
                    "REP-2": round(float(np.mean([base_vecs["REP-2"]["u"][i] for i in c_idx])), 4),
                }

            # Healthy-4 slice (excl. pddl_abstract)
            h_idx = [i for i, r in enumerate(erows) if r["suite"] != "pddl_abstract"]
            h_rows = [erows[i] for i in h_idx]
            h_entry = {
                "n_instances": len(h_rows),
                "n_clusters": len({(r["suite"], r["task_id"]) for r in h_rows}),
                "baselines": {pol: round(float(np.mean([base_vecs[pol]["u"][i] for i in h_idx])), 4) for pol in ALL_14_BASELINES},
                "controllers": {},
            }
            for cn in (
                "CAL-SWITCH-ZeroTgt", "CAL-SWITCH-ZeroTgt+Bet", "CAL-SWITCH-Shrink", "CAL-SWITCH-Shrink-Z2",
                "ABSTAIN-Gate-EB", "ABSTAIN-Gate-EB-Simul", "ABSTAIN-Gate-EB-Cell",
                "ABSTAIN-Gate-EmpBern-Simul30", "ABSTAIN-Gate-Bet-Simul30",
                "CAL-SWITCH-EB", "CAL-SWITCH-Bet-Z2", "CAL-SWITCH-Bet-Simul30",
                "CAL-SWITCH-Bet-REP2-Z2", "CAL-SWITCH-Bet-REP2-Simul30",
                "SPLIT-Bet+REP-OSG-Simul30", "SPLIT-Bet+REP-REP2-Simul30",
                "SPLIT-EB+REP-Cell",
            ):
                cu = [rmap[cn]["u"][i] for i in h_idx]
                comp_h = {}
                p_h = {}
                for pol in ALL_14_BASELINES:
                    up = [base_vecs[pol]["u"][i] for i in h_idx]
                    st_h = cluster_paired_stats(h_rows, cu, up, B_boot=4000, B_perm=100000)
                    comp_h[pol] = st_h
                    p_h[pol] = st_h["p_perm_cluster"]
                hh = apply_holm(p_h)
                for pol in ALL_14_BASELINES:
                    comp_h[pol]["p_holm_per_lam"] = hh[pol]
                h_entry["controllers"][cn] = {
                    "utility": round(float(np.mean(cu)), 4),
                    "c_total": round(float(np.mean([rmap[cn]["cg"][i] + rmap[cn]["cv"][i] for i in h_idx])), 3),
                    "comparisons": comp_h,
                }
            healthy4_results[mode][str(lam)] = h_entry

            # Tier A (Open-Weight) vs Tier B (Closed-API) slice
            tier_results[mode][str(lam)] = {}
            for tlabel, pref in (("Tier_A_OpenWeight", "A_"), ("Tier_B_ClosedAPI", "B_")):
                t_idx = [i for i, r in enumerate(erows) if r["tier"].startswith(pref)]
                tier_results[mode][str(lam)][tlabel] = {
                    "n_instances": len(t_idx),
                    **{cn: round(float(np.mean([rmap[cn]["u"][i] for i in t_idx])), 4) for cn in (
                        "CAL-SWITCH-ZeroTgt", "CAL-SWITCH-ZeroTgt+Bet", "CAL-SWITCH-Shrink", "CAL-SWITCH-Shrink-Z2",
                        "ABSTAIN-Gate-EB", "ABSTAIN-Gate-EB-Cell",
                        "ABSTAIN-Gate-EmpBern-Simul30", "ABSTAIN-Gate-Bet-Simul30",
                        "CAL-SWITCH-Bet-Z2", "CAL-SWITCH-Bet-Simul30",
                        "CAL-SWITCH-Bet-REP2-Z2", "CAL-SWITCH-Bet-REP2-Simul30",
                        "SPLIT-Bet+REP-OSG-Simul30", "SPLIT-Bet+REP-REP2-Simul30",
                        "SPLIT-EB+REP-Cell",
                    )},
                    **{pol: round(float(np.mean([base_vecs[pol]["u"][i] for i in t_idx])), 4) for pol in ("OS-Ship", "OS-Gate", "SR-Gate", "REP-2", "RED-2", "RED-3", "REP->RED", "SPLIT-EB", "ARR-FixedPoint", "ABSTAIN")},
                }

            # NonFloor-23 slice (excluding 4 Tier A 0/100 PDDL, phi-4-mini|math_xfam 1/100, and 2 Haiku near-zero PDDL cells)
            nf_idx = [i for i, r in enumerate(erows) if (r["model"], r["suite"]) not in floor7_cells]
            nonfloor23_results[mode][str(lam)] = {
                "n_instances": len(nf_idx),
                **{cn: round(float(np.mean([rmap[cn]["u"][i] for i in nf_idx])), 4) for cn in (
                    "CAL-SWITCH-ZeroTgt", "CAL-SWITCH-ZeroTgt+Bet", "CAL-SWITCH-Shrink", "CAL-SWITCH-Shrink-Z2",
                    "CAL-SWITCH-Bet-Z2", "CAL-SWITCH-Bet-Simul30",
                    "CAL-SWITCH-Bet-REP2-Z2", "CAL-SWITCH-Bet-REP2-Simul30",
                    "SPLIT-Bet+REP-OSG-Simul30", "SPLIT-Bet+REP-REP2-Simul30",
                    "SPLIT-EB+REP-Cell",
                )},
                **{pol: round(float(np.mean([base_vecs[pol]["u"][i] for i in nf_idx])), 4) for pol in ("OS-Gate", "REP-2", "RED-2", "REP->RED", "SPLIT-EB", "ARR-FixedPoint", "ABSTAIN")},
            }

        # Global 56-test Holm across 4 lambdas x 14 baselines
        g_holm = {cn: apply_holm(pd) for cn, pd in global_p_ctrl.items()}
        for lam_s, entry in raw_tables.items():
            for cn, gh in g_holm.items():
                for pol in ALL_14_BASELINES:
                    entry["controllers"][cn]["comparisons"][pol]["p_holm_global56"] = gh[(lam_s, pol)]
            eval_results[mode][lam_s] = entry

        print(f"\n=== CONTROLLER SUMMARY ({mode}, N={eval_results[mode]['1.0']['n_eval_instances']}, clusters={eval_results[mode]['1.0']['n_eval_clusters']}) ===")
        for lam_s in ("0.0", "0.5", "1.0", "2.0"):
            e = eval_results[mode][lam_s]
            zt = e["controllers"]["CAL-SWITCH-ZeroTgt"]
            sh = e["controllers"]["CAL-SWITCH-Shrink"]
            ab = e["controllers"]["ABSTAIN-Gate-EB"]
            sp = e["baselines"]["SPLIT-EB"]
            ar = e["baselines"]["ARR-FixedPoint"]
            r2 = e["baselines"]["RED-2"]
            r3 = e["baselines"]["RED-3"]
            rr = e["baselines"]["REP->RED"]
            print(f"  lam={lam_s}: ZeroTgt={zt['utility']:+.4f}({zt['c_total']:.2f}) Shrink={sh['utility']:+.4f}({sh['c_total']:.2f}) ABST-EB={ab['utility']:+.4f} | SPLIT-EB={sp['utility']:+.4f} ARR={ar['utility']:+.4f} RED2={r2['utility']:+.4f} RED3={r3['utility']:+.4f} REP->RED={rr['utility']:+.4f}")

    # 5. EB Bootstrap Activation Curve (Single-model |M|=1 on real collapsed cell qwen2.5-7b|math_xfam vs 29 non-collapsed cells)
    print("\n=== EB ACTIVATION CURVE (WHOLE-PROBLEM BOOTSTRAP, lam=1.0 & lam=2.0) ===")
    eb_curve = eval_eb_bootstrap_curve(rows, delta=0.05, trials_eb=600)
    for ls in ("1.0", "2.0"):
        print(f"  -- lam={ls} --")
        for kk, v in eb_curve[ls].items():
            print(f"    K={kk:>3}: Cons-EB={v['full_eb_cons_collapsed']} | Exact26={v['full_eb_26_collapsed']} | ABST-1={v['abstain_eb_1_collapsed']} | ABST-30={v['abstain_eb_30_collapsed']} | H29-1={v['abstain_eb_1_healthy29']}")

    # 6. math_xfam Verifier Transfer Ablation
    math_ver_ablation = eval_math_verifier_transfer(rows)
    print("\n=== MATH_XFAM VERIFIER TRANSFER ABLATION (CV5) ===")
    for kk, v in math_ver_ablation.items():
        print(f"  lam={kk}: {v}")

    # 7. Complete Transparent 30-Cell LOCO Audit
    loco = {
        "REP2_vs_SRShip_lam0": eval_loco_transparent(rows, ("REP-2", "SR-Ship"), lam=0.0),
        "REP2_vs_RED2_lam0": eval_loco_transparent(rows, ("REP-2", "RED-2"), lam=0.0),
        "REP2_vs_RED2_lam1": eval_loco_transparent(rows, ("REP-2", "RED-2"), lam=1.0),
    }
    print("\n=== 30-CELL LOCO AUDIT ===")
    for kk, v in loco.items():
        print(f"  {kk}: MAE={v['mae']} | Sign={v['sign_acc']}")

    # 8. |Z|=5 vs |Z|=2 Stratum-Granularity Ablation
    z_ablation = eval_z_granularity_ablation(rows)
    print("\n=== |Z|=5 VS |Z|=2 ABLATION ===")
    for mode in ("half5050", "cv5"):
        for ls in ("1.0", "2.0"):
            e = z_ablation[mode][ls]
            for cn in ("CAL-SWITCH-Shrink", "CAL-SWITCH-ZeroTgt", "CAL-SWITCH-LODO"):
                v = e[cn]
                print(f"  {mode} lam={ls} {cn}: Z5={v['u_z5']:+.4f} Z2={v['u_z2']:+.4f} diff={v['mean_diff']:+.4f} p={v['p_perm_cluster']:.4f}")

    # 9. Code-Only Interaction, Prop 2 Non-Stationary Count, Fail-Closed Math Counterfactual, and Live Follow-Up Audits
    code_interaction = eval_code_interaction_and_clean_matched(rows)
    cor21_nonstat = eval_cor21_nonstationary_count(rows)
    math_fail_closed = eval_math_fail_closed_counterfactual(rows)
    math_parse_audit = eval_math_parse_error_audit(rows)
    shrink_sens = eval_shrink_hyperparam_sensitivity(rows)
    compute_sens = eval_compute_cost_sensitivity(eval_results)
    cv5_nb, deficits_audit, stratum_audit, pddl_audit, v11_clean_sens = eval_cv5_nadeau_bengio_and_bet_deficits(rows)
    followup_audits = {}
    root_dir = Path(args.out).resolve().parent.parent
    causal_p = root_dir / "outputs" / "causal_bcb_k_summary.json"
    if causal_p.exists():
        cb_obj = json.loads(causal_p.read_text())
        causal_raw_p = root_dir / "data" / "followups" / "causal_bcb_k_study.jsonl"
        if causal_raw_p.exists():
            cb_obj["by_model_k"] = eval_causal_bcb_per_model(causal_raw_p)
        followup_audits["causal_bcb_k_study"] = cb_obj
    for pk in ("a", "b"):
        mp = root_dir / "data" / "followups" / f"math_audit_part_{pk}.json"
        if mp.exists():
            followup_audits[f"math_audit_part_{pk}"] = json.loads(mp.read_text())
    print("\n=== CODE-ONLY INTERACTION & FAIL-CLOSED MATH AUDIT ===")
    print(f"  Code interaction (Tier B - Tier A on D): {code_interaction['code_only_tierB_minus_tierA_interaction']:+.4f} CI={code_interaction['ci95_cluster']} p={code_interaction['p_perm_cluster']}")
    for ls, c21 in cor21_nonstat.items():
        print(f"  Prop 2 non-stationary REP->RED strictly dominates both REP-2 & RED-2 (lam={ls}): {c21['n_cells_strictly_dominant']}/30 cells")
    for ls, fcv in math_fail_closed["half5050_fail_closed"].items():
        print(f"  Fail-Closed half5050 lam={ls}: BetZ2={fcv['CAL-SWITCH-Bet-Z2']:+.4f} BetSim30={fcv['CAL-SWITCH-Bet-Simul30']:+.4f} ShrinkZ2={fcv['CAL-SWITCH-Shrink-Z2']:+.4f} SplitRepCell={fcv['SPLIT-EB+REP-Cell']:+.4f}")

    out = {
        "schema": "verirecover_confirmatory_results/v1",
        "integrity": {
            "n_instances": len(rows),
            "n_unique_problems": len(unique_probs),
            "n_models": len(models_present),
            "n_suites": len(suites_present),
            "models": models_present,
            "suites": suites_present,
            "api_err_skipped": api_err_skipped,
            "missing_y_gold": missing_ygold,
            "tier_a_instances": sum(1 for r in rows if r["tier"].startswith("A_")),
            "tier_b_instances": sum(1 for r in rows if r["tier"].startswith("B_")),
        },
        "suite_summaries": suite_summaries,
        "cells": cells,
        "laundering_contrast_on_D": laundering,
        "laundering_rep_vs_rv_on_D": laundering_rv,
        "bcb_visible_test_ablation": bcb_k_ablation,
        "competing_risks_hazards": hazards,
        "controller_evaluations": eval_results,
        "per_domain_evaluations": per_domain_eval,
        "healthy4_excl_pddl_abstract": healthy4_results,
        "tier_a_vs_tier_b_evaluations": tier_results,
        "nonfloor23_controller_evaluations": nonfloor23_results,
        "abstain_gate_eb_half5050_cal_decisions": abstain_cal_half5050,
        "eb_activation_curve_single_model": eb_curve,
        "math_xfam_verifier_transfer_ablation": math_ver_ablation,
        "loco_prediction_transparent_30cells": loco,
        "z_granularity_ablation": z_ablation,
        "code_only_interaction": code_interaction,
        "cor21_nonstationary_count": cor21_nonstat,
        "math_fail_closed_counterfactual": math_fail_closed,
        "math_parse_error_audit": math_parse_audit,
        "shrink_hyperparam_sensitivity": shrink_sens,
        "compute_cost_sensitivity": compute_sens,
        "cv5_nadeau_bengio": cv5_nb,
        "bet_realized_deficits_audit": deficits_audit,
        "stratum_counts_audit": stratum_audit,
        "pddl_floor_mechanism_audit": pddl_audit,
        "v11_clean_laundering_sensitivity": v11_clean_sens,
        "followup_audits": followup_audits,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\nWROTE FROZEN CONFIRMATORY RESULTS -> {out_p}")


if __name__ == "__main__":
    main()
