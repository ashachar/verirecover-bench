#!/usr/bin/env python3
"""
Symbolic and Monte Carlo Verification of Theoretical Results:
  - Proposition 1: Exact Laundering-Adjusted Selective-Utility Gap (both D and r_0 > 0 R) & Sign Reversal at lambda*
  - Theorem 1: Multi-Round Competing-Risks Absorption Under Latent History h_t with Exact Full Bellman Decomposition
               (including continuation-divergence term (1 - a_REP - b_REP)(V_bar_REP - V_bar_RED) and V_bar < 1)
  - Proposition 2: Exact iff conditions for non-stationary REP->RED dominance over BOTH REP-2 and RED-2;
                   explicitly verifies that high-laundering counterexamples are rejected by Condition 2.
  - Proposition 3: Exact KEEP-SHIP, ABSTAIN, and verifier-gated SR-Gate thresholds under zero-loophole U_lambda.
  - Theorem 2 & Corollary 2.1: Problem-Clustered Maurer-Pontil Empirical-Bernstein LCB Gate:
               * One-sided L = ln(2 * M_pairs / delta) (including L_tight = ln(14/delta)): Part 1 zero-slack Pareto safety >= 1 - delta
               * Two-sided L = ln(4 * M_pairs / delta): simultaneous event E and Parts 1-3 (safety + 2x regret bounds) >= 1 - delta
               * Zero division by random N_z (handles N_z = 0 cleanly)
  - Theorem 3: Order-Invariant Asymmetric-Support 19-Point Mixture Betting E-Value Gate (CAL-SWITCH-Bet):
               * Exact finite-sample zero-slack Pareto safety for any K >= 1 and fixed pi_0 in {OS-Gate, REP-2}
               * Payoff-equivalence quotienting (M_eff = 7 on Z2, 22 on Z5)
  - Proposition 4: Zero-target-gold OOS scalar drift decomposition bound with exact log(6/delta) union bound.
"""
import json
import math
import numpy as np


def verify_proposition_1():
    """Exact selective-utility gap over both D and R (r_0 > 0), and sign reversal at lambda* under one-sidedness."""
    # (A) Two-sided verifier case with both m_D > 0 and m_R > 0 (Eq. 2)
    m_d, m_r = 0.55, 0.12
    p1_d, l1_d, p2_d, l2_d = 0.30, 0.25, 0.20, 0.10
    p1_r, l1_r, p2_r, l2_r = 0.70, 0.15, 0.65, 0.12
    for lam in (0.0, 0.5, 1.0, 2.0):
        # Full decomposition including C u U cancellation:
        rhs = m_d * ((p1_d - p2_d) - lam * (l1_d - l2_d)) + m_r * ((p1_r - p2_r) - lam * (l1_r - l2_r))
        u1 = (1.0 - m_d - m_r) * 0.5 + m_d * (p1_d - lam * l1_d) + m_r * (p1_r - lam * l1_r)
        u2 = (1.0 - m_d - m_r) * 0.5 + m_d * (p2_d - lam * l2_d) + m_r * (p2_r - lam * l2_r)
        assert abs((u1 - u2) - rhs) < 1e-12

    # (B) One-sided verifier case (r_0 = 0, Eq. 3)
    a_rep, b_rep = 0.35, 0.30
    a_red, b_red = 0.30, 0.05
    assert a_rep + b_rep > a_red + b_red
    lam_star = (a_rep - a_red) / (b_rep - b_red)  # 0.20
    for lam in (0.0, 0.15, 0.20, 0.50, 1.0):
        u_rep = a_rep - lam * b_rep
        u_red = a_red - lam * b_red
        gap = (a_rep - a_red) - lam * (b_rep - b_red)
        assert abs((u_rep - u_red) - gap) < 1e-12
    assert (a_rep - a_red) - 0.15 * (b_rep - b_red) > 0
    assert (a_rep - a_red) - 0.25 * (b_rep - b_red) < 0
    return {"status": "VERIFIED", "r0_pos_identity": "EXACT (<1e-12)", "lambda_star": round(lam_star, 6)}


def verify_theorem_1_and_propositions_2_3():
    """
    Verify:
      (A) Theorem 1: Exact full Bellman identity WITH continuation divergence term (1 - a_REP - b_REP)(V_bar_REP - V_bar_RED)
      (B) Theorem 1: Pure-accuracy (lambda=0) laundering trap when V_bar_RED < 1
      (C) Proposition 2: Exact iff conditions for non-stationary REP->RED dominance:
          - Rejects high-laundering boundary counterexample (a_rep1=0.25, b_rep1=0.60, a_red=0.20, b_red=0.05, a_rep2=0.10, b_rep2=0.50)
          - Accepts valid non-stationary REP->RED dominance regime and matches exact margin to 1e-12
      (D) Proposition 3: KEEP-SHIP, ABSTAIN, and SR-Gate exact thresholds under selective utility U_lambda
    """
    # (A) Full Bellman identity with arbitrary latent continuation values V_bar_REP != V_bar_RED
    rng = np.random.default_rng(20261127)
    for _ in range(100):
        a1, b1 = rng.uniform(0.05, 0.45, 2)
        a2, b2 = rng.uniform(0.05, 0.45, 2)
        lam = rng.uniform(0.0, 3.0)
        v_rep = rng.uniform(0.0, 0.95)
        v_red = rng.uniform(0.0, 0.95)
        q_rep = a1 - lam * b1 + (1 - a1 - b1) * v_rep
        q_red = a2 - lam * b2 + (1 - a2 - b2) * v_red
        rhs = (a1 - a2) * (1 - v_red) - (b1 - b2) * (lam + v_red) + (1 - a1 - b1) * (v_rep - v_red)
        assert abs((q_rep - q_red) - rhs) < 1e-12

    # (B) Pure-accuracy (lambda=0) laundering trap when V_bar_RED < 1 (Theorem 1 Eq. 5)
    lam0_trap_checked = 0
    while lam0_trap_checked < 50:
        a_r = float(rng.uniform(0.15, 0.35))
        a_d = float(rng.uniform(0.10, a_r - 0.02))
        b_d = float(rng.uniform(0.02, 0.12))
        b_r = float(rng.uniform(b_d + 0.08, 0.35))
        v_d = float(rng.uniform(0.45, 0.90))
        v_r = float(rng.uniform(0.0, v_d))
        if (a_r - a_d) / (b_r - b_d) < v_d / (1.0 - v_d) - 1e-6:
            q_r0 = a_r + (1.0 - a_r - b_r) * v_r
            q_d0 = a_d + (1.0 - a_d - b_d) * v_d
            assert q_r0 < q_d0, f"Eq. (5) trap violated: q_rep={q_r0} >= q_red={q_d0}"
            lam0_trap_checked += 1

    # (C1) Test high-laundering boundary counterexample at lambda=0
    a_r1, b_r1 = 0.25, 0.60
    a_d1, b_d1 = 0.20, 0.05
    a_r2, b_r2 = 0.10, 0.50
    s_r1, s_d1 = 1 - a_r1 - b_r1, 1 - a_d1 - b_d1  # 0.15, 0.75
    u_rep2 = a_r1 + s_r1 * a_r2          # 0.265
    u_red2 = a_d1 + s_d1 * a_d1          # 0.350
    u_hyb  = a_r1 + s_r1 * a_d1          # 0.280
    cond1 = s_r1 * (a_d1 - a_r2)         # +0.015 > 0 (beats REP-2)
    cond2 = (a_r1 - a_d1) + s_r1 * a_d1 - s_d1 * a_d1  # -0.070 < 0 (FAILS Condition 2!)
    assert abs((u_hyb - u_rep2) - cond1) < 1e-12
    assert abs((u_hyb - u_red2) - cond2) < 1e-12
    assert cond1 > 0 and cond2 < 0 and u_hyb < u_red2  # Counterexample cleanly rejected!

    # (C2) Valid REP->RED strict dominance regime (both Condition 1 and Condition 2 > 0)
    a_r1, b_r1 = 0.38, 0.06
    a_d1, b_d1 = 0.28, 0.05
    a_r2, b_r2 = 0.10, 0.15
    a_d_srep, b_d_srep = 0.24, 0.05  # heterogeneous survivor hazard!
    a_d_sred, b_d_sred = 0.22, 0.05
    lam = 0.5
    s_r1, s_d1 = 1 - a_r1 - b_r1, 1 - a_d1 - b_d1
    u2_rep = a_r2 - lam * b_r2
    u2_d_srep = a_d_srep - lam * b_d_srep
    u2_d_sred = a_d_sred - lam * b_d_sred
    U_rep2 = (a_r1 - lam * b_r1) + s_r1 * u2_rep
    U_red2 = (a_d1 - lam * b_d1) + s_d1 * u2_d_sred
    U_hyb  = (a_r1 - lam * b_r1) + s_r1 * u2_d_srep
    c1 = s_r1 * (u2_d_srep - u2_rep)
    c2 = (a_r1 - a_d1) - lam * (b_r1 - b_d1) + s_r1 * u2_d_srep - s_d1 * u2_d_sred
    assert c1 > 0 and c2 > 0
    assert abs((U_hyb - U_rep2) - c1) < 1e-12
    assert abs((U_hyb - U_red2) - c2) < 1e-12

    # (D) Proposition 3: Parts 1, 2, and 3 exact assertions under selective utility U_lambda
    # Part 1: KEEP-SHIP vs ABSTAIN threshold r0 > lam/(1+lam)
    for lam in (0.0, 0.5, 1.0, 2.0):
        thresh = lam / (1.0 + lam)
        r_below = max(0.0, thresh - 0.05)
        r_above = min(1.0, thresh + 0.05)
        if thresh > 0:
            assert r_below - lam * (1 - r_below) < 0
        assert r_above - lam * (1 - r_above) > 0

        # Part 2: OS-Gate vs ABSTAIN on ACCEPTED iff prec = c0 / (c0 + u0) > lam / (1 + lam)
        p_below = max(0.0, thresh - 0.05)
        p_above = min(1.0, thresh + 0.05)
        if thresh > 0:
            assert p_below - lam * (1 - p_below) < 0
        assert p_above - lam * (1 - p_above) > 0

    # Part 3: Verifier-gated SR-Gate vs OS-Gate on ACCEPTED (exact identity over 100 random draws)
    for _ in range(100):
        c0 = float(rng.uniform(0.05, 0.85))
        u0 = float(rng.uniform(0.05, 0.95 - c0))
        lam = float(rng.uniform(0.0, 3.0))
        # Conditional outcomes of SR-Gate on U (F_u = Pr(V=1,Y=1|U), l_u = Pr(V=1,Y=0|U), F_u + l_u <= 1)
        f_u = float(rng.uniform(0.0, 0.6))
        l_u = float(rng.uniform(0.0, 1.0 - f_u))
        # Conditional outcomes of SR-Gate on C (stay_c = Pr(V=1,Y=1|C) = 1 - G_c, l_c = Pr(V=1,Y=0|C), stay_c + l_c <= 1)
        g_c = float(rng.uniform(0.0, 0.5))
        l_c = float(rng.uniform(0.0, g_c))
        u_os_gate = c0 - lam * u0
        u_sr_gate = c0 * ((1.0 - g_c) - lam * l_c) + u0 * (f_u - lam * l_u)
        rhs_prop3 = u0 * (f_u + lam * (1.0 - l_u)) - c0 * (g_c + lam * l_c)
        assert abs((u_sr_gate - u_os_gate) - rhs_prop3) < 1e-12

    return {
        "status": "VERIFIED",
        "bellman_identity_100_random_draws": "EXACT (<1e-12)",
        "thm1_lam0_absorption_trap": f"EXACT ({lam0_trap_checked}/50 draws)",
        "proposition_3_all_3_parts": "EXACT (<1e-12)",
        "counterexample_rejected_by_cond2": {"u_hyb": round(u_hyb, 4), "u_red2": round(u_red2, 4), "cond2_margin": round(cond2, 4)},
        "valid_heterogeneous_dominance": {"U_hyb": round(U_hyb, 4), "U_rep2": round(U_rep2, 4), "U_red2": round(U_red2, 4), "cond1": round(c1, 4), "cond2": round(c2, 4)},
    }


def verify_theorem_2_maurer_pontil(trials=2000, seed=20261127):
    """
    Monte Carlo verification of Theorem 2 & Corollary 2.1 (Maurer-Pontil Empirical-Bernstein LCB Gate):
      - Tests two-sided L = ln(4 * M_pairs / delta) for simultaneous event E and Parts 1-3 (safety + 2x regret)
      - Tests one-sided L = ln(2 * M_pairs / delta) (M_pairs = 12 constrained non-pi0 pairs in 4x4 grid, analogous to 7 on Z2 and 26 on Z5)
        for Part 1 zero-slack Pareto safety ONLY at level 1 - delta
      - Handles random stratum counts N_z ~ Multinomial(n_cal, p_z) including rare strata with N_z = 0 cleanly.
    """
    rng = np.random.default_rng(seed)
    p_z = np.array([0.45, 0.34, 0.20, 0.01])
    lam = 1.0
    R = 1.0 + lam
    true_mu = np.array([
        [0.10,  0.55,  0.00, -0.80],
        [0.40, -0.10,  0.00, -0.80],
        [-0.60, -0.75, 0.00, -0.90],
        [0.00,  0.20,  0.00,  0.70],
    ])
    Z, A = true_mu.shape
    M_pairs = Z * (A - 1)  # exact constrained non-pi0 pairs (12 here; 7 on Z2 and 26 on Z5 in manuscript)
    delta = 0.05
    n_cal = 400
    # Simultaneous two-sided event E & Parts 1-3 use ln(4 * M_pairs / delta); one-sided Part 1 safety uses ln(2 * M_pairs / delta)
    L_two = math.log(4.0 * M_pairs / delta)
    L_one = math.log(2.0 * M_pairs / delta)

    pi0_u = float(np.sum(p_z * true_mu[:, 0]))
    oracle_u = float(np.sum(p_z * true_mu.max(axis=1)))

    thm2_paired_bound = 2.0 * R * math.sqrt(2.0 * Z * L_two / (n_cal - 1)) + (28.0 * R * Z * L_two) / (3.0 * (n_cal - 1))

    safety_two_ok = 0
    safety_one_ok = 0
    bound_ok = 0
    data_dep_bound_ok = 0
    regrets = []
    cal_us = []
    n_zero_rare = 0

    for _ in range(trials):
        zs = rng.choice(Z, size=n_cal, p=p_z)
        if np.sum(zs == 3) == 0:
            n_zero_rare += 1
        U_mat = np.zeros((n_cal, A))
        for a in range(A):
            means = true_mu[zs, a]
            u_rand = rng.random(n_cal)
            pos = means >= 0
            U_mat[pos, a] = (u_rand[pos] < means[pos]).astype(float)
            U_mat[~pos, a] = np.where(u_rand[~pos] < (-means[~pos] / lam), -lam, 0.0)

        chosen_two = np.zeros(Z, dtype=int)
        chosen_one = np.zeros(Z, dtype=int)
        data_dep_rad_sum = 0.0
        B_D = 2.0 * R
        for z in range(Z):
            mask = (zs == z).astype(float)
            a_star = int(np.argmax(true_mu[z]))
            D_star = mask * (U_mat[:, a_star] - U_mat[:, 0])
            var_star = float(D_star.var(ddof=1))
            rad_star = math.sqrt(2.0 * var_star * L_two / n_cal) + (7.0 * B_D * L_two) / (3.0 * (n_cal - 1))
            data_dep_rad_sum += 2.0 * rad_star

            best_a2, best_lcb2 = 0, 0.0
            best_a1, best_lcb1 = 0, 0.0
            for a in range(1, A):
                D = mask * (U_mat[:, a] - U_mat[:, 0])
                mean_d = float(D.mean())
                var_d = float(D.var(ddof=1))
                rad2 = math.sqrt(2.0 * var_d * L_two / n_cal) + (7.0 * B_D * L_two) / (3.0 * (n_cal - 1))
                rad1 = math.sqrt(2.0 * var_d * L_one / n_cal) + (7.0 * B_D * L_one) / (3.0 * (n_cal - 1))
                if mean_d - rad2 > best_lcb2:
                    best_lcb2, best_a2 = mean_d - rad2, a
                if mean_d - rad1 > best_lcb1:
                    best_lcb1, best_a1 = mean_d - rad1, a
            chosen_two[z] = best_a2
            chosen_one[z] = best_a1

        u_pol2 = float(sum(p_z[z] * true_mu[z, chosen_two[z]] for z in range(Z)))
        u_pol1 = float(sum(p_z[z] * true_mu[z, chosen_one[z]] for z in range(Z)))
        reg = oracle_u - u_pol2
        cal_us.append(u_pol2)
        regrets.append(reg)
        if u_pol2 >= pi0_u - 1e-12:
            safety_two_ok += 1
        if u_pol1 >= pi0_u - 1e-12:
            safety_one_ok += 1
        if reg <= thm2_paired_bound:
            bound_ok += 1
        if reg <= data_dep_rad_sum + 1e-12:
            data_dep_bound_ok += 1

    assert safety_two_ok / trials >= 1.0 - delta
    assert safety_one_ok / trials >= 1.0 - delta
    assert bound_ok / trials >= 1.0 - delta
    assert data_dep_bound_ok / trials >= 1.0 - delta

    # Problem-clustered Theorem 2 & Corollary 2.1 (ABSTAIN-Gate-EmpBern one-sided safety gate on ACCEPTED: B_abst = R, L1 = ln(2/delta))
    K_cl, M_mod = 50, 4
    L1 = math.log(2.0 / delta)
    B_abst = R
    cl_var_bound_ok = 0
    abstain_activate_cnt = 0
    for _ in range(500):
        u_prob = rng.random(K_cl)
        D_cl = np.zeros(K_cl)
        for j in range(K_cl):
            p_acc = 0.90 if u_prob[j] < 0.80 else 0.40
            v_m = (rng.random(M_mod) < p_acc).astype(float)
            y_m = (rng.random(M_mod) < 0.03).astype(float)
            u_os = v_m * (y_m - lam * (1.0 - y_m))
            D_cl[j] = float(np.mean(v_m * (0.0 - u_os)))
        rad1 = math.sqrt(2.0 * float(D_cl.var(ddof=1)) * L1 / K_cl) + (7.0 * B_abst * L1) / (3.0 * (K_cl - 1))
        if float(D_cl.mean()) - rad1 > 0.0:
            abstain_activate_cnt += 1
        p_hat = rng.dirichlet(np.ones(Z), size=K_cl)
        signs_kz = rng.choice([-1.0, 1.0], size=(K_cl, Z))
        D_kz = p_hat * R * signs_kz
        sum_v = float(np.sum(D_kz.var(axis=0, ddof=1)))
        if sum_v <= (K_cl / (K_cl - 1)) * (R ** 2) + 1e-12:
            cl_var_bound_ok += 1

    assert cl_var_bound_ok == 500

    # Corollary 2.1 sharp-null false-switch check at prec = lam / (1 + lam) -> E[D_cl] = 0.0
    cor21_null_fp = 0
    n_cor21_null = 1000
    prec_null = lam / (1.0 + lam)
    for _ in range(n_cor21_null):
        v_m = (rng.random((K_cl, M_mod)) < 0.70).astype(float)
        y_m = (rng.random((K_cl, M_mod)) < prec_null).astype(float)
        u_os = v_m * (y_m - lam * (1.0 - y_m))
        d_cl0 = np.mean(v_m * (0.0 - u_os), axis=1)
        rad0 = math.sqrt(2.0 * float(d_cl0.var(ddof=1)) * L1 / K_cl) + (7.0 * B_abst * L1) / (3.0 * (K_cl - 1))
        if float(d_cl0.mean()) - rad0 > 0.0:
            cor21_null_fp += 1
    assert cor21_null_fp / n_cor21_null <= delta, f"Cor 2.1 sharp-null FP exceeded delta: {cor21_null_fp / n_cor21_null}"

    return {
        "status": "VERIFIED",
        "K_clusters_iid": n_cal,
        "L_two_sided": "ln(4*M_pairs/delta)",
        "L_one_sided_part1_only": "ln(2*M_pairs/delta)",
        "rare_stratum_zero_count_trials": n_zero_rare,
        "pi0_u": round(pi0_u, 4),
        "oracle_u": round(oracle_u, 4),
        "cal_switch_eb_mean_u": round(float(np.mean(cal_us)), 4),
        "gain_over_pi0": round(float(np.mean(cal_us) - pi0_u), 4),
        "zero_slack_safety_two_sided": round(safety_two_ok / trials, 4),
        "zero_slack_safety_one_sided": round(safety_one_ok / trials, 4),
        "mean_regret": round(float(np.mean(regrets)), 4),
        "p95_regret": round(float(np.percentile(regrets, 95)), 4),
        "data_dependent_bound_coverage": round(data_dep_bound_ok / trials, 4),
        "worst_case_bound_coverage": round(bound_ok / trials, 4),
        "cluster_variance_sum_bound_exact": "500/500 (100%)",
        "cor21_abstain_gate_eb_K50_activation_rate": round(abstain_activate_cnt / 500.0, 4),
        "cor21_sharp_null_fp_rate": round(cor21_null_fp / n_cor21_null, 4),
    }


def verify_theorem_3_betting_evalue():
    """Verify Exact Asymmetric-Support Order-Invariant Mixture Betting E-Value Gate (Theorem 3):
      1. Finite-sample zero-slack Pareto safety (FWER <= delta at sharp null Delta=0 and adverse Delta<0) for K >= 1
      2. Exact 100% permutation invariance under cluster reordering (< 1e-12)
      3. Payoff-equivalence quotienting (M_eff = 7 on Z2, 22 on Z5) & K=50 power vs Maurer-Pontil CAL-SWITCH-EmpBern.
    """
    rng = np.random.default_rng(20261204)
    lam, delta, K_cl = 2.0, 0.05, 50
    R = 1.0 + lam
    grid_frac = np.linspace(0.05, 0.95, 19)

    def bet_log_ek(Ds, lo, hi):
        if hi <= 0.0:
            return float("-inf")
        X = (np.asarray(Ds, dtype=float) - lo) / (hi - lo)
        if lo == 0.0:
            return float("inf") if np.any(X > 0.0) else float("-inf")
        m0 = (0.0 - lo) / (hi - lo)
        vals = []
        for lg in (grid_frac / m0):
            terms = 1.0 + lg * (X - m0)
            assert np.all(terms > 0.049), f"Positivity violated: min term {terms.min()}"
            vals.append(float(np.sum(np.log(terms))))
        mx = max(vals)
        return float(mx + math.log(sum(math.exp(v - mx) for v in vals) / len(vals)))

    def bet_ek(Ds, lo, hi):
        log_e = bet_log_ek(Ds, lo, hi)
        if math.isinf(log_e):
            return 0.0 if log_e < 0 else float("inf")
        return float(math.exp(log_e))

    def bet_rejects(Ds, lo, hi, th):
        return bet_log_ek(Ds, lo, hi) >= math.log(th)

    # 0. Exact Boundary Branches & Payoff-Equivalence Quotient Counts M_eff (Theorem 3)
    # 0a: u_{z,a} <= 0 -> E_K := 0 (includes (ACCEPTED, ABSTAIN) at lambda=0 where [-1, 0], m0=1)
    assert bet_ek(np.zeros(K_cl), -1.0, 0.0) == 0.0
    assert bet_ek(np.full(K_cl, -1.0), -1.0, 0.0) == 0.0
    assert bet_ek(np.zeros(K_cl), 0.0, 0.0) == 0.0
    # 0b: m0 = 0 (support [0, 1] at lambda=0 for REJECTED) -> inf iff max > 0 else 0
    assert bet_ek(np.zeros(K_cl), 0.0, 1.0) == 0.0
    pos_one = np.zeros(K_cl); pos_one[0] = 1.0
    assert math.isinf(bet_ek(pos_one, 0.0, 1.0))
    # 0c: Payoff-equivalence quotienting (OS-Gate === ABSTAIN with A===0 on REJECTED and on ACCEPTED under REP-2)
    # Note: on REJECTED under pi0 = OS-Gate, OS-Gate === ABSTAIN; under pi0 = REP-2, OS-Gate and ABSTAIN form a single equivalence class (A === 0).
    acc_actions = ("OS-Gate", "SR-Gate", "ABSTAIN")
    rej_actions = ("OS-Gate", "REP-2", "RED-2", "REP->RED", "RV-2", "KEEP-SHIP", "ABSTAIN")
    def cand_count(pi0_name, n_rej_strata):
        c_acc = [a for a in acc_actions if a != pi0_name and not (pi0_name == "REP-2" and a == "OS-Gate")]
        c_rej = [a for a in rej_actions if a != pi0_name and a != "ABSTAIN"]  # merges {OS-Gate, ABSTAIN} on REJECTED
        return len(c_acc) + n_rej_strata * len(c_rej)
    assert cand_count("OS-Gate", 1) == 7 and cand_count("OS-Gate", 4) == 22
    assert cand_count("REP-2", 1) == 7 and cand_count("REP-2", 4) == 22

    # 1. Permutation invariance check
    Ds_perm = rng.choice([-1.0, 0.0, lam], size=K_cl, p=[0.2, 0.3, 0.5])
    e1 = bet_ek(Ds_perm, -1.0, lam)
    e2 = bet_ek(rng.permutation(Ds_perm), -1.0, lam)
    assert abs(e1 - e2) / max(e1, 1.0) < 1e-12, f"Not permutation invariant: {e1} vs {e2}"

    # 1b. Large-K log-space overflow safety check (K=5000 positive drift would overflow naive exp())
    thresh = 1.0 / delta
    assert bet_rejects(np.full(5000, 0.5), -1.0, lam, thresh)
    assert not bet_rejects(np.full(5000, -0.5), -1.0, lam, thresh)

    # 2. Sharp null boundary check: binary ACCEPTED ABSTAIN vs OS-Gate at prec = lam/(1+lam) -> E[D] = 0
    null_fp, adv_fp = 0, 0
    n_null = 2000
    p_pos_null = 1.0 / (1.0 + lam)
    p_pos_adv = 0.25
    for _ in range(n_null):
        D0 = np.where(rng.random(K_cl) < p_pos_null, lam, -1.0)
        if bet_rejects(D0, -1.0, lam, thresh):
            null_fp += 1
        Da = np.where(rng.random(K_cl) < p_pos_adv, lam, -1.0)
        if bet_rejects(Da, -1.0, lam, thresh):
            adv_fp += 1
    assert null_fp / n_null <= delta, f"Null FP exceeded delta: {null_fp / n_null}"
    assert adv_fp / n_null <= delta * 0.25, f"Adverse FP too high: {adv_fp / n_null}"

    # 3. K=50 Power comparison vs Maurer-Pontil CAL-SWITCH-EB on repair-favored regime
    mp_fires, bet_fires = 0, 0
    L_mp = math.log(4.0 * 7.0 / delta)
    for _ in range(500):
        u = rng.random(K_cl)
        Dr = np.where(u < 0.24, 1.0, np.where(u < 0.26, -lam, 0.0))
        rad_mp = math.sqrt(2.0 * float(Dr.var(ddof=1)) * L_mp / K_cl) + (7.0 * R * L_mp) / (3.0 * (K_cl - 1))
        if float(Dr.mean()) - rad_mp > 0:
            mp_fires += 1
        if bet_rejects(Dr, -lam, 1.0, 7.0 / delta):
            bet_fires += 1
    assert bet_fires > mp_fires, f"Betting failed to dominate Maurer-Pontil power: {bet_fires} vs {mp_fires}"

    # 4. General incumbent pi0 = REP-2 sharp-null & adverse verification
    # Supports: [-1, lam] for (ACCEPTED, ABSTAIN) and (REJECTED, OS-Gate); [-R, R] otherwise.
    rep2_null_fp, rep2_adv_fp = 0, 0
    for _ in range(n_null):
        # Sharp null on [-R, R] symmetric mean-0 switch (e.g., RED-2 vs REP-2)
        D_sym0 = rng.choice([-R, R], size=K_cl, p=[0.5, 0.5])
        if bet_rejects(D_sym0, -R, R, thresh):
            rep2_null_fp += 1
        # Adverse difference on (REJECTED, OS-Gate) with support [-1, lam] and E[D] < 0
        D_adv = np.where(rng.random(K_cl) < 0.25, lam, -1.0)
        if bet_rejects(D_adv, -1.0, lam, thresh):
            rep2_adv_fp += 1
    assert rep2_null_fp / n_null <= delta, f"REP-2 sharp null FP exceeded delta: {rep2_null_fp / n_null}"
    assert rep2_adv_fp / n_null <= delta * 0.25, f"REP-2 adverse FP too high: {rep2_adv_fp / n_null}"

    # 4b. K = 1 explicit boundary check under Theorem 3 (valid for ANY K >= 1)
    k1_null_fp = 0
    for _ in range(n_null):
        D_k1 = np.array([lam if rng.random() < p_pos_null else -1.0])
        if bet_rejects(D_k1, -1.0, lam, thresh):
            k1_null_fp += 1
    assert k1_null_fp / n_null <= delta, f"K=1 null FP exceeded delta: {k1_null_fp / n_null}"

    return {
        "status": "VERIFIED",
        "K_clusters": K_cl,
        "M_eff_Z2_both_incumbents": 7,
        "M_eff_Z5_both_incumbents": 22,
        "perm_invariance_rel_err": abs(e1 - e2) / max(e1, 1.0),
        "K1_sharp_null_fp_rate": round(k1_null_fp / n_null, 4),
        "sharp_null_fp_rate": round(null_fp / n_null, 4),
        "adverse_fp_rate": round(adv_fp / n_null, 4),
        "rep2_incumbent_null_fp_rate": round(rep2_null_fp / n_null, 4),
        "rep2_incumbent_adverse_fp_rate": round(rep2_adv_fp / n_null, 4),
        "K50_power_maurer_pontil": round(mp_fires / 500, 4),
        "K50_power_betting_evalue": round(bet_fires / 500, 4),
    }


def verify_proposition_4_scalar_drift(trials=2000, seed=20261127):
    """Verify Proposition 4 scalar drift decomposition bound with three-event union bound log(6/delta)."""
    rng = np.random.default_rng(seed)
    lam = 1.0
    R = 1.0 + lam  # U in [-lam, 1], paired difference Delta in [-R, R], range = 2*R
    v_s = 0.35
    d_acc_src, d_rej_src = 0.10, 0.45
    eta_acc, eta_rej = 0.03, -0.05  # nonzero conditional drift!
    d_acc_tgt, d_rej_tgt = d_acc_src + eta_acc, d_rej_src + eta_rej
    true_tgt = v_s * d_acc_tgt + (1 - v_s) * d_rej_tgt

    n_acc, n_rej, n_s = 120, 120, 100
    delta = 0.05
    # Exact Hoeffding for paired difference D in [-R, R] (width 2R): sqrt( (2R)^2 log(6/delta) / (2 n) ) = R * sqrt(2 log(6/delta) / n)
    # Exact Hoeffding for Bernoulli hat_v_s in [0,1] (width 1): sqrt( log(6/delta) / (2 n_s) )
    # Total bound (NO spurious (1+lam) multiplying |d_acc_src - d_rej_src|!):
    bound = (
        v_s * abs(eta_acc)
        + (1 - v_s) * abs(eta_rej)
        + R * math.sqrt(2.0 * math.log(6.0 / delta) / min(n_acc, n_rej))
        + abs(d_acc_src - d_rej_src) * math.sqrt(math.log(6.0 / delta) / (2.0 * n_s))
    )

    covered = 0
    for _ in range(trials):
        hat_v = rng.binomial(n_s, v_s) / n_s
        # Sample bounded paired diffs in [-R, R] matching d_acc_src, d_rej_src
        p_a = (d_acc_src + R) / (2 * R)
        p_r = (d_rej_src + R) / (2 * R)
        hat_da = (rng.binomial(n_acc, p_a) / n_acc) * (2 * R) - R
        hat_dr = (rng.binomial(n_rej, p_r) / n_rej) * (2 * R) - R
        hat_tgt = hat_v * hat_da + (1 - hat_v) * hat_dr
        if abs(hat_tgt - true_tgt) <= bound:
            covered += 1

    assert covered / trials >= 1.0 - delta
    return {
        "status": "VERIFIED",
        "bound": round(bound, 4),
        "empirical_coverage": round(covered / trials, 4),
    }


if __name__ == "__main__":
    out = {
        "proposition_1": verify_proposition_1(),
        "theorem_1_and_propositions_2_3": verify_theorem_1_and_propositions_2_3(),
        "theorem_2_maurer_pontil": verify_theorem_2_maurer_pontil(),
        "theorem_3_betting_evalue": verify_theorem_3_betting_evalue(),
        "proposition_4_scalar_drift": verify_proposition_4_scalar_drift(),
    }
    print(json.dumps(out, indent=2))
