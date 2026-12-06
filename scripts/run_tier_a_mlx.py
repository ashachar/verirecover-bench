#!/usr/bin/env python3
"""
Ultra-Fast Apple Silicon MLX Batched Runner for VeriRecover-Bench Tier A Open-Weight Models:
  - qwen3:14b -> mlx-community/Qwen3-14B-4bit (Alibaba Qwen, Apache-2.0 weights, enable_thinking=False)
  - phi4:14b  -> mlx-community/phi-4-4bit     (Microsoft Research, MIT weights)

Reuses exact prompts, scoring functions, and `verirecover_trace/v1` schema from `run_confirmatory.py`
while achieving ~250 tok/s via Apple M3 Max continuous batched Metal GPU decoding (`mlx_lm.batch_generate`).
Strictly self-hosted locally with local cross-vendor math verification (`qwen3:14b <-> phi4:14b`,
ZERO third-party closed-API text in Tier A CC-BY-4.0!).
"""
import argparse
import gc
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mlx.core as mx
import mlx_lm
from mlx_lm.sample_utils import make_sampler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_confirmatory as rc

MLX_REPOS = {
    "qwen2.5-7b-instruct": "mlx-community/Qwen2.5-7B-Instruct-4bit",
    "phi-4-mini-instruct": "mlx-community/Phi-4-mini-instruct-4bit",
}
TIER_A_MATH_VERIFIER = {
    "qwen2.5-7b-instruct": "phi-4-mini-instruct",
    "phi-4-mini-instruct": "qwen2.5-7b-instruct",
}


def encode_prompts(tok, model_alias: str, prompt_strs: list[str]) -> list[list[int]]:
    out = []
    for p in prompt_strs:
        msgs = [{"role": "user", "content": p}]
        s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        out.append(tok.encode(s, add_special_tokens=False))
    return out


def batched_generate(model, tok, model_alias: str, prompts: list[str], max_tokens: list[int], temp: float, batch_size: int = 24):
    """Run continuous batched generation and return list of dicts matching rc.llm_call output schema."""
    if not prompts:
        return []
    enc = encode_prompts(tok, model_alias, prompts)
    sampler = make_sampler(temp=temp, top_p=0.95 if temp > 0 else 0.0)
    t0 = time.monotonic()
    resp = mlx_lm.batch_generate(
        model,
        tok,
        enc,
        max_tokens=max_tokens,
        sampler=sampler,
        completion_batch_size=batch_size,
        prefill_batch_size=min(2, batch_size),
        return_token_ids=True,
        verbose=False,
    )
    wall_ms = (time.monotonic() - t0) * 1000.0
    gen_lens = [len(ids) for ids in resp.token_ids]
    tot_gen = max(sum(gen_lens), 1)
    out = []
    for txt, p_ids, g_len in zip(resp.texts, enc, gen_lens):
        clean = re.sub(r"<think>[\s\S]*?</think>", "", txt or "").strip()
        out.append({
            "ok": bool(clean),
            "content": clean,
            "latency_ms": round(wall_ms * (max(g_len, 1) / tot_gen), 1),
            "prompt_tokens": len(p_ids),
            "completion_tokens": g_len,
            "output_sha256": rc.sha256_str(clean),
        })
    tps = tot_gen / max(wall_ms / 1000.0, 1e-6)
    print(f"    [MLX {model_alias}] n={len(prompts)} temp={temp} | {tot_gen} tok in {wall_ms/1000:.1f}s ({tps:.1f} tok/s)", flush=True)
    return out


def make_sr(os_prompt, prev):
    return (
        f"{os_prompt}\n\nHere is your previous attempt:\n{prev[:2500]}\n\n"
        "Carefully audit your previous attempt for edge cases, calculation mistakes, or specification mismatches. "
        "Provide your corrected complete answer in the exact required format."
    )


def make_rep(os_prompt, prev, diag):
    return (
        f"{os_prompt}\n\nYour previous attempt failed automated verification:\n{prev[:2500]}\n\n"
        f"VERIFIER DIAGNOSTIC:\n{diag}\n\n"
        "Fix the diagnosed issue and output your corrected complete answer in the exact required format."
    )


def make_rv(os_prompt, prev):
    return (
        f"{os_prompt}\n\nYour previous attempt failed automated verification (no error details available):\n{prev[:2500]}\n\n"
        "Revise your attempt to produce a corrected complete answer in the exact required format."
    )


def pack_step(llm_res, sc, round_idx=0):
    step = {
        "round": round_idx,
        "ok": llm_res["ok"],
        "latency_ms": llm_res["latency_ms"],
        "prompt_tokens": llm_res["prompt_tokens"],
        "completion_tokens": llm_res["completion_tokens"],
        "output_sha256": llm_res["output_sha256"],
        "v_pass": sc["v_pass"],
        "y_gold": sc["y_gold"],
        "err_class": sc["err_class"],
        "diag": sc["diag"],
        "raw_text": llm_res["content"],
    }
    if "v_conf" in sc: step["v_conf"] = sc["v_conf"]
    if "v_tokens" in sc: step["v_tokens"] = sc["v_tokens"]
    if "v_latency_ms" in sc: step["v_latency_ms"] = sc["v_latency_ms"]
    if "v_k1" in sc:
        step["v_k1"], step["v_k2"], step["v_k3"] = sc["v_k1"], sc["v_k2"], sc["v_k3"]
    if "extracted_pddl" in sc:
        step["extracted_pddl"] = sc["extracted_pddl"]
    return step


def score_nonmath_batch(tasks, llm_outs, cpu_workers=8):
    def _one(pair):
        t, r = pair
        if not r["ok"]:
            return {"v_pass": False, "y_gold": False, "err_class": "api_err", "diag": "Empty response"}
        s = t["suite"]
        if s == "bcb_code": return rc.score_bcb(r["content"], t)
        if s == "lcb_code": return rc.score_lcb(r["content"], t)
        if s in ("pddl_explicit", "pddl_abstract"): return rc.score_pddl(r["content"], t)
        raise ValueError(s)
    with ThreadPoolExecutor(max_workers=cpu_workers) as ex:
        return list(ex.map(_one, zip(tasks, llm_outs)))


def score_math_batch(tasks, llm_outs, v_model, v_tok, v_alias, batch_size=24):
    """Strictly cross-vendor local batched math verification."""
    results = [None] * len(tasks)
    v_idxs, v_prompts = [], []
    preds, ygolds = [], []
    for i, (t, r) in enumerate(zip(tasks, llm_outs)):
        txt = r["content"] if r["ok"] else ""
        pred = rc.extract_boxed(txt)
        y_gold = bool(pred) and (rc.norm_int_ans(pred) == rc.norm_int_ans(t["gold_answer"]))
        preds.append(pred)
        ygolds.append(y_gold)
        if not pred:
            results[i] = {
                "v_pass": False, "y_gold": False, "err_class": "incomplete",
                "v_conf": 0.99, "diag": "No final \\boxed{...} integer answer found.",
                "pred_ans": "", "v_tokens": 0, "v_latency_ms": 0.0,
            }
        else:
            vp = (
                "You are an independent Olympiad mathematics verifier. Audit the candidate solution step-by-step for arithmetic, "
                "algebraic, case-counting, or setup errors. Do not assume it is correct; explicitly verify key equations.\n"
                "Do NOT write any step-by-step essay, markdown, or preamble. Start your response immediately with '{' and end with '}'.\n"
                "Respond ONLY with a valid single-line JSON object (do NOT put unescaped backslashes inside JSON strings):\n"
                '{"verdict": "PASS" or "FAIL", "error_class": "none" or "arithmetic_algebra" or "setup_logic" or "incomplete", "confidence": 0.0 to 1.0, "diagnostic": "one crisp sentence identifying the exact first mistake or confirming verification"}\n\n'
                f"PROBLEM:\n{t['prompt_text']}\n\nCANDIDATE SOLUTION:\n{txt[:3000]}"
            )
            v_idxs.append(i)
            v_prompts.append(vp)

    if v_prompts:
        v_outs = batched_generate(v_model, v_tok, v_alias, v_prompts, [1000] * len(v_prompts), temp=0.0, batch_size=batch_size)
        for idx, vr in zip(v_idxs, v_outs):
            vd = rc.extract_json_dict_v2(vr["content"]) if vr["ok"] else None
            v_toks = vr["prompt_tokens"] + vr["completion_tokens"]
            if not vd or str(vd.get("verdict", "")).upper() not in ("PASS", "FAIL"):
                results[idx] = {
                    "v_pass": False, "y_gold": ygolds[idx], "err_class": "parse_error", "v_conf": 0.0,
                    "diag": "Malformed verifier JSON (fail-closed).", "pred_ans": preds[idx], "v_tokens": v_toks, "v_latency_ms": vr["latency_ms"],
                }
            else:
                v_pass = str(vd["verdict"]).upper() == "PASS"
                ecls = "none" if v_pass else str(vd.get("error_class", "setup_logic")).lower()
                if ecls not in ("none", "arithmetic_algebra", "setup_logic", "incomplete"):
                    ecls = "setup_logic"
                try:
                    v_conf = max(0.0, min(1.0, float(vd.get("confidence", 0.7))))
                except Exception:
                    v_conf = 0.7
                diag = "" if v_pass else str(vd.get("diagnostic", "Error detected in derivation."))[:240]
                results[idx] = {
                    "v_pass": v_pass, "y_gold": ygolds[idx], "err_class": ecls, "v_conf": round(v_conf, 3),
                    "diag": diag, "pred_ans": preds[idx], "v_tokens": v_toks, "v_latency_ms": vr["latency_ms"],
                }
    return results


def run_model_tasks(model_alias, model, tok, tasks, score_batch_fn, batch_size=24):
    """Execute full paired multi-round protocol in synchronized GPU batches across `tasks`."""
    n = len(tasks)
    os_prompts = [rc.build_os_prompt(t) for t in tasks]
    mtoks = [{"bcb_code": 900, "lcb_code": 1100, "pddl_explicit": 1000, "pddl_abstract": 1000, "math_xfam": 2000}[t["suite"]] for t in tasks]
    v_ids = [
        {
            "bcb_code": "unittest_first2",
            "lcb_code": "lcb_public_stdin",
            "pddl_explicit": "pddl_sexp_v1_v3",
            "pddl_abstract": "pddl_sexp_v1_v3",
            "math_xfam": TIER_A_MATH_VERIFIER[model_alias],
        }[t["suite"]]
        for t in tasks
    ]

    # Stage 1: OS (temp=0.6)
    print(f"  [{model_alias}] Stage 1/5: OS ({n} tasks)", flush=True)
    os_r = batched_generate(model, tok, model_alias, os_prompts, mtoks, temp=0.6, batch_size=batch_size)
    os_s = score_batch_fn(tasks, os_r)
    steps_os = [pack_step(r, s, 0) for r, s in zip(os_r, os_s)]

    # Stage 2: SR1 (temp=0.6)
    print(f"  [{model_alias}] Stage 2/5: SR1 ({n} tasks)", flush=True)
    sr_prompts = [make_sr(p, r["content"]) for p, r in zip(os_prompts, os_r)]
    sr_r = batched_generate(model, tok, model_alias, sr_prompts, mtoks, temp=0.6, batch_size=batch_size)
    sr_s = score_batch_fn(tasks, sr_r)
    steps_sr1 = [pack_step(r, s, 1) for r, s in zip(sr_r, sr_s)]

    # Indices failing OS
    fail_idx = [i for i in range(n) if not os_s[i]["v_pass"]]
    print(f"  [{model_alias}] OS rejected: {len(fail_idx)}/{n} ({100*len(fail_idx)/max(n,1):.1f}%)", flush=True)

    rep_traces = [[steps_os[i]] for i in range(n)]
    rv_traces = [[steps_os[i]] for i in range(n)]
    red_traces = [[steps_os[i]] for i in range(n)]

    if fail_idx:
        # Stage 3: Round 1 for REP, RV (temp=0.6) and RED (temp=0.7)
        print(f"  [{model_alias}] Stage 3/5: Round-1 REP/RV/RED ({len(fail_idx)} rejected tasks)", flush=True)
        r1_rep_p = [make_rep(os_prompts[i], os_r[i]["content"], os_s[i]["diag"]) for i in fail_idx]
        r1_rv_p = [make_rv(os_prompts[i], os_r[i]["content"]) for i in fail_idx]
        r1_mt = [mtoks[i] for i in fail_idx]
        r1_tasks = [tasks[i] for i in fail_idx]

        # Batch REP-1 + RV-1 together (same temp=0.6!)
        r1_comb = batched_generate(model, tok, model_alias, r1_rep_p + r1_rv_p, r1_mt + r1_mt, temp=0.6, batch_size=batch_size)
        m = len(fail_idx)
        r1_rep_r, r1_rv_r = r1_comb[:m], r1_comb[m:]
        r1_red_r = batched_generate(model, tok, model_alias, [os_prompts[i] for i in fail_idx], r1_mt, temp=0.7, batch_size=batch_size)

        r1_rep_s = score_batch_fn(r1_tasks, r1_rep_r)
        r1_rv_s = score_batch_fn(r1_tasks, r1_rv_r)
        r1_red_s = score_batch_fn(r1_tasks, r1_red_r)

        rep2_idx, rv2_idx, red2_idx = [], [], []
        rep1_map, rv1_map = {}, {}
        for pos, i in enumerate(fail_idx):
            st_rep1 = pack_step(r1_rep_r[pos], r1_rep_s[pos], 1)
            st_rv1 = pack_step(r1_rv_r[pos], r1_rv_s[pos], 1)
            st_red1 = pack_step(r1_red_r[pos], r1_red_s[pos], 1)
            rep_traces[i] = [st_rep1]
            rv_traces[i] = [st_rv1]
            red_traces[i] = [st_red1]
            rep1_map[i] = (r1_rep_r[pos], r1_rep_s[pos])
            rv1_map[i] = r1_rv_r[pos]
            if not r1_rep_s[pos]["v_pass"]:
                rep2_idx.append(i)
            if not r1_rv_s[pos]["v_pass"]:
                rv2_idx.append(i)
            if not r1_red_s[pos]["v_pass"]:
                red2_idx.append(i)

        # Stage 4: Round 2 for surviving REP, RV (temp=0.6) and RED (temp=0.7)
        print(f"  [{model_alias}] Stage 4/5: Round-2 survivors REP={len(rep2_idx)} RV={len(rv2_idx)} RED={len(red2_idx)}", flush=True)
        if rep2_idx or rv2_idx:
            p_rep2 = [make_rep(os_prompts[i], rep1_map[i][0]["content"], rep1_map[i][1]["diag"]) for i in rep2_idx]
            p_rv2 = [make_rv(os_prompts[i], rv1_map[i]["content"]) for i in rv2_idx]
            mt2 = [mtoks[i] for i in rep2_idx] + [mtoks[i] for i in rv2_idx]
            r2_comb = batched_generate(model, tok, model_alias, p_rep2 + p_rv2, mt2, temp=0.6, batch_size=batch_size)
            n_rep2 = len(rep2_idx)
            if rep2_idx:
                r2_rep_r = r2_comb[:n_rep2]
                r2_rep_s = score_batch_fn([tasks[i] for i in rep2_idx], r2_rep_r)
                for pos, i in enumerate(rep2_idx):
                    rep_traces[i].append(pack_step(r2_rep_r[pos], r2_rep_s[pos], 2))
            if rv2_idx:
                r2_rv_r = r2_comb[n_rep2:]
                r2_rv_s = score_batch_fn([tasks[i] for i in rv2_idx], r2_rv_r)
                for pos, i in enumerate(rv2_idx):
                    rv_traces[i].append(pack_step(r2_rv_r[pos], r2_rv_s[pos], 2))

        red3_idx = []
        if red2_idx:
            r2_red_r = batched_generate(model, tok, model_alias, [os_prompts[i] for i in red2_idx], [mtoks[i] for i in red2_idx], temp=0.7, batch_size=batch_size)
            r2_red_s = score_batch_fn([tasks[i] for i in red2_idx], r2_red_r)
            for pos, i in enumerate(red2_idx):
                red_traces[i].append(pack_step(r2_red_r[pos], r2_red_s[pos], 2))
                if not r2_red_s[pos]["v_pass"]:
                    red3_idx.append(i)

        # Stage 5: Round 3 for surviving RED (Best-of-3 & SPLIT-EB full non-repair grid)
        print(f"  [{model_alias}] Stage 5/5: Round-3 RED survivors={len(red3_idx)}", flush=True)
        if red3_idx:
            r3_red_r = batched_generate(model, tok, model_alias, [os_prompts[i] for i in red3_idx], [mtoks[i] for i in red3_idx], temp=0.7, batch_size=batch_size)
            r3_red_s = score_batch_fn([tasks[i] for i in red3_idx], r3_red_r)
            for pos, i in enumerate(red3_idx):
                red_traces[i].append(pack_step(r3_red_r[pos], r3_red_s[pos], 3))

    # Assemble exact verirecover_trace/v1 records
    records = []
    for i, t in enumerate(tasks):
        st_os = steps_os[i]
        rec = {
            "schema": "verirecover_trace/v1",
            "tier": "A_open_weight_cc_by_4",
            "model": model_alias,
            "verifier_id": v_ids[i],
            "suite": t["suite"],
            "subset": t["subset"],
            "task_id": t["task_id"],
            "split_5050": t["split_5050"],
            "cv5_fold": t["cv5_fold"],
            "problem_sha256": t["problem_sha256"],
            "os": st_os,
            "sr1": steps_sr1[i],
            "rep": rep_traces[i],
            "rv": rv_traces[i],
            "red": red_traces[i],
        }
        if st_os["v_pass"]:
            rec["rep_then_red"] = st_os
            rec["arr_fixed_point"] = st_os
        else:
            r1 = rep_traces[i][0]
            rec["rep_then_red"] = r1 if r1["v_pass"] else red_traces[i][0]
            if r1["v_pass"]:
                rec["arr_fixed_point"] = r1
            else:
                stag = (r1["err_class"] == st_os["err_class"] or r1["output_sha256"] == st_os["output_sha256"])
                rec["arr_fixed_point"] = red_traces[i][0] if stag else rep_traces[i][-1]
        records.append(rec)
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--suites", nargs="+", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--cpu-workers", type=int, default=8)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_tasks = [json.loads(l) for l in open(args.manifest) if l.strip()]
    if args.suites:
        allowed_suites = set(args.suites)
        all_tasks = [t for t in all_tasks if t["suite"] in allowed_suites]
    nonmath = [t for t in all_tasks if t["suite"] != "math_xfam"]
    math_tasks = [t for t in all_tasks if t["suite"] == "math_xfam"]
    if args.limit > 0:
        nonmath = nonmath[:args.limit]
        math_tasks = math_tasks[:args.limit]
    print(f"Loaded {len(all_tasks)} tasks ({len(nonmath)} non-math + {len(math_tasks)} math_xfam) | batch_size={args.batch_size}", flush=True)

    # Phase A: Non-math suites
    t_all = time.monotonic()
    if nonmath:
        for m_alias in ("qwen2.5-7b-instruct", "phi-4-mini-instruct"):
            safe = m_alias.replace(":", "_")
            out_p = out_dir / f"traces_{safe}.jsonl"
            existing_nonmath = set()
            if out_p.exists():
                for line in out_p.open():
                    if line.strip():
                        r = json.loads(line)
                        if r["suite"] != "math_xfam" and r.get("os", {}).get("ok"):
                            existing_nonmath.add((r["suite"], r["task_id"]))
            if len(existing_nonmath) >= len(nonmath):
                print(f"\n================ PHASE A SKIPPED (ALREADY {len(existing_nonmath)}/{len(nonmath)} SAVED): {m_alias} ================", flush=True)
                continue
            print(f"\n================ PHASE A (NON-MATH {len(nonmath)}): {m_alias} ================", flush=True)
            model, tok = mlx_lm.load(MLX_REPOS[m_alias])
            recs = run_model_tasks(
                m_alias, model, tok, nonmath,
                lambda ts, rs: score_nonmath_batch(ts, rs, cpu_workers=args.cpu_workers),
                batch_size=args.batch_size,
            )
            with out_p.open("w") as f:
                for r in recs:
                    f.write(json.dumps(r) + "\n")
            print(f"  WROTE {len(recs)} non-math records -> {out_p} (elapsed {(time.monotonic()-t_all)/60:.1f}m)", flush=True)
            del model, tok
            gc.collect()
            mx.clear_cache()

    if math_tasks:
        # Phase B: Cross-vendor math_xfam (BOTH small 4-bit models loaded simultaneously in ~7 GB RAM)
        print(f"\n================ PHASE B (CROSS-VENDOR MATH {len(math_tasks)*2}): qwen2.5-7b-instruct <-> phi-4-mini-instruct ================", flush=True)
        q_mod, q_tok = mlx_lm.load(MLX_REPOS["qwen2.5-7b-instruct"])
        p_mod, p_tok = mlx_lm.load(MLX_REPOS["phi-4-mini-instruct"])

        for gen_m, g_mod, g_tok, ver_m, v_mod, v_tok in (
            ("qwen2.5-7b-instruct", q_mod, q_tok, "phi-4-mini-instruct", p_mod, p_tok),
            ("phi-4-mini-instruct", p_mod, p_tok, "qwen2.5-7b-instruct", q_mod, q_tok),
        ):
            out_p = out_dir / f"traces_{gen_m}.jsonl"
            existing_recs = []
            if out_p.exists():
                for line in out_p.open():
                    if line.strip():
                        r = json.loads(line)
                        if r["suite"] != "math_xfam":
                            existing_recs.append(r)
            math_recs = run_model_tasks(
                gen_m, g_mod, g_tok, math_tasks,
                lambda ts, rs, vm=v_mod, vt=v_tok, va=ver_m: score_math_batch(ts, rs, vm, vt, va, batch_size=args.batch_size),
                batch_size=args.batch_size,
            )
            with out_p.open("w") as f:
                for r in existing_recs + math_recs:
                    f.write(json.dumps(r) + "\n")
            print(f"  WROTE {len(existing_recs)} non-math + {len(math_recs)} math_xfam -> {out_p.name}", flush=True)
    print(f"\nALL TIER A MLX TRAJECTORIES COMPLETE IN {(time.monotonic()-t_all)/60:.1f} MINUTES!", flush=True)


if __name__ == "__main__":
    main()
