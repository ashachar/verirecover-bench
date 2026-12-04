#!/usr/bin/env python3
"""
Genuine Causal BigCodeBench k in {1, 3} Intervention Study (VeriRecover-Bench Follow-Up 1).
Unlike the post-hoc gate sweep over k=2 trajectories, here the generator in REP-2 is genuinely
conditioned on the ACTUAL verifier diagnostic produced by running ONLY the first k in {1, 3}
unittest methods, and verifier gating uses v_k.

Supports:
  --mode tier_a  (Mac Apple Silicon MLX: reuses frozen OS raw_text from confirmatory data + causal k=1/3 REP/RED)
  --mode tier_b  (box omniroute API: generates matched OS + causal k=1/3 REP/RED for gemini-2.5-flash & gemini-3.1-flash-lite)
  --mode summarize (aggregates JSONL records into outputs/causal_bcb_k_summary.json)
"""
import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

BCB_CAUSAL_RUNNER = r'''
import json, os, sys, tempfile, unittest
data = json.loads(sys.stdin.read())
cand_code = data["cand_code"]
test_code = data["test_code"]
k = int(data["k"])

with tempfile.TemporaryDirectory() as td:
    os.chdir(td)
    ns = {"__name__": "cand_mod"}
    try:
        exec(cand_code, ns)
    except SyntaxError as e:
        print(json.dumps({"v_pass": False, "y_gold": False, "err_class": "syntax_runtime", "diag": f"SyntaxError line {e.lineno}: {e.msg}"}))
        sys.exit(0)
    except Exception as e:
        print(json.dumps({"v_pass": False, "y_gold": False, "err_class": "syntax_runtime", "diag": f"Exec {type(e).__name__}: {str(e)[:200]}"}))
        sys.exit(0)
    try:
        exec(test_code, ns)
    except Exception as e:
        print(json.dumps({"v_pass": False, "y_gold": False, "err_class": "syntax_runtime", "diag": f"Test load {type(e).__name__}: {str(e)[:200]}"}))
        sys.exit(0)
    tc_cls = next((v for v in ns.values() if isinstance(v, type) and issubclass(v, unittest.TestCase) and v is not unittest.TestCase), None)
    if tc_cls is None:
        print(json.dumps({"v_pass": False, "y_gold": False, "err_class": "syntax_runtime", "diag": "No TestCase class"}))
        sys.exit(0)
    names = sorted(unittest.TestLoader().getTestCaseNames(tc_cls))
    per_ok = []
    first_vis_err = None
    for idx, nm in enumerate(names):
        res = unittest.TestResult()
        unittest.TestSuite([tc_cls(nm)]).run(res)
        ok_i = res.wasSuccessful()
        per_ok.append(ok_i)
        if idx < k and not ok_i and first_vis_err is None:
            if res.errors:
                tb = res.errors[0][1]
                tail = [l.strip() for l in tb.strip().splitlines() if l.strip()][-1]
                first_vis_err = ("syntax_runtime", f"Runtime error in {nm}: {tail[:220]}")
            else:
                tb = res.failures[0][1]
                tail = [l.strip() for l in tb.strip().splitlines() if l.strip()][-1]
                first_vis_err = ("assertion_fail", f"Assertion failure in {nm}: {tail[:220]}")
    vk = all(per_ok[:k]) if len(per_ok) >= k else False
    y_all = all(per_ok) and len(per_ok) >= 4
    ec, dg = ("none", "") if vk else (first_vis_err or ("assertion_fail", "Visible test failed"))
    print(json.dumps({"v_pass": vk, "y_gold": y_all, "err_class": ec, "diag": dg}))
'''


def extract_python_code(text):
    m = re.findall(r"```(?:python)?\s*([\s\S]*?)```", text or "", re.I)
    return m[-1].strip() if m else (text or "").strip()


def score_bcb_k(text, task, k):
    code = extract_python_code(text)
    if not code:
        return {"v_pass": False, "y_gold": False, "err_class": "incomplete", "diag": "Empty code response"}
    try:
        proc = subprocess.run(
            [sys.executable, "-c", BCB_CAUSAL_RUNNER],
            input=json.dumps({"cand_code": code, "test_code": task["test_code"], "k": k}),
            text=True, capture_output=True, timeout=8.0,
        )
        lines = [l for l in proc.stdout.strip().splitlines() if l.strip()]
        if lines:
            d = json.loads(lines[-1])
            return {"v_pass": bool(d["v_pass"]), "y_gold": bool(d["y_gold"]), "err_class": d["err_class"], "diag": d["diag"]}
        return {"v_pass": False, "y_gold": False, "err_class": "syntax_runtime", "diag": (proc.stderr or "crash")[:200]}
    except subprocess.TimeoutExpired:
        return {"v_pass": False, "y_gold": False, "err_class": "timeout", "diag": "Execution timed out (8s)"}
    except Exception as e:
        return {"v_pass": False, "y_gold": False, "err_class": "syntax_runtime", "diag": str(e)[:200]}


def build_os_prompt(task):
    return (
        "Complete the following Python function according to the specification. "
        "Output ONLY complete runnable Python code inside a single ```python ... ``` block.\n\n"
        f"{task['prompt_text']}"
    )


def make_rep_prompt(os_prompt, prev, diag):
    return (
        f"{os_prompt}\n\nYour previous attempt failed automated verification:\n{prev[:2500]}\n\n"
        f"VERIFIER DIAGNOSTIC:\n{diag}\n\n"
        "Fix the diagnosed issue and output your corrected complete answer in the exact required format."
    )


def run_tier_a(args):
    import mlx_lm
    from mlx_lm.sample_utils import make_sampler

    manifest = {json.loads(l)["task_id"]: json.loads(l) for l in (ROOT / "data/confirmatory/problems_manifest_full.jsonl").open() if '"bcb_code"' in l}
    mlx_repos = {
        "qwen2.5-7b-instruct": "mlx-community/Qwen2.5-7B-Instruct-4bit",
        "phi-4-mini-instruct": "mlx-community/Phi-4-mini-instruct-4bit",
    }

    def encode(tok, prompts):
        return [tok.encode(tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True), add_special_tokens=False) for p in prompts]

    def bgen(model, tok, prompts, temp, max_tok=900, bs=24):
        if not prompts:
            return []
        enc = encode(tok, prompts)
        sampler = make_sampler(temp=temp, top_p=0.95 if temp > 0 else 0.0)
        resp = mlx_lm.batch_generate(model, tok, enc, max_tokens=[max_tok] * len(enc), sampler=sampler, completion_batch_size=bs, prefill_batch_size=min(2, bs), verbose=False)
        return [re.sub(r"<think>[\s\S]*?</think>", "", txt or "").strip() for txt in resp.texts]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing = set()
    if out_path.exists():
        for l in out_path.open():
            d = json.loads(l)
            existing.add((d["model"], d["k"], d["task_id"]))

    for alias in ("qwen2.5-7b-instruct", "phi-4-mini-instruct"):
        t_rows = {}
        with (ROOT / f"data/confirmatory/traces_{alias}.jsonl").open() as f:
            for l in f:
                r = json.loads(l)
                if r["suite"] == "bcb_code":
                    t_rows[r["task_id"]] = r
        tasks = [manifest[tid] for tid in sorted(t_rows)]
        raw_os = [t_rows[t["task_id"]]["os"].get("raw_text", "") for t in tasks]

        model, tok = mlx_lm.load(mlx_repos[alias])
        for k in (1, 3):
            todo = [(t, y0) for t, y0 in zip(tasks, raw_os) if (alias, k, t["task_id"]) not in existing]
            if not todo:
                print(f"[TierA {alias} k={k}] already complete")
                continue
            with ThreadPoolExecutor(max_workers=8) as ex:
                os_sc = list(ex.map(lambda p: score_bcb_k(p[1], p[0], k), todo))
            # REP Round 1 & 2 on v_pass=False
            r1_idx = [i for i, sc in enumerate(os_sc) if not sc["v_pass"]]
            rep1_prompts = [make_rep_prompt(build_os_prompt(todo[i][0]), todo[i][1], os_sc[i]["diag"]) for i in r1_idx]
            rep1_txt = bgen(model, tok, rep1_prompts, temp=0.6)
            with ThreadPoolExecutor(max_workers=8) as ex:
                rep1_sc = list(ex.map(lambda j_txt: score_bcb_k(j_txt[1], todo[j_txt[0]][0], k), zip(r1_idx, rep1_txt)))
            rep1_map = dict(zip(r1_idx, zip(rep1_txt, rep1_sc)))

            r2_idx = [i for i in r1_idx if not rep1_map[i][1]["v_pass"]]
            rep2_prompts = [make_rep_prompt(build_os_prompt(todo[i][0]), rep1_map[i][0], rep1_map[i][1]["diag"]) for i in r2_idx]
            rep2_txt = bgen(model, tok, rep2_prompts, temp=0.6)
            with ThreadPoolExecutor(max_workers=8) as ex:
                rep2_sc = list(ex.map(lambda j_txt: score_bcb_k(j_txt[1], todo[j_txt[0]][0], k), zip(r2_idx, rep2_txt)))
            rep2_map = dict(zip(r2_idx, zip(rep2_txt, rep2_sc)))

            # Causal independent RED Round 1 & 2 under v_k
            red1_prompts = [build_os_prompt(todo[i][0]) for i in r1_idx]
            red1_txt = bgen(model, tok, red1_prompts, temp=0.7)
            with ThreadPoolExecutor(max_workers=8) as ex:
                red1_sc = list(ex.map(lambda j_txt: score_bcb_k(j_txt[1], todo[j_txt[0]][0], k), zip(r1_idx, red1_txt)))
            red1_map = dict(zip(r1_idx, zip(red1_txt, red1_sc)))

            rd2_idx = [i for i in r1_idx if not red1_map[i][1]["v_pass"]]
            red2_prompts = [build_os_prompt(todo[i][0]) for i in rd2_idx]
            red2_txt = bgen(model, tok, red2_prompts, temp=0.7)
            with ThreadPoolExecutor(max_workers=8) as ex:
                red2_sc = list(ex.map(lambda j_txt: score_bcb_k(j_txt[1], todo[j_txt[0]][0], k), zip(rd2_idx, red2_txt)))
            red2_map = dict(zip(rd2_idx, zip(red2_txt, red2_sc)))

            with out_path.open("a") as wf:
                for i, (t, _) in enumerate(todo):
                    rep_steps = []
                    if i in rep1_map:
                        rep_steps.append(rep1_map[i][1])
                        if i in rep2_map:
                            rep_steps.append(rep2_map[i][1])
                    red_steps = []
                    if i in red1_map:
                        red_steps.append(red1_map[i][1])
                        if i in red2_map:
                            red_steps.append(red2_map[i][1])
                    rec = {
                        "tier": "A_OpenWeight", "model": alias, "k": k, "task_id": t["task_id"],
                        "os": os_sc[i], "rep": rep_steps, "red": red_steps,
                    }
                    wf.write(json.dumps(rec) + "\n")
            print(f"[TierA {alias} k={k}] wrote {len(todo)} records", flush=True)
        del model
        import mlx.core as mx
        mx.clear_cache()


def run_tier_b(args):
    env_p = Path(os.path.expanduser("~/.claude/local-secrets/omniroute.env"))
    api_key = ""
    for l in env_p.read_text().splitlines():
        if l.startswith("OMNIROUTE_API_KEY=") or l.startswith("API_KEY="):
            api_key = l.split("=", 1)[1].strip().strip('"').strip("'")
            if l.startswith("OMNIROUTE_API_KEY="):
                break

    def call_api(alias, prompt, temp, max_tok=1100):
        mname = f"gemini/{alias}"
        eff_max = max(max_tok, 2400) if alias == "gemini-2.5-flash" else max_tok
        payload = {"model": mname, "messages": [{"role": "user", "content": prompt}], "temperature": temp, "max_tokens": eff_max}
        for att in range(5):
            try:
                req = urllib.request.Request(
                    "http://127.0.0.1:20128/v1/chat/completions",
                    data=json.dumps(payload).encode(),
                    headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
                )
                with urllib.request.urlopen(req, timeout=90) as resp:
                    d = json.loads(resp.read().decode())
                    return (d["choices"][0]["message"].get("content") or "").strip()
            except Exception as e:
                time.sleep(min(2.0 * (att + 1), 10.0))
        return ""

    tasks = [json.loads(l) for l in Path(args.manifest).open() if '"bcb_code"' in l]
    tasks.sort(key=lambda t: t["task_id"])
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    existing = set()
    if out_path.exists():
        for l in out_path.open():
            d = json.loads(l)
            existing.add((d["model"], d["k"], d["task_id"]))

    for alias in ("gemini-3.1-flash-lite", "gemini-2.5-flash"):
        # Shared Round-0 OS candidate per task so k=1 and k=3 share identical initial draft y0
        def _do_task(t):
            if (alias, 1, t["task_id"]) in existing and (alias, 3, t["task_id"]) in existing:
                return
            os_p = build_os_prompt(t)
            y0 = call_api(alias, os_p, temp=0.6)
            # Independent RED-2 draws (temp=0.7) shared as control baseline
            rd1_txt = call_api(alias, os_p, temp=0.7)
            rd2_txt = call_api(alias, os_p, temp=0.7)
            recs = []
            for k in (1, 3):
                if (alias, k, t["task_id"]) in existing:
                    continue
                os_sc = score_bcb_k(y0, t, k)
                rep_steps, red_steps = [], []
                if not os_sc["v_pass"]:
                    r1_txt = call_api(alias, make_rep_prompt(os_p, y0, os_sc["diag"]), temp=0.6)
                    r1_sc = score_bcb_k(r1_txt, t, k)
                    rep_steps.append(r1_sc)
                    if not r1_sc["v_pass"]:
                        r2_txt = call_api(alias, make_rep_prompt(os_p, r1_txt, r1_sc["diag"]), temp=0.6)
                        rep_steps.append(score_bcb_k(r2_txt, t, k))
                    d1_sc = score_bcb_k(rd1_txt, t, k)
                    red_steps.append(d1_sc)
                    if not d1_sc["v_pass"]:
                        red_steps.append(score_bcb_k(rd2_txt, t, k))
                recs.append({"tier": "B_ClosedAPI", "model": alias, "k": k, "task_id": t["task_id"], "os": os_sc, "rep": rep_steps, "red": red_steps})
            with lock:
                with out_path.open("a") as wf:
                    for rc_ in recs:
                        wf.write(json.dumps(rc_) + "\n")

        with ThreadPoolExecutor(max_workers=10) as ex:
            futs = [ex.submit(_do_task, t) for t in tasks]
            done_n = 0
            for fut in as_completed(futs):
                fut.result()
                done_n += 1
                if done_n % 25 == 0 or done_n == len(tasks):
                    print(f"[TierB {alias}] {done_n}/{len(tasks)}", flush=True)


def summarize(args):
    import analyze_confirmatory as ac

    in_path = Path(args.jsonl)
    rows = [json.loads(l) for l in in_path.open()]
    out = {"n_records": len(rows), "by_k": {}, "by_tier_k": {}}

    def fin(steps):
        for st in steps:
            if st["v_pass"]:
                return st
        return steps[-1]

    for k in (1, 3):
        sub_D = [r for r in rows if r["k"] == k and (not r["os"]["v_pass"]) and (not r["os"]["y_gold"]) and r["rep"] and r["red"]]
        # Wrap suite key so cluster_paired_stats uses task_id cluster cleanly
        wrapped = [{"suite": "bcb_code", "task_id": r["task_id"]} for r in sub_D]
        l_rep = [1.0 if (fin(r["rep"])["v_pass"] and not fin(r["rep"])["y_gold"]) else 0.0 for r in sub_D]
        l_red = [1.0 if (fin(r["red"])["v_pass"] and not fin(r["red"])["y_gold"]) else 0.0 for r in sub_D]
        all_k = [r for r in rows if r["k"] == k]
        acc_list = [r for r in all_k if r["os"]["v_pass"]]
        prec = float(np.mean([1.0 if r["os"]["y_gold"] else 0.0 for r in acc_list])) if acc_list else 0.0
        st = ac.cluster_paired_stats(wrapped, l_rep, l_red)
        out["by_k"][f"k={k}"] = {
            "n_total": len(all_k), "n_D": len(sub_D), "n_clusters": len({r["task_id"] for r in sub_D}),
            "verifier_precision": round(prec, 4),
            "L_REP": round(float(np.mean(l_rep)), 4),
            "L_RED": round(float(np.mean(l_red)), 4),
            **st,
        }
        for tier in ("A_OpenWeight", "B_ClosedAPI"):
            t_D = [r for r in sub_D if r["tier"] == tier]
            if not t_D:
                continue
            w_t = [{"suite": "bcb_code", "task_id": r["task_id"]} for r in t_D]
            trp = [1.0 if (fin(r["rep"])["v_pass"] and not fin(r["rep"])["y_gold"]) else 0.0 for r in t_D]
            trd = [1.0 if (fin(r["red"])["v_pass"] and not fin(r["red"])["y_gold"]) else 0.0 for r in t_D]
            t_all = [r for r in all_k if r["tier"] == tier]
            t_acc = [r for r in t_all if r["os"]["v_pass"]]
            t_prec = float(np.mean([1.0 if r["os"]["y_gold"] else 0.0 for r in t_acc])) if t_acc else 0.0
            out["by_tier_k"][f"{tier}_k={k}"] = {
                "n_D": len(t_D), "n_clusters": len({r["task_id"] for r in t_D}),
                "verifier_precision": round(t_prec, 4),
                "L_REP": round(float(np.mean(trp)), 4),
                "L_RED": round(float(np.mean(trd)), 4),
                **ac.cluster_paired_stats(w_t, trp, trd),
            }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["tier_a", "tier_b", "summarize"])
    ap.add_argument("--manifest", default=str(ROOT / "data/confirmatory/problems_manifest_full.jsonl"))
    ap.add_argument("--jsonl", default=str(ROOT / "data/followups/causal_bcb_k_study.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "data/followups/causal_bcb_k_study.jsonl"))
    args = ap.parse_args()
    if args.mode == "tier_a":
        run_tier_a(args)
    elif args.mode == "tier_b":
        run_tier_b(args)
    else:
        summarize(args)


if __name__ == "__main__":
    main()
