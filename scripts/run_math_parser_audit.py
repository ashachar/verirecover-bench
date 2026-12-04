#!/usr/bin/env python3
"""
Hardened Fail-Closed Neural Math Verifier Audit & Thinking-Token Truncation Follow-Up (Follow-Up 2).
- Part A (Mac MLX): Re-verifies existing Tier A math_xfam Round-0 candidates with `\boxed{...}` using
  `extract_json_dict_v2` + `max_tokens=800` + STRICT FAIL-CLOSED fallback (`v_pass=False` on parse fail).
- Part B (box omniroute): Runs `gemini-2.5-flash` at `max_tokens=8192` on all 100 math_xfam problems to measure
  truncation removal (`incomplete` rate and exact integer `y_gold` vs eff_max=3200).
"""
import argparse
import json
import os
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import run_confirmatory as rc


def extract_json_dict_v2(text: str):
    if not text:
        return None
    s = re.sub(r"```(?:json)?\s*", "", text, flags=re.I).replace("```", "").strip()
    start = s.find("{")
    if start >= 0:
        depth = 0
        for idx, ch in enumerate(s[start:], start=start):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    cand = s[start : idx + 1]
                    for attempt_str in (cand, re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", cand)):
                        try:
                            d = json.loads(attempt_str)
                            if isinstance(d, dict) and str(d.get("verdict", "")).upper() in ("PASS", "FAIL"):
                                return d
                        except Exception:
                            pass
                    break
    mv = re.search(r'"?verdict"?\s*:\s*"?(PASS|FAIL)"?', s, re.I)
    if mv:
        me = re.search(r'"?error_class"?\s*:\s*"?(none|arithmetic_algebra|setup_logic|incomplete)"?', s, re.I)
        mc = re.search(r'"?confidence"?\s*:\s*([0-9]+(?:\.[0-9]+)?)', s, re.I)
        return {
            "verdict": mv.group(1).upper(),
            "error_class": (me.group(1).lower() if me else ("none" if mv.group(1).upper() == "PASS" else "setup_logic")),
            "confidence": float(mc.group(1)) if mc else 0.7,
            "diagnostic": "Regex-recovered verdict",
        }
    return None


def run_part_a(out_path: Path):
    import mlx_lm
    from mlx_lm.sample_utils import make_sampler

    manifest = {json.loads(l)["task_id"]: json.loads(l) for l in (ROOT / "data/confirmatory/problems_manifest_full.jsonl").open() if '"math_xfam"' in l}
    mlx_repos = {
        "qwen2.5-7b-instruct": "mlx-community/Qwen2.5-7B-Instruct-4bit",
        "phi-4-mini-instruct": "mlx-community/Phi-4-mini-instruct-4bit",
    }
    pairs = [
        ("qwen2.5-7b-instruct", "phi-4-mini-instruct"),
        ("phi-4-mini-instruct", "qwen2.5-7b-instruct"),
    ]
    res_a = {}
    for gen_m, ver_m in pairs:
        t_rows = [json.loads(l) for l in (ROOT / f"data/confirmatory/traces_{gen_m}.jsonl").open() if '"math_xfam"' in l]
        t_rows.sort(key=lambda r: r["task_id"])
        boxed = []
        for r in t_rows:
            txt = r["os"].get("raw_text", "")
            pred = rc.extract_boxed(txt)
            if pred:
                boxed.append((r, manifest[r["task_id"]], txt, pred))

        v_model, v_tok = mlx_lm.load(mlx_repos[ver_m])
        prompts = []
        for _, task, txt, _ in boxed:
            prompts.append(
                "You are an independent Olympiad mathematics verifier. Audit the candidate solution step-by-step for arithmetic, "
                "algebraic, case-counting, or setup errors. Do not assume it is correct; explicitly verify key equations.\n"
                "Respond ONLY with a valid single-line JSON object (do NOT put unescaped backslashes inside JSON strings):\n"
                '{"verdict": "PASS" or "FAIL", "error_class": "none" or "arithmetic_algebra" or "setup_logic" or "incomplete", "confidence": 0.0 to 1.0, "diagnostic": "one crisp sentence"}\n\n'
                f"PROBLEM:\n{task['prompt_text']}\n\nCANDIDATE SOLUTION:\n{txt[:3000]}"
            )
        enc = [v_tok.encode(v_tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True), add_special_tokens=False) for p in prompts]
        sampler = make_sampler(temp=0.0, top_p=0.0)
        resp = mlx_lm.batch_generate(v_model, v_tok, enc, max_tokens=[800] * len(enc), sampler=sampler, completion_batch_size=24, prefill_batch_size=2, verbose=False)

        parse_ok, parse_fail, v_pass_n, y_c0, u0_n = 0, 0, 0, 0, 0
        for (orig_r, _, _, _), out_txt in zip(boxed, resp.texts):
            yg = bool(orig_r["os"]["y_gold"])
            vd = extract_json_dict_v2(out_txt)
            if not vd:
                parse_fail += 1
                vp = False  # STRICT FAIL-CLOSED
            else:
                parse_ok += 1
                vp = str(vd["verdict"]).upper() == "PASS"
            if vp:
                v_pass_n += 1
                if yg:
                    y_c0 += 1
                else:
                    u0_n += 1
        prec = (y_c0 / v_pass_n) if v_pass_n else 0.0
        # OS-Gate utilities over all 100 math_xfam instances
        os_u1 = (y_c0 - 1.0 * u0_n) / len(t_rows)
        os_u2 = (y_c0 - 2.0 * u0_n) / len(t_rows)
        res_a[gen_m] = {
            "verifier": ver_m,
            "n_total": len(t_rows),
            "n_boxed": len(boxed),
            "parse_ok": parse_ok,
            "parse_fail": parse_fail,
            "parse_fail_rate": round(parse_fail / max(len(boxed), 1), 4),
            "v_pass_count": v_pass_n,
            "c0": round(y_c0 / len(t_rows), 4),
            "u0": round(u0_n / len(t_rows), 4),
            "verifier_precision": round(prec, 4),
            "os_gate_u_lam1": round(os_u1, 4),
            "os_gate_u_lam2": round(os_u2, 4),
        }
        print(f"[MathAudit TierA {gen_m} <- {ver_m}] boxed={len(boxed)} parse_fail={parse_fail} v_pass={v_pass_n} prec={prec:.3f} os_gate(lam=1,2)=({os_u1:+.3f}, {os_u2:+.3f})")
        del v_model
        import mlx.core as mx
        mx.clear_cache()

    existing = json.loads(out_path.read_text()) if out_path.exists() else {}
    existing["tier_a_clean_parser_fail_closed"] = res_a
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(existing, indent=2))


def run_part_b(manifest_path: Path, out_path: Path):
    env_p = Path(os.path.expanduser("~/.claude/local-secrets/omniroute.env"))
    api_key = ""
    for l in env_p.read_text().splitlines():
        if l.startswith("OMNIROUTE_API_KEY=") or l.startswith("API_KEY="):
            api_key = l.split("=", 1)[1].strip().strip('"').strip("'")
            if l.startswith("OMNIROUTE_API_KEY="):
                break

    tasks = [json.loads(l) for l in manifest_path.open() if '"math_xfam"' in l]
    tasks.sort(key=lambda t: t["task_id"])

    def _one(t):
        prompt = (
            "Solve the following Olympiad mathematics problem carefully step by step. "
            "Express your final integer answer inside \\boxed{...}.\n\n"
            f"PROBLEM:\n{t['prompt_text']}"
        )
        payload = {"model": "gemini/gemini-2.5-flash", "messages": [{"role": "user", "content": prompt}], "temperature": 0.6, "max_tokens": 8192}
        for att in range(5):
            try:
                req = urllib.request.Request(
                    "http://127.0.0.1:20128/v1/chat/completions",
                    data=json.dumps(payload).encode(),
                    headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
                )
                with urllib.request.urlopen(req, timeout=120) as resp:
                    d = json.loads(resp.read().decode())
                    txt = (d["choices"][0]["message"].get("content") or "").strip()
                    ctok = d.get("usage", {}).get("completion_tokens", 0)
                    pred = rc.extract_boxed(txt)
                    yg = bool(pred) and (rc.norm_int_ans(pred) == rc.norm_int_ans(t["gold_answer"]))
                    return {"task_id": t["task_id"], "boxed": bool(pred), "y_gold": yg, "completion_tokens": ctok}
            except Exception:
                import time
                time.sleep(min(2.0 * (att + 1), 10.0))
        return {"task_id": t["task_id"], "boxed": False, "y_gold": False, "completion_tokens": 0}

    with ThreadPoolExecutor(max_workers=10) as ex:
        recs = list(ex.map(_one, tasks))
    n_boxed = sum(1 for r in recs if r["boxed"])
    n_gold = sum(1 for r in recs if r["y_gold"])
    summary = {
        "model": "gemini-2.5-flash",
        "eff_max": 8192,
        "n_total": len(recs),
        "n_boxed": n_boxed,
        "incomplete_rate": round(1.0 - n_boxed / len(recs), 4),
        "y_gold_rate": round(n_gold / len(recs), 4),
        "mean_completion_tokens": round(sum(r["completion_tokens"] for r in recs) / len(recs), 1),
    }
    print("[MathAudit Gem25 eff_max=8192]", summary)
    existing = json.loads(out_path.read_text()) if out_path.exists() else {}
    existing["gem25_math_effmax_8192"] = summary
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(existing, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["a", "b"])
    ap.add_argument("--manifest", default=str(ROOT / "data/confirmatory/problems_manifest_full.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "data/followups/math_parser_audit.json"))
    args = ap.parse_args()
    if args.part == "a":
        run_part_a(Path(args.out))
    else:
        run_part_b(Path(args.manifest), Path(args.out))


if __name__ == "__main__":
    main()
