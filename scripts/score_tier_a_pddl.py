#!/usr/bin/env python3
"""
Deterministic Official Planetarium Post-Scorer for Tier A Open-Weight PDDL Traces.
Runs on box inside .venv/bin/python (where official `planetarium.evaluate` is installed).
Fills exact boolean `y_gold` on every PDDL step of Tier A JSONL traces using ProcessPoolExecutor,
deduplicating repeated PDDL outputs per problem and verifying 0 missing y_gold and 0 API errors.
"""
import argparse
import hashlib
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import planetarium


def extract_pddl(text: str) -> str:
    if not text:
        return ""
    m = re.search(r"```(?:pddl|lisp)?\s*\n([\s\S]*?)```", text, re.IGNORECASE)
    if m:
        cand = m.group(1).strip()
        if "(define" in cand:
            return cand
    idx = text.find("(define")
    if idx != -1:
        sub = text[idx:]
        depth = 0
        for i, ch in enumerate(sub):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    return sub[: i + 1].strip()
        return sub.strip()
    return text.strip()


def _eval_one(item):
    key, gold_pddl, pred_pddl, _dom = item
    if not pred_pddl or "(define" not in pred_pddl:
        return key, False
    try:
        parsed, _, eq = planetarium.evaluate(gold_pddl, pred_pddl, check_solveable=False)
        return key, bool(parsed and eq)
    except Exception:
        return key, False


def iter_steps(rec):
    for field in ("os", "sr1", "rep_then_red", "arr_fixed_point"):
        if isinstance(rec.get(field), dict):
            yield rec[field]
    for field in ("rep", "rv", "red"):
        if isinstance(rec.get(field), list):
            for st in rec[field]:
                if isinstance(st, dict):
                    yield st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--traces", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    manifest = {}
    for line in open(args.manifest):
        if line.strip():
            t = json.loads(line)
            manifest[(t["suite"], t["task_id"])] = t

    for tp in args.traces:
        path = Path(tp)
        if not path.exists():
            print(f"[SKIP] Missing {path}")
            continue
        # Deduplicate keeping latest valid record per (suite, task_id)
        by_key = {}
        order = []
        for line in path.open():
            if not line.strip():
                continue
            r = json.loads(line)
            k = (r["suite"], r["task_id"])
            if k not in by_key:
                order.append(k)
            if k not in by_key or r.get("os", {}).get("ok"):
                by_key[k] = r
        records = [by_key[k] for k in order]

        # Collect unique PDDL scoring jobs
        jobs = {}
        for r in records:
            if r["suite"] not in ("pddl_explicit", "pddl_abstract"):
                continue
            t = manifest[(r["suite"], r["task_id"])]
            gold = t["gold_pddl"]
            dom = t["pddl_domain"]
            for st in iter_steps(r):
                if st.get("y_gold") is not None:
                    continue
                pred = st.get("extracted_pddl") or extract_pddl(st.get("raw_text", ""))
                h = hashlib.sha256(pred.encode("utf-8")).hexdigest()
                jkey = (r["suite"], r["task_id"], h)
                if jkey not in jobs:
                    jobs[jkey] = (jkey, gold, pred, dom)

        print(f"[{path.name}] {len(records)} unique records | scoring {len(jobs)} unique PDDL outputs with {args.workers} workers...", flush=True)
        scores = {}
        if jobs:
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                for jkey, val in ex.map(_eval_one, jobs.values(), chunksize=4):
                    scores[jkey] = val

        # Populate y_gold and remove temporary extracted_pddl scratch key cleanly
        scored_steps = 0
        missing = 0
        api_errs = 0
        for r in records:
            if not r.get("os", {}).get("ok"):
                api_errs += 1
            if r["suite"] in ("pddl_explicit", "pddl_abstract"):
                for st in iter_steps(r):
                    if st.get("y_gold") is None:
                        pred = st.get("extracted_pddl") or extract_pddl(st.get("raw_text", ""))
                        h = hashlib.sha256(pred.encode("utf-8")).hexdigest()
                        st["y_gold"] = bool(scores[(r["suite"], r["task_id"], h)])
                        scored_steps += 1
                    st.pop("extracted_pddl", None)
            for st in iter_steps(r):
                if st.get("y_gold") is None:
                    missing += 1

        tmp_path = path.with_suffix(".jsonl.tmp")
        with tmp_path.open("w") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
        os.replace(tmp_path, path)
        print(f"[{path.name}] DONE | unique_records={len(records)} | scored_steps={scored_steps} | missing_y_gold={missing} | os_api_err={api_errs}", flush=True)


if __name__ == "__main__":
    main()
