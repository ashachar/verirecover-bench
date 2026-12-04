#!/usr/bin/env python3
"""CLI verification and summary utility for VeriRecover-Bench Tier A & Tier B archives."""
import argparse, gzip, json
from collections import Counter

def load_gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def main():
    ap = argparse.ArgumentParser(prog="verirecover-eval")
    ap.add_argument("--tier-a", required=True)
    ap.add_argument("--tier-b", required=True)
    ap.add_argument("--verify-manifest", required=True)
    args = ap.parse_args()
    manifest = json.load(open(args.verify_manifest))
    expected_hashes = {(x["suite"], x["task_id"]): x["problem_sha256"] for x in manifest["records"]}
    ra = load_gz(args.tier_a)
    rb = load_gz(args.tier_b)
    all_r = ra + rb
    bad_hash = sum(1 for r in all_r if expected_hashes.get((r["suite"], r["task_id"])) != r["problem_sha256"])
    tier_b_raw = sum(1 for r in rb if "raw_text" in r["os"])
    print(f"VeriRecover-Bench Integrity Audit: TierA={len(ra)} | TierB={len(rb)} | Total={len(all_r)}")
    print(f"Models: {dict(Counter(r['model'] for r in all_r))}")
    print(f"Suites: {dict(Counter(r['suite'] for r in all_r))}")
    print(f"Hash mismatches: {bad_hash} | Tier-B raw_text leaks: {tier_b_raw}")
    assert len(ra) == 1000 and len(rb) == 2000 and bad_hash == 0 and tier_b_raw == 0
    print("PASS: VeriRecover-Bench verified 100% intact.")

if __name__ == "__main__":
    main()
