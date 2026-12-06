# verirecover-eval (v1.1.0, Apache-2.0)

Official reproducible evaluation harness for **VeriRecover-Bench** (*When to Repair, When to Redraw, and When to Abstain*).

## Quickstart (100% Offline Reproducibility)
All Tier A (`CC-BY-4.0`) and Tier B (`Evaluation-Only`) telemetry files contain complete verifier verdicts, categorical diagnostic strata, exact ground-truth labels, and compute/token/latency metadata, so every table, statistical test, and figure in the manuscript reproduces completely offline without refetching third-party problem texts:

```bash
pip install -e .
verirecover-eval --tier-a ../verirecover_tier_a_cc_by_4.jsonl.gz \
                 --tier-b ../verirecover_tier_b_eval_only.jsonl.gz \
                 --verify-manifest ../verirecover_ids_manifest.json
```

## Optional Upstream Problem Text Fetcher (Pinned Revisions + SHA-256 Verified)
To re-run live LLM inference on fresh models, install optional fetch dependencies (`pip install -e '.[fetch]'`) and run `scripts/fetch_upstream.py` (v1.1.0), which downloads upstream tasks directly from immutable pinned Hugging Face commit SHAs (`--fetch --out problems.jsonl`) or verifies an offline mirror (`--local-mirror`), checking every task against `problem_sha256` and `answer_sha256`.
