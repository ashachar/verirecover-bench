#!/usr/bin/env python3
"""
VeriRecover-Bench Upstream Task Fetcher (v1.0.0, Apache-2.0).

Resolves copyrighted third-party problem statements (LiveCodeBench v6, AIME 2024/2025, Omni-MATH)
plus permissive suites (BigCodeBench v0.1.4, Planetarium) directly from pinned immutable Hugging Face
git commit revisions (--fetch --out <file.jsonl>) or an offline JSONL mirror (--local-mirror),
validating every task against immutable SHA-256 hashes in verirecover_ids_manifest.json.
"""
import argparse
import hashlib
import json
from pathlib import Path

VERSION = "1.0.0"

# All upstream Hugging Face dataset revisions pinned to immutable 40-char git commit SHAs
# (live-verified via https://huggingface.co/api/datasets/<repo>).
PINNED_SOURCES = {
    "bcb_code": {
        "repo": "bigcode/bigcodebench",
        "revision": "b74c0d0bf70d2c0bc459be537895cca163007f1a",
        "file": "data/v0.1.4-00000-of-00001.parquet",
        "license": "Apache-2.0",
    },
    "lcb_code": {
        "repo": "livecodebench/code_generation_lite",
        "revision": "0fe84c3912ea0c4d4a78037083943e8f0c4dd505",
        "file": "test6.jsonl",
        "license": "MIT harness / third-party problem text",
    },
    "pddl_explicit": {
        "repo": "BatsResearch/planetarium",
        "revision": "d9058834f9fa770ca75e76e87c7e18edca1cc905",
        "file": "data/test-00000-of-00001.parquet",
        "license": "CC-BY-4.0 / BSD-3-Clause",
    },
    "pddl_abstract": {
        "repo": "BatsResearch/planetarium",
        "revision": "d9058834f9fa770ca75e76e87c7e18edca1cc905",
        "file": "data/test-00000-of-00001.parquet",
        "license": "CC-BY-4.0 / BSD-3-Clause",
    },
    "math_xfam": {
        "aime_2024": {
            "repo": "Maxwell-Jia/AIME_2024",
            "revision": "8d88b2876a82a080e2f172cc9b25d0d9d2cb4792",
            "file": "aime_2024_problems.parquet",
            "license": "Copyright MAA (IDs+hashes+fetch only)",
        },
        "aime2025": {
            "repo": "opencompass/AIME2025",
            "revision": "a6ad95f611d72cf628a80b58bd0432ef6638f958",
            "files": ["aime2025-I.jsonl", "aime2025-II.jsonl"],
            "license": "Copyright MAA (IDs+hashes+fetch only)",
        },
        "omnimath_int_d4_65": {
            "repo": "KbsdJames/Omni-MATH",
            "revision": "40ba231d8f16e29ecd40e6407e2c8640145a8f62",
            "file": "test.jsonl",
            "license": "Third-party Olympiad copyrights (IDs+hashes+fetch only)",
        },
    },
}


def sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _download_pinned(repo: str, revision: str, filename: str, cache_dir: Path) -> Path:
    """Fetch a single file from an immutable HF commit SHA via huggingface_hub or direct HTTPS."""
    try:
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset", revision=revision))
    except ImportError:
        import urllib.request
        dest = cache_dir / repo.replace("/", "__") / revision / filename
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{filename}"
            req = urllib.request.Request(url, headers={"User-Agent": f"verirecover-fetch/{VERSION}"})
            with urllib.request.urlopen(req, timeout=60) as resp, dest.open("wb") as out:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
        return dest


def _read_parquet_rows(path: Path) -> list:
    import pyarrow.parquet as pq
    return pq.read_table(path).to_pylist()


def fetch_suite_from_hf(suite: str, wanted_records: list, cache_dir: Path) -> dict:
    """Download pinned revision for a suite and return {(suite, task_id): record_dict}."""
    wanted_by_tid = {r["task_id"]: r for r in wanted_records}
    found = {}

    if suite == "bcb_code":
        cfg = PINNED_SOURCES["bcb_code"]
        pfile = _download_pinned(cfg["repo"], cfg["revision"], cfg["file"], cache_dir)
        for row in _read_parquet_rows(pfile):
            tid = str(row["task_id"])
            if tid in wanted_by_tid:
                prompt = str(row["instruct_prompt"]).strip()
                found[(suite, tid)] = {
                    "suite": suite,
                    "task_id": tid,
                    "prompt_text": prompt,
                    "code_prompt": str(row["code_prompt"]),
                    "test_code": str(row["test"]),
                    "entry_point": str(row["entry_point"]),
                    "problem_sha256": sha256_str(prompt),
                }

    elif suite == "lcb_code":
        cfg = PINNED_SOURCES["lcb_code"]
        fpath = _download_pinned(cfg["repo"], cfg["revision"], cfg["file"], cache_dir)
        for line in fpath.open(encoding="utf-8"):
            if not line.strip():
                continue
            row = json.loads(line)
            tid = f"lcb_{row['question_id']}"
            if tid in wanted_by_tid:
                prompt = str(row["question_content"]).strip()
                found[(suite, tid)] = {
                    "suite": suite,
                    "task_id": tid,
                    "prompt_text": prompt,
                    "problem_sha256": sha256_str(prompt),
                }

    elif suite in ("pddl_explicit", "pddl_abstract"):
        cfg = PINNED_SOURCES[suite]
        pfile = _download_pinned(cfg["repo"], cfg["revision"], cfg["file"], cache_dir)
        for row in _read_parquet_rows(pfile):
            tid = f"{suite}_{row['domain']}_{int(row['id'])}"
            if tid in wanted_by_tid:
                prompt = str(row["natural_language"]).strip()
                found[(suite, tid)] = {
                    "suite": suite,
                    "task_id": tid,
                    "pddl_domain": str(row["domain"]),
                    "prompt_text": prompt,
                    "gold_pddl": str(row["problem_pddl"]),
                    "problem_sha256": sha256_str(prompt),
                }

    elif suite == "math_xfam":
        mcfg = PINNED_SOURCES["math_xfam"]

        # 1. AIME 2024
        p24 = _download_pinned(mcfg["aime_2024"]["repo"], mcfg["aime_2024"]["revision"], mcfg["aime_2024"]["file"], cache_dir)
        for idx, row in enumerate(_read_parquet_rows(p24)):
            rid = str(row.get("ID", ""))
            tid = f"aime2024_{int(rid) if rid.isdigit() else idx + 1}"
            if tid in wanted_by_tid:
                q = str(row["Problem"]).strip()
                ans = str(row["Answer"]).strip()
                found[(suite, tid)] = {
                    "suite": suite,
                    "subset": "aime_2024",
                    "task_id": tid,
                    "prompt_text": q,
                    "gold_answer": ans,
                    "problem_sha256": sha256_str(q),
                    "answer_sha256": sha256_str(ans),
                }

        # 2. AIME 2025-I and AIME 2025-II
        for tag, fname in [("aime2025_I", "aime2025-I.jsonl"), ("aime2025_II", "aime2025-II.jsonl")]:
            fpath = _download_pinned(mcfg["aime2025"]["repo"], mcfg["aime2025"]["revision"], fname, cache_dir)
            for idx, line in enumerate(fpath.open(encoding="utf-8")):
                if not line.strip():
                    continue
                row = json.loads(line)
                tid = f"{tag}_{idx + 1}"
                if tid in wanted_by_tid:
                    q = str(row.get("question", row.get("problem", ""))).strip()
                    ans = str(row.get("answer", "")).strip()
                    found[(suite, tid)] = {
                        "suite": suite,
                        "subset": tag,
                        "task_id": tid,
                        "prompt_text": q,
                        "gold_answer": ans,
                        "problem_sha256": sha256_str(q),
                        "answer_sha256": sha256_str(ans),
                    }

        # 3. Omni-MATH clean-integer subset (indexed by original row offset in test.jsonl)
        fpath_om = _download_pinned(mcfg["omnimath_int_d4_65"]["repo"], mcfg["omnimath_int_d4_65"]["revision"], mcfg["omnimath_int_d4_65"]["file"], cache_dir)
        for idx, line in enumerate(fpath_om.open(encoding="utf-8")):
            if not line.strip():
                continue
            tid = f"omnimath_{idx}"
            if tid in wanted_by_tid:
                row = json.loads(line)
                q = str(row.get("problem", "")).strip()
                ans = str(row.get("answer", "")).strip()
                found[(suite, tid)] = {
                    "suite": suite,
                    "subset": "omnimath_int_d4_65",
                    "task_id": tid,
                    "prompt_text": q,
                    "gold_answer": ans,
                    "problem_sha256": sha256_str(q),
                    "answer_sha256": sha256_str(ans),
                }

    return found


def main():
    ap = argparse.ArgumentParser(
        description="Fetch and SHA-256 verify VeriRecover-Bench upstream problem statements from pinned revisions."
    )
    ap.add_argument("--manifest", required=True, help="Path to verirecover_ids_manifest.json")
    ap.add_argument("--fetch", action="store_true", help="Download tasks live from pinned immutable Hugging Face revisions")
    ap.add_argument("--suites", nargs="*", default=None, help="Optional subset of suites to fetch (default: all 5)")
    ap.add_argument("--out", default="", help="Optional output JSONL path to write verified fetched tasks")
    ap.add_argument("--local-mirror", default="", help="Optional offline JSONL mirror to verify against manifest SHA-256")
    ap.add_argument("--cache-dir", default=str(Path.home() / ".cache" / "verirecover_upstream"), help="Cache directory for pinned upstream downloads")
    ap.add_argument("--check-only", action="store_true", help="Print pinned upstream commit SHAs and manifest summary")
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    records = manifest["records"]
    print(f"fetch_upstream.py v{VERSION} | manifest tasks={len(records)} | seed={manifest.get('seed')}")
    for suite, src in PINNED_SOURCES.items():
        cnt = sum(1 for t in records if t["suite"] == suite)
        if "revision" in src:
            print(f"  - {suite:<15} ({cnt:3d} tasks): {src['repo']} @ {src['revision']} ({src['license']})")
        else:
            subs = ", ".join(f"{v['repo']}@{v['revision'][:10]}" for v in src.values())
            print(f"  - {suite:<15} ({cnt:3d} tasks): {subs}")

    if args.local_mirror:
        exp = {(t["suite"], t["task_id"]): t["problem_sha256"] for t in records}
        ok = 0
        for line in Path(args.local_mirror).open(encoding="utf-8"):
            if not line.strip():
                continue
            row = json.loads(line)
            h = row.get("problem_sha256") or sha256_str(row["prompt_text"])
            assert exp[(row["suite"], row["task_id"])] == h, f"SHA mismatch on {row['task_id']}"
            ok += 1
        print(f"OFFLINE MIRROR VERIFIED: {ok}/{len(exp)} tasks match immutable problem_sha256.")

    if args.fetch:
        target_suites = args.suites or list(PINNED_SOURCES.keys())
        verified_rows = []
        total_expected = 0
        cache_dir = Path(args.cache_dir)
        for suite in target_suites:
            suite_recs = [r for r in records if r["suite"] == suite]
            total_expected += len(suite_recs)
            fetched = fetch_suite_from_hf(suite, suite_recs, cache_dir)
            for rec in suite_recs:
                key = (suite, rec["task_id"])
                assert key in fetched, f"Missing upstream task {key} from pinned revision!"
                item = fetched[key]
                assert item["problem_sha256"] == rec["problem_sha256"], (
                    f"problem_sha256 mismatch on {key}: got {item['problem_sha256']} != {rec['problem_sha256']}"
                )
                if "answer_sha256" in rec and "answer_sha256" in item:
                    assert item["answer_sha256"] == rec["answer_sha256"], f"answer_sha256 mismatch on {key}"
                merged = {**rec, **item}
                verified_rows.append(merged)
            print(f"  [VERIFIED LIVE] {suite:<15}: {len(suite_recs)}/{len(suite_recs)} SHA-256 matches from pinned HF revision.")
        print(f"LIVE UPSTREAM FETCH VERIFIED: {len(verified_rows)}/{total_expected} tasks match immutable problem_sha256.")
        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            with out_p.open("w", encoding="utf-8") as f:
                for row in verified_rows:
                    f.write(json.dumps(row) + "\n")
            print(f"Wrote {len(verified_rows)} verified upstream tasks to {out_p}")


if __name__ == "__main__":
    main()
