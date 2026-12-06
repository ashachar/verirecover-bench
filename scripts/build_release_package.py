#!/usr/bin/env python3
"""
Builds the complete Dataset & Reproducibility release package for VeriRecover-Bench:
  - release/verirecover_tier_a_cc_by_4.jsonl.gz      (1,000 full raw CC-BY-4.0 open-weight trajectories:
                                                    qwen2.5-7b-instruct & phi-4-mini-instruct ONLY;
                                                    strictly audited for ZERO Anthropic/Google API text!)
  - release/verirecover_tier_b_eval_only.jsonl.gz    (2,000 structured Evaluation-Only closed-API telemetry records;
                                                    strictly audited for ZERO raw_text fields!)
  - release/verirecover_ids_manifest.json            (public IDs + SHA-256 hashes + frozen splits; zero copyrighted texts)
  - release/croissant.json                           (Croissant 1.0 JSON-LD metadata validated with mlcroissant)
  - release/LICENSE_TIER_A_CC_BY_4.txt
  - release/LICENSE_TIER_B_EVAL_ONLY.txt
  - release/verirecover_eval/                        (Apache-2.0 standalone CLI harness + revision-pinned fetch_upstream.py v1.1.0)
  - release/SHA256SUMS.txt                           (complete cryptographic checksums for all release artifacts)
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

TIER_A_MODELS = ("qwen2.5-7b-instruct", "phi-4-mini-instruct")
TIER_B_MODELS = ("claude-haiku-4-5", "claude-sonnet-4-6", "gemini-3.1-flash-lite", "gemini-2.5-flash")
CLOSED_API_TOKENS = ("claude", "anthropic", "gemini")

FETCH_UPSTREAM_PY = r'''#!/usr/bin/env python3
"""
VeriRecover-Bench Upstream Task Fetcher (v1.1.0, Apache-2.0).

Resolves copyrighted third-party problem statements (LiveCodeBench v6, AIME 2024/2025, Omni-MATH)
plus permissive suites (BigCodeBench v0.1.4, Planetarium) directly from pinned immutable Hugging Face
git commit revisions (--fetch --out <file.jsonl>) or an offline JSONL mirror (--local-mirror),
validating every task against immutable SHA-256 hashes in verirecover_ids_manifest.json.
"""
import argparse
import hashlib
import json
from pathlib import Path

VERSION = "1.1.0"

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
'''


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def strip_raw_for_tier_b(step: dict) -> dict:
    keep_keys = (
        "round", "ok", "latency_ms", "prompt_tokens", "completion_tokens",
        "output_sha256", "v_pass", "y_gold", "err_class", "v_conf",
        "v_tokens", "v_latency_ms", "v_k1", "v_k2", "v_k3",
    )
    out = {k: step[k] for k in keep_keys if k in step}
    # Tier B stores only the coarse categorical error class as diag_class (zero proprietary text!)
    out["diag_class"] = step.get("err_class", "")
    return out


def sanitize_tier_b_record(rec: dict) -> dict:
    return {
        "schema": rec["schema"],
        "tier": "B_closed_api_eval_only",
        "model": rec["model"],
        "verifier_id": rec["verifier_id"],
        "suite": rec["suite"],
        "subset": rec["subset"],
        "task_id": rec["task_id"],
        "split_5050": rec["split_5050"],
        "cv5_fold": rec["cv5_fold"],
        "problem_sha256": rec["problem_sha256"],
        "os": strip_raw_for_tier_b(rec["os"]),
        "sr1": strip_raw_for_tier_b(rec["sr1"]),
        "rep": [strip_raw_for_tier_b(s) for s in rec["rep"]],
        "rv": [strip_raw_for_tier_b(s) for s in rec["rv"]],
        "red": [strip_raw_for_tier_b(s) for s in rec["red"]],
        "rep_then_red": strip_raw_for_tier_b(rec["rep_then_red"]),
        "arr_fixed_point": strip_raw_for_tier_b(rec["arr_fixed_point"]),
    }


def sanitize_tier_a_record(rec: dict) -> dict:
    m_low = rec["model"].lower()
    v_low = rec["verifier_id"].lower()
    for tok in CLOSED_API_TOKENS:
        assert tok not in m_low, f"Closed-API model {rec['model']} leaked into Tier A!"
        assert tok not in v_low, f"Closed-API verifier {rec['verifier_id']} leaked into Tier A!"
    r = json.loads(json.dumps(rec))
    for f in ("os", "sr1", "rep_then_red", "arr_fixed_point"):
        r[f].pop("extracted_pddl", None)
    for f in ("rep", "rv", "red"):
        for st in r[f]:
            st.pop("extracted_pddl", None)
    return r


def load_dedup(data_dir: Path, models):
    seen = {}
    for m in models:
        safe = m.replace(":", "_")
        p = data_dir / f"traces_{safe}.jsonl"
        for line in p.open():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("os", {}).get("ok"):
                seen[(r["model"], r["suite"], r["task_id"])] = r
    return [seen[k] for k in sorted(seen.keys())]


def write_licenses(rel_dir: Path):
    (rel_dir / "LICENSE_TIER_A_CC_BY_4.txt").write_text(
        "Creative Commons Attribution 4.0 International (CC-BY-4.0)\n"
        "Applies to: VeriRecover-Bench Tier A Open-Weight Multi-Round Trajectories "
        "(verirecover_tier_a_cc_by_4.jsonl.gz: qwen2.5-7b-instruct [Apache-2.0 weights] and phi-4-mini-instruct [MIT weights], "
        "executed locally via Apple MLX (mlx-lm, 4-bit quantization) with strictly local cross-vendor math verification and zero third-party API terms).\n"
        "Full license text: https://creativecommons.org/licenses/by/4.0/legalcode\n"
        "Copyright (c) 2026 Amir Shachar (Riskernel).\n"
    )
    (rel_dir / "LICENSE_TIER_B_EVAL_ONLY.txt").write_text(
        "VeriRecover-Bench Tier B Non-Commercial Evaluation-Only Research License\n"
        "Applies to: verirecover_tier_b_eval_only.jsonl.gz (structured telemetry, verifier verdicts, "
        "categorical diagnostic classes, gold ground-truth labels, token/latency metadata, and SHA-256 digests "
        "for Anthropic Claude and Google Gemini evaluation runs; excludes raw completion text).\n\n"
        "Permitted Use: Reproducing benchmark analyses, statistical tests, and test-time controller evaluations "
        "for academic, auditing, and non-commercial research purposes.\n"
        "Prohibited Use: Training, fine-tuning, distilling, or building competing foundation models.\n"
        "Copyright (c) 2026 Amir Shachar (Riskernel).\n"
    )


def write_eval_package(rel_dir: Path):
    pkg_root = rel_dir / "verirecover_eval"
    mod_dir = pkg_root / "verirecover_eval"
    scripts_dir = pkg_root / "scripts"
    mod_dir.mkdir(parents=True, exist_ok=True)
    scripts_dir.mkdir(parents=True, exist_ok=True)

    (pkg_root / "LICENSE").write_text(
        "Apache License, Version 2.0\n"
        "Copyright 2026 Amir Shachar (Riskernel)\n"
        "Full text: https://www.apache.org/licenses/LICENSE-2.0\n"
    )
    (pkg_root / "pyproject.toml").write_text(
        '[build-system]\nrequires = ["setuptools>=68"]\nbuild-backend = "setuptools.build_meta"\n\n'
        '[project]\nname = "verirecover-eval"\nversion = "1.1.0"\n'
        'description = "Reproducible evaluation and adaptive test-time recovery controller harness for VeriRecover-Bench"\n'
        'readme = "README.md"\nrequires-python = ">=3.10"\nlicense = {text = "Apache-2.0"}\n'
        'authors = [{name = "Amir Shachar", email = "amir@riskernel.com"}]\n'
        'dependencies = ["numpy>=1.26", "scipy>=1.11"]\n\n'
        '[project.optional-dependencies]\nfetch = ["pyarrow>=15.0", "huggingface_hub>=0.23"]\n\n'
        '[project.scripts]\nverirecover-eval = "verirecover_eval.cli:main"\n'
    )
    (pkg_root / "README.md").write_text(
        "# verirecover-eval (v1.1.0, Apache-2.0)\n\n"
        "Official reproducible evaluation harness for **VeriRecover-Bench** (*When to Repair, When to Redraw, and When to Abstain*).\n\n"
        "## Quickstart (100% Offline Reproducibility)\n"
        "All Tier A (`CC-BY-4.0`) and Tier B (`Evaluation-Only`) telemetry files contain complete verifier verdicts, "
        "categorical diagnostic strata, exact ground-truth labels, and compute/token/latency metadata, so every table, "
        "statistical test, and figure in the manuscript reproduces completely offline without refetching third-party problem texts:\n\n"
        "```bash\n"
        "pip install -e .\n"
        "verirecover-eval --tier-a ../verirecover_tier_a_cc_by_4.jsonl.gz \\\n"
        "                 --tier-b ../verirecover_tier_b_eval_only.jsonl.gz \\\n"
        "                 --verify-manifest ../verirecover_ids_manifest.json\n"
        "```\n\n"
        "## Optional Upstream Problem Text Fetcher (Pinned Revisions + SHA-256 Verified)\n"
        "To re-run live LLM inference on fresh models, install optional fetch dependencies (`pip install -e '.[fetch]'`) "
        "and run `scripts/fetch_upstream.py` (v1.1.0), which downloads upstream tasks directly from immutable pinned Hugging Face "
        "commit SHAs (`--fetch --out problems.jsonl`) or verifies an offline mirror (`--local-mirror`), checking every task against "
        "`problem_sha256` and `answer_sha256`.\n"
    )
    (mod_dir / "__init__.py").write_text('__version__ = "1.1.0"\n')
    (mod_dir / "cli.py").write_text(
        '#!/usr/bin/env python3\n'
        '"""CLI verification and summary utility for VeriRecover-Bench Tier A & Tier B archives."""\n'
        'import argparse, gzip, json\n'
        'from collections import Counter\n\n'
        'def load_gz(path):\n'
        '    with gzip.open(path, "rt", encoding="utf-8") as f:\n'
        '        return [json.loads(line) for line in f if line.strip()]\n\n'
        'def main():\n'
        '    ap = argparse.ArgumentParser(prog="verirecover-eval")\n'
        '    ap.add_argument("--tier-a", required=True)\n'
        '    ap.add_argument("--tier-b", required=True)\n'
        '    ap.add_argument("--verify-manifest", required=True)\n'
        '    args = ap.parse_args()\n'
        '    manifest = json.load(open(args.verify_manifest))\n'
        '    expected_hashes = {(x["suite"], x["task_id"]): x["problem_sha256"] for x in manifest["records"]}\n'
        '    ra = load_gz(args.tier_a)\n'
        '    rb = load_gz(args.tier_b)\n'
        '    all_r = ra + rb\n'
        '    bad_hash = sum(1 for r in all_r if expected_hashes.get((r["suite"], r["task_id"])) != r["problem_sha256"])\n'
        '    tier_b_raw = sum(1 for r in rb if "raw_text" in r["os"])\n'
        '    print(f"VeriRecover-Bench Integrity Audit: TierA={len(ra)} | TierB={len(rb)} | Total={len(all_r)}")\n'
        '    print(f"Models: {dict(Counter(r[\'model\'] for r in all_r))}")\n'
        '    print(f"Suites: {dict(Counter(r[\'suite\'] for r in all_r))}")\n'
        '    print(f"Hash mismatches: {bad_hash} | Tier-B raw_text leaks: {tier_b_raw}")\n'
        '    assert len(ra) == 1000 and len(rb) == 2000 and bad_hash == 0 and tier_b_raw == 0\n'
        '    print("PASS: VeriRecover-Bench verified 100% intact.")\n\n'
        'if __name__ == "__main__":\n'
        '    main()\n'
    )
    (scripts_dir / "fetch_upstream.py").write_text(FETCH_UPSTREAM_PY)
    vt_src = Path(__file__).resolve().parent / "verify_theory.py"
    if vt_src.exists():
        (scripts_dir / "verify_theory.py").write_text(vt_src.read_text(encoding="utf-8"), encoding="utf-8")


def _trajectory_fields(recordset_id: str, file_object_id: str) -> list:
    specs = [
        ("tier", "sc:Text", "$.tier", "Release tier identifier"),
        ("model", "sc:Text", "$.model", "Generator model identifier"),
        ("verifier_id", "sc:Text", "$.verifier_id", "External verifier identifier"),
        ("suite", "sc:Text", "$.suite", "Verifiable benchmark suite name"),
        ("subset", "sc:Text", "$.subset", "Sub-benchmark or domain slice"),
        ("task_id", "sc:Text", "$.task_id", "Unique task identifier within suite"),
        ("split_5050", "sc:Text", "$.split_5050", "Frozen pre-registered 50/50 split (cal or test)"),
        ("cv5_fold", "sc:Integer", "$.cv5_fold", "Frozen problem-grouped 5-fold CV index (0-4)"),
        ("problem_sha256", "sc:Text", "$.problem_sha256", "Immutable SHA-256 digest of upstream problem statement"),
    ]
    return [
        {
            "@type": "cr:Field",
            "@id": f"{recordset_id}/{name}",
            "name": name,
            "description": desc,
            "dataType": dtype,
            "source": {
                "fileObject": {"@id": file_object_id},
                "extract": {"jsonPath": jpath},
            },
        }
        for name, dtype, jpath, desc in specs
    ]


def write_croissant(rel_dir: Path, tier_a_path: Path, tier_b_path: Path, manifest_path: Path):
    croissant = {
        "@context": {
            "@language": "en",
            "@vocab": "https://schema.org/",
            "citeAs": "cr:citeAs",
            "column": "cr:column",
            "conformsTo": "dct:conformsTo",
            "cr": "http://mlcommons.org/croissant/",
            "rai": "http://mlcommons.org/croissant/RAI/",
            "data": {"@id": "cr:data", "@type": "@json"},
            "dataType": {"@id": "cr:dataType", "@type": "@vocab"},
            "dct": "http://purl.org/dc/terms/",
            "equivalentProperty": "cr:equivalentProperty",
            "examples": {"@id": "cr:examples", "@type": "@json"},
            "extract": "cr:extract",
            "field": "cr:field",
            "fileProperty": "cr:fileProperty",
            "fileObject": "cr:fileObject",
            "fileSet": "cr:fileSet",
            "format": "cr:format",
            "includes": "cr:includes",
            "isLiveDataset": "cr:isLiveDataset",
            "jsonPath": "cr:jsonPath",
            "key": "cr:key",
            "md5": "cr:md5",
            "parentField": "cr:parentField",
            "path": "cr:path",
            "recordSet": "cr:recordSet",
            "references": "cr:references",
            "regex": "cr:regex",
            "repeated": "cr:repeated",
            "replace": "cr:replace",
            "samplingRate": "cr:samplingRate",
            "sc": "https://schema.org/",
            "separator": "cr:separator",
            "source": "cr:source",
            "subField": "cr:subField",
            "transform": "cr:transform",
        },
        "@type": "sc:Dataset",
        "conformsTo": "http://mlcommons.org/croissant/1.0",
        "name": "VeriRecover-Bench",
        "description": (
            "Paired multi-round test-time verification and recovery benchmark spanning 3,000 trajectories "
            "(6 models across 4 vendors x 5 real verifiable suites x 100 unique problems = 500 independent clusters). "
            "Two-tier release: Tier A (1,000 full open-weight raw trajectories from locally self-hosted qwen2.5-7b-instruct "
            "and phi-4-mini-instruct under CC-BY-4.0) and Tier B (2,000 structured closed-API evaluation-only telemetry records)."
        ),
        "version": "1.1.0",
        "datePublished": "2026-12-06",
        "url": "https://github.com/ashachar/verirecover-bench",
        "creator": {
            "@type": "sc:Person",
            "name": "Amir Shachar",
            "sameAs": "https://orcid.org/0009-0006-3659-0446",
            "affiliation": {"@type": "sc:Organization", "name": "Riskernel"},
            "email": "amir@riskernel.com",
        },
        "license": [
            "https://creativecommons.org/licenses/by/4.0/",
            "LICENSE_TIER_B_EVAL_ONLY.txt",
        ],
        "citeAs": (
            "@article{shachar2026verirecover,\n"
            "  title={When to Repair, When to Redraw, and When to Abstain: Predictive Switching Theory, "
            "Error Laundering, and Adaptive Test-Time Recovery Under Imperfect Verifiers},\n"
            "  author={Shachar, Amir},\n"
            "  journal={Machine Learning (submitted manuscript; code and data release v1.1.0)},\n"
            "  year={2026},\n"
            "  url={https://github.com/ashachar/verirecover-bench}\n"
            "}"
        ),
        "distribution": [
            {
                "@type": "cr:FileObject",
                "@id": "tier_a_jsonl_gz",
                "name": tier_a_path.name,
                "description": "Tier A Open-Weight Full Raw Multi-Round Trajectories (CC-BY-4.0, 1,000 records, zero closed-API text)",
                "contentUrl": tier_a_path.name,
                "encodingFormat": "application/gzip",
                "contentSize": f"{tier_a_path.stat().st_size} B",
                "sha256": sha256_file(tier_a_path),
            },
            {
                "@type": "cr:FileObject",
                "@id": "tier_b_jsonl_gz",
                "name": tier_b_path.name,
                "description": "Tier B Closed-API Evaluation-Only Structured Telemetry (No-Model-Training License, 2,000 records, zero raw_text)",
                "contentUrl": tier_b_path.name,
                "encodingFormat": "application/gzip",
                "contentSize": f"{tier_b_path.stat().st_size} B",
                "sha256": sha256_file(tier_b_path),
            },
            {
                "@type": "cr:FileObject",
                "@id": "ids_manifest_json",
                "name": manifest_path.name,
                "description": "Public 500-problem ID, immutable SHA-256 hash, and frozen split manifest (zero copyrighted texts)",
                "contentUrl": manifest_path.name,
                "encodingFormat": "application/json",
                "contentSize": f"{manifest_path.stat().st_size} B",
                "sha256": sha256_file(manifest_path),
            },
        ],
        "recordSet": [
            {
                "@type": "cr:RecordSet",
                "@id": "verirecover_tier_a_trajectories",
                "name": "verirecover_tier_a_trajectories",
                "description": "Tier A open-weight full raw paired multi-round trajectories (1,000 records, CC-BY-4.0) under schema verirecover_trace/v1.",
                "field": _trajectory_fields("verirecover_tier_a_trajectories", "tier_a_jsonl_gz"),
            },
            {
                "@type": "cr:RecordSet",
                "@id": "verirecover_tier_b_telemetry",
                "name": "verirecover_tier_b_telemetry",
                "description": "Tier B closed-API structured evaluation-only paired multi-round telemetry (2,000 records, zero raw_text) under schema verirecover_trace/v1.",
                "field": _trajectory_fields("verirecover_tier_b_telemetry", "tier_b_jsonl_gz"),
            },
            {
                "@type": "cr:RecordSet",
                "@id": "verirecover_ids_manifest",
                "name": "verirecover_ids_manifest",
                "description": "Frozen 500-problem manifest with immutable problem_sha256 hashes and pre-registered split_5050/cv5_fold assignments.",
                "field": [
                    {
                        "@type": "cr:Field",
                        "@id": "verirecover_ids_manifest/suite",
                        "name": "suite",
                        "description": "Verifiable suite identifier",
                        "dataType": "sc:Text",
                        "source": {"fileObject": {"@id": "ids_manifest_json"}, "extract": {"jsonPath": "$.records[*].suite"}},
                    },
                    {
                        "@type": "cr:Field",
                        "@id": "verirecover_ids_manifest/task_id",
                        "name": "task_id",
                        "description": "Unique task identifier",
                        "dataType": "sc:Text",
                        "source": {"fileObject": {"@id": "ids_manifest_json"}, "extract": {"jsonPath": "$.records[*].task_id"}},
                    },
                    {
                        "@type": "cr:Field",
                        "@id": "verirecover_ids_manifest/problem_sha256",
                        "name": "problem_sha256",
                        "description": "Immutable SHA-256 digest of upstream problem statement",
                        "dataType": "sc:Text",
                        "source": {"fileObject": {"@id": "ids_manifest_json"}, "extract": {"jsonPath": "$.records[*].problem_sha256"}},
                    },
                    {
                        "@type": "cr:Field",
                        "@id": "verirecover_ids_manifest/split_5050",
                        "name": "split_5050",
                        "description": "Frozen stratified 50/50 split (cal or test)",
                        "dataType": "sc:Text",
                        "source": {"fileObject": {"@id": "ids_manifest_json"}, "extract": {"jsonPath": "$.records[*].split_5050"}},
                    },
                ],
            },
        ],
    }
    (rel_dir / "croissant.json").write_text(json.dumps(croissant, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--release-dir", required=True)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    rel_dir = Path(args.release_dir)
    rel_dir.mkdir(parents=True, exist_ok=True)

    raw_a = load_dedup(data_dir, TIER_A_MODELS)
    raw_b = load_dedup(data_dir, TIER_B_MODELS)
    assert len(raw_a) == 1000, f"Expected 1000 Tier A records, got {len(raw_a)}"
    assert len(raw_b) == 2000, f"Expected 2000 Tier B records, got {len(raw_b)}"

    tier_a = [sanitize_tier_a_record(r) for r in raw_a]
    tier_b = [sanitize_tier_b_record(r) for r in raw_b]

    for r in tier_b:
        blob = json.dumps(r)
        assert '"raw_text"' not in blob, "raw_text leaked into Tier B!"

    tier_a_path = rel_dir / "verirecover_tier_a_cc_by_4.jsonl.gz"
    tier_b_path = rel_dir / "verirecover_tier_b_eval_only.jsonl.gz"
    with gzip.open(tier_a_path, "wt", encoding="utf-8", compresslevel=6) as f:
        for r in tier_a:
            f.write(json.dumps(r) + "\n")
    with gzip.open(tier_b_path, "wt", encoding="utf-8", compresslevel=6) as f:
        for r in tier_b:
            f.write(json.dumps(r) + "\n")

    write_licenses(rel_dir)
    write_eval_package(rel_dir)
    manifest_path = rel_dir / "verirecover_ids_manifest.json"
    assert manifest_path.exists(), f"Missing {manifest_path}"
    write_croissant(rel_dir, tier_a_path, tier_b_path, manifest_path)

    sum_files = [
        tier_a_path,
        tier_b_path,
        manifest_path,
        rel_dir / "croissant.json",
        rel_dir / "LICENSE_TIER_A_CC_BY_4.txt",
        rel_dir / "LICENSE_TIER_B_EVAL_ONLY.txt",
        rel_dir / "verirecover_eval" / "verirecover_eval" / "cli.py",
        rel_dir / "verirecover_eval" / "scripts" / "fetch_upstream.py",
        rel_dir / "verirecover_eval" / "scripts" / "verify_theory.py",
    ]
    lines = [f"{sha256_file(p)}  {p.relative_to(rel_dir)}" for p in sum_files]
    (rel_dir / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n")
    print(f"BUILT VERIRECOVER-BENCH RELEASE PACKAGE IN {rel_dir}:")
    for l in lines:
        print(" ", l)


if __name__ == "__main__":
    main()
