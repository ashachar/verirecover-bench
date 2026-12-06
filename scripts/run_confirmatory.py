#!/usr/bin/env python3
"""
Unified, Resumable, Checkpointed Confirmatory Benchmark Runner for VeriRecover-Bench (Phase 1).
Supports BOTH:
  - Tier A (locally self-hosted open-weight Ollama on Mac M3 Max: qwen3:14b, phi4:14b — 100% CC-BY-4.0 ToS-free,
            including cross-vendor local math verification qwen3:14b <-> phi4:14b per #122 M1!)
  - Tier B (proprietary API endpoints on box: claude-haiku-4-5, claude-sonnet-4-6, gemini-3.1-flash-lite, gemini-2.5-flash)

Records schema `verirecover_trace/v1` with:
  - Full dual compute (C_G, C_V, prompt_tokens, completion_tokens, latency_ms, output_sha256)
  - BigCodeBench per-test ablation (v_k1, v_k2, v_k3, y_gold) in ONE subprocess call
  - LiveCodeBench v6 natural public vs private judge
  - Planetarium s-expression V1-V3 verifier (r0=0.00) + official planetarium.evaluate (inline on box, post-scored for Mac Tier A)
  - Strictly cross-vendor neural math verification (zero same-vendor anywhere!)
  - All arms: OS, SR1, REP (1-2), RV (1-2), RED (1-3 for matched-cost Best-of-3 & SPLIT-EB), REP->RED, and ARR-FixedPoint!

Durable checkpointed JSONL stored strictly under data/confirmatory/ (NEVER /tmp).
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

try:
    import planetarium
    HAS_PLANETARIUM = hasattr(planetarium, "evaluate")
except Exception:
    HAS_PLANETARIUM = False


def read_env_val(path, key):
    p = Path(os.path.expanduser(path))
    if not p.exists():
        return ""
    for line in p.read_text().splitlines():
        if line.startswith(key + "="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


OMNI_KEY = read_env_val("~/.claude/local-secrets/omniroute.env", "OMNIROUTE_API_KEY") or read_env_val("~/.claude/local-secrets/omniroute.env", "API_KEY")
CLIPROXY_KEY = read_env_val("~/.claude/local-secrets/cliproxy.env", "CLIPROXY_API_KEY")

TIER_A_MODELS = {"qwen3:14b", "phi4:14b"}
TIER_B_MODELS = {"claude-haiku-4-5", "claude-sonnet-4-6", "gemini-3.1-flash-lite", "gemini-2.5-flash"}

MODEL_CONFIG = {
    "qwen3:14b":             ("ollama", "http://127.0.0.1:11434/api/chat", "", "qwen3:14b"),
    "phi4:14b":              ("ollama", "http://127.0.0.1:11434/api/chat", "", "phi4:14b"),
    "claude-haiku-4-5":      ("openai", "http://127.0.0.1:8318/v1/chat/completions", CLIPROXY_KEY, "claude-haiku-4-5-20251001"),
    "claude-sonnet-4-6":     ("openai", "http://127.0.0.1:8318/v1/chat/completions", CLIPROXY_KEY, "claude-sonnet-4-6"),
    "gemini-3.1-flash-lite": ("openai", "http://127.0.0.1:20128/v1/chat/completions", OMNI_KEY, "gemini/gemini-3.1-flash-lite"),
    "gemini-2.5-flash":      ("openai", "http://127.0.0.1:20128/v1/chat/completions", OMNI_KEY, "gemini/gemini-2.5-flash"),
}

# Strictly cross-vendor math verification pairing (AND Tier A stays 100% local open-weight per #122 M1!)
MATH_VERIFIER_MAP = {
    "qwen3:14b":             "phi4:14b",
    "phi4:14b":              "qwen3:14b",
    "claude-haiku-4-5":      "gemini-2.5-flash",
    "claude-sonnet-4-6":     "gemini-2.5-flash",
    "gemini-3.1-flash-lite": "claude-haiku-4-5",
    "gemini-2.5-flash":      "claude-haiku-4-5",
}


def sha256_str(s: str) -> str:
    return hashlib.sha256((s or "").encode("utf-8")).hexdigest()


def llm_call(model_alias, prompt, temperature=0.6, max_tokens=1600, retries=4, eff_max_override=None):
    kind, url, key, mname = MODEL_CONFIG[model_alias]
    # Gemini-2.5-flash uses internal thinking tokens; give generous headroom so output is never truncated
    if eff_max_override is not None:
        eff_max = eff_max_override
    else:
        eff_max = max(max_tokens, 8192) if model_alias == "gemini-2.5-flash" else max_tokens
    last_err = ""
    for attempt in range(retries):
        t0 = time.monotonic()
        try:
            if kind == "ollama":
                payload = {
                    "model": mname,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                    "keep_alive": "60m",
                    "options": {"temperature": temperature, "num_predict": eff_max, "num_ctx": 6144},
                }
                if model_alias.startswith("qwen3"):
                    payload["think"] = False
                body = json.dumps(payload).encode()
                req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=180) as r:
                    d = json.loads(r.read())
                txt = (d.get("message", {}).get("content") or "").strip()
                txt = re.sub(r"<think>[\s\S]*?</think>", "", txt).strip()
                return {
                    "ok": bool(txt),
                    "content": txt,
                    "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
                    "prompt_tokens": int(d.get("prompt_eval_count", 0) or 0),
                    "completion_tokens": int(d.get("eval_count", 0) or 0),
                    "output_sha256": sha256_str(txt),
                }
            else:
                payload = {
                    "model": mname,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": temperature,
                    "max_tokens": eff_max,
                }
                body = json.dumps(payload).encode()
                req = urllib.request.Request(
                    url, data=body,
                    headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
                )
                with urllib.request.urlopen(req, timeout=120) as r:
                    d = json.loads(r.read())
                txt = (d["choices"][0]["message"].get("content") or "").strip()
                txt = re.sub(r"<thought>[\s\S]*?</thought>", "", txt).strip()
                usage = d.get("usage") or {}
                return {
                    "ok": bool(txt),
                    "content": txt,
                    "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
                    "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
                    "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
                    "output_sha256": sha256_str(txt),
                }
        except urllib.error.HTTPError as e:
            last_err = f"HTTP {e.code}"
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(min(20.0, 1.5 * (2 ** attempt)))
                continue
            break
        except Exception as e:
            last_err = str(e)[:140]
            time.sleep(min(15.0, 1.5 * (2 ** attempt)))
    return {
        "ok": False, "content": "", "latency_ms": 0.0,
        "prompt_tokens": 0, "completion_tokens": 0, "output_sha256": sha256_str(""),
        "api_err": last_err,
    }


# =============================================================================
# 1. BIGCODEBENCH EVALUATOR (k in {1, 2, 3} + full y_gold in ONE subprocess!)
# =============================================================================
BCB_MULTI_RUNNER = r'''
import json, os, sys, tempfile, traceback, unittest
data = json.loads(sys.stdin.read())
cand_code = data["cand_code"]
test_code = data["test_code"]

with tempfile.TemporaryDirectory() as td:
    os.chdir(td)
    ns = {"__name__": "cand_mod"}
    try:
        exec(cand_code, ns)
    except SyntaxError as e:
        print(json.dumps({"v_k1": False, "v_k2": False, "v_k3": False, "y_gold": False, "err_class": "syntax_runtime", "diag": f"SyntaxError line {e.lineno}: {e.msg}"}))
        sys.exit(0)
    except Exception as e:
        print(json.dumps({"v_k1": False, "v_k2": False, "v_k3": False, "y_gold": False, "err_class": "syntax_runtime", "diag": f"Exec {type(e).__name__}: {str(e)[:200]}"}))
        sys.exit(0)
    try:
        exec(test_code, ns)
    except Exception as e:
        print(json.dumps({"v_k1": False, "v_k2": False, "v_k3": False, "y_gold": False, "err_class": "syntax_runtime", "diag": f"Test load {type(e).__name__}: {str(e)[:200]}"}))
        sys.exit(0)
    tc_cls = next((v for v in ns.values() if isinstance(v, type) and issubclass(v, unittest.TestCase) and v is not unittest.TestCase), None)
    if tc_cls is None:
        print(json.dumps({"v_k1": False, "v_k2": False, "v_k3": False, "y_gold": False, "err_class": "syntax_runtime", "diag": "No TestCase class"}))
        sys.exit(0)
    names = sorted(unittest.TestLoader().getTestCaseNames(tc_cls))
    per_ok = []
    first_vis_err = None
    for idx, nm in enumerate(names):
        res = unittest.TestResult()
        unittest.TestSuite([tc_cls(nm)]).run(res)
        ok_i = res.wasSuccessful()
        per_ok.append(ok_i)
        if idx < 2 and not ok_i and first_vis_err is None:
            if res.errors:
                tb = res.errors[0][1]
                tail = [l.strip() for l in tb.strip().splitlines() if l.strip()][-1]
                first_vis_err = ("syntax_runtime", f"Runtime error in {nm}: {tail[:220]}")
            else:
                tb = res.failures[0][1]
                tail = [l.strip() for l in tb.strip().splitlines() if l.strip()][-1]
                first_vis_err = ("assertion_fail", f"Assertion failure in {nm}: {tail[:220]}")
    vk1 = all(per_ok[:1]) if len(per_ok) >= 1 else False
    vk2 = all(per_ok[:2]) if len(per_ok) >= 2 else False
    vk3 = all(per_ok[:3]) if len(per_ok) >= 3 else False
    y_all = all(per_ok) and len(per_ok) >= 4
    ec, dg = ("none", "") if vk2 else (first_vis_err or ("assertion_fail", "Visible test failed"))
    print(json.dumps({"v_k1": vk1, "v_k2": vk2, "v_k3": vk3, "y_gold": y_all, "err_class": ec, "diag": dg}))
'''


def extract_python_code(text):
    m = re.findall(r"```(?:python)?\s*([\s\S]*?)```", text or "", re.I)
    return m[-1].strip() if m else (text or "").strip()


def score_bcb(text, task):
    code = extract_python_code(text)
    if not code:
        return {"v_pass": False, "v_k1": False, "v_k2": False, "v_k3": False, "y_gold": False, "err_class": "incomplete", "diag": "Empty code response"}
    try:
        proc = subprocess.run(
            [sys.executable, "-c", BCB_MULTI_RUNNER],
            input=json.dumps({"cand_code": code, "test_code": task["test_code"]}),
            text=True, capture_output=True, timeout=8.0,
        )
        lines = [l for l in proc.stdout.strip().splitlines() if l.strip()]
        if lines:
            d = json.loads(lines[-1])
            return {"v_pass": bool(d["v_k2"]), "v_k1": bool(d["v_k1"]), "v_k2": bool(d["v_k2"]), "v_k3": bool(d["v_k3"]), "y_gold": bool(d["y_gold"]), "err_class": d["err_class"], "diag": d["diag"]}
        return {"v_pass": False, "v_k1": False, "v_k2": False, "v_k3": False, "y_gold": False, "err_class": "syntax_runtime", "diag": (proc.stderr or "crash")[:200]}
    except subprocess.TimeoutExpired:
        return {"v_pass": False, "v_k1": False, "v_k2": False, "v_k3": False, "y_gold": False, "err_class": "timeout", "diag": "Execution timed out (8s)"}
    except Exception as e:
        return {"v_pass": False, "v_k1": False, "v_k2": False, "v_k3": False, "y_gold": False, "err_class": "syntax_runtime", "diag": str(e)[:200]}


# =============================================================================
# 2. LIVECODEBENCH v6 EVALUATOR
# =============================================================================
LCB_RUNNER = r'''
import json, os, subprocess, sys, tempfile
data = json.loads(sys.stdin.read())
code, tests, tlim = data["code"], data["tests"], float(data["timeout"])
with tempfile.TemporaryDirectory() as td:
    script = os.path.join(td, "sol.py")
    with open(script, "w") as f: f.write(code)
    try:
        compile(code, script, "exec")
    except SyntaxError as e:
        print(json.dumps({"ok": False, "err_class": "syntax_runtime", "diag": f"SyntaxError line {e.lineno}: {e.msg}"}))
        sys.exit(0)
    def norm(s): return "\n".join(l.rstrip() for l in s.strip().splitlines())
    for idx, tc in enumerate(tests):
        try:
            p = subprocess.run([sys.executable, script], input=tc["input"], text=True, capture_output=True, timeout=tlim, cwd=td)
        except subprocess.TimeoutExpired:
            print(json.dumps({"ok": False, "err_class": "timeout", "diag": f"TLE ({tlim}s) on test #{idx+1}"}))
            sys.exit(0)
        if p.returncode != 0:
            el = [l.strip() for l in p.stderr.strip().splitlines() if l.strip()]
            print(json.dumps({"ok": False, "err_class": "syntax_runtime", "diag": f"Runtime error test #{idx+1}: {(el[-1] if el else p.returncode)}"[:220]}))
            sys.exit(0)
        if norm(p.stdout) != norm(tc["output"]):
            print(json.dumps({"ok": False, "err_class": "assertion_fail", "diag": f"Wrong Answer sample #{idx+1}: expected {norm(tc['output'])[:60]!r}, got {norm(p.stdout)[:60]!r}"}))
            sys.exit(0)
    print(json.dumps({"ok": True, "err_class": "none", "diag": ""}))
'''


def _run_lcb(code, tests, tlim=2.0):
    try:
        proc = subprocess.run(
            [sys.executable, "-c", LCB_RUNNER],
            input=json.dumps({"code": code, "tests": tests, "timeout": tlim}),
            text=True, capture_output=True, timeout=max(8.0, tlim * len(tests) + 3.0),
        )
        lines = [l for l in proc.stdout.strip().splitlines() if l.strip()]
        if lines:
            return json.loads(lines[-1])
        return {"ok": False, "err_class": "syntax_runtime", "diag": (proc.stderr or "crash")[:200]}
    except subprocess.TimeoutExpired:
        return {"ok": False, "err_class": "timeout", "diag": "Suite timed out"}
    except Exception as e:
        return {"ok": False, "err_class": "syntax_runtime", "diag": str(e)[:200]}


def score_lcb(text, task):
    code = extract_python_code(text)
    if not code:
        return {"v_pass": False, "y_gold": False, "err_class": "incomplete", "diag": "Empty code response"}
    vr = _run_lcb(code, task["public_tests"], tlim=2.0)
    if not vr["ok"]:
        y_ok = False
    else:
        gr = _run_lcb(code, task["private_tests"], tlim=2.0)
        y_ok = bool(gr["ok"])
    return {"v_pass": bool(vr["ok"]), "y_gold": bool(y_ok), "err_class": vr["err_class"], "diag": vr["diag"]}


# =============================================================================
# 3. PLANETARIUM PDDL EVALUATOR (S-exp V1-V3, r0=0.00 + official planetarium.evaluate)
# =============================================================================
def parse_sexp(s):
    s = re.sub(r";[^\n]*", "", s or "")
    toks = re.findall(r"\(|\)|[^\s()]+", s)
    stack = [[]]
    for t in toks:
        if t == "(":
            stack.append([])
        elif t == ")":
            if len(stack) == 1:
                return None
            node = stack.pop()
            stack[-1].append(node)
        else:
            stack[-1].append(t)
    return stack[0][0] if len(stack) == 1 and len(stack[0]) == 1 else None


def extract_pddl(txt):
    m = re.search(r"```(?:pddl|lisp)?\s*(\(define[\s\S]*?\))\s*```", txt or "", re.I)
    if m:
        return m.group(1).strip()
    idx = (txt or "").find("(define")
    if idx < 0:
        return ""
    depth, out = 0, []
    for ch in txt[idx:]:
        out.append(ch)
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return "".join(out).strip()
    return ""


def score_pddl(text, task):
    dom = task["pddl_domain"]
    pddl = extract_pddl(text)
    tree = parse_sexp(pddl)
    if not isinstance(tree, list) or len(tree) < 4 or str(tree[0]).lower() != "define":
        return {"v_pass": False, "y_gold": False, "err_class": "v1_schema", "diag": "Missing or invalid (define ...) PDDL s-expression", "extracted_pddl": pddl}
    secs = {}
    for item in tree[1:]:
        if isinstance(item, list) and item and isinstance(item[0], str):
            secs[item[0].lower()] = item[1:]
    for req in (":domain", ":objects", ":init", ":goal"):
        if req not in secs:
            return {"v_pass": False, "y_gold": False, "err_class": "v1_schema", "diag": f"Missing required PDDL section {req}", "extracted_pddl": pddl}
    if not secs[":domain"] or str(secs[":domain"][0]).lower() != dom:
        return {"v_pass": False, "y_gold": False, "err_class": "v1_schema", "diag": f"Domain mismatch: expected {dom}", "extracted_pddl": pddl}
    objs = set()
    raw_o = secs[":objects"]
    i = 0
    while i < len(raw_o):
        if raw_o[i] == "-":
            i += 2
        else:
            if isinstance(raw_o[i], str):
                objs.add(raw_o[i].lower())
            i += 1
    init_atoms = [a for a in secs[":init"] if isinstance(a, list) and a]
    g_raw = secs[":goal"]
    if not g_raw or not isinstance(g_raw[0], list):
        return {"v_pass": False, "y_gold": False, "err_class": "v1_schema", "diag": "Invalid :goal formula", "extracted_pddl": pddl}
    g0 = g_raw[0]
    goal_atoms = [a for a in g0[1:] if isinstance(a, list) and a] if str(g0[0]).lower() == "and" else [g0]
    allowed = {
        "blocksworld": {"on": 2, "on-table": 1, "clear": 1, "arm-empty": 0, "holding": 1},
        "gripper": {"room": 1, "ball": 1, "gripper": 1, "at-robby": 1, "at": 2, "free": 1, "carry": 2},
    }[dom]
    for sec_name, atoms in [("init", init_atoms), ("goal", goal_atoms)]:
        if not atoms:
            return {"v_pass": False, "y_gold": False, "err_class": "v2_grounding", "diag": f"Empty {sec_name} section", "extracted_pddl": pddl}
        for a in atoms:
            pred = str(a[0]).lower()
            args = [str(x).lower() for x in a[1:]]
            if pred not in allowed:
                return {"v_pass": False, "y_gold": False, "err_class": "v2_grounding", "diag": f"Unknown predicate '{pred}' in {sec_name}", "extracted_pddl": pddl}
            if len(args) != allowed[pred]:
                return {"v_pass": False, "y_gold": False, "err_class": "v2_grounding", "diag": f"Predicate '{pred}' expects {allowed[pred]} args, got {len(args)}", "extracted_pddl": pddl}
            for arg in args:
                if arg not in objs:
                    return {"v_pass": False, "y_gold": False, "err_class": "v2_grounding", "diag": f"Undeclared object '{arg}' in {sec_name}", "extracted_pddl": pddl}
    if dom == "blocksworld":
        ont = {str(a[1]).lower() for a in init_atoms if str(a[0]).lower() == "on-table"}
        onb = {str(a[1]).lower() for a in init_atoms if str(a[0]).lower() == "on"}
        if ont & onb:
            return {"v_pass": False, "y_gold": False, "err_class": "v3_consistency", "diag": f"Block(s) both on-table and on another block: {sorted(ont & onb)}", "extracted_pddl": pddl}
        for a in init_atoms:
            if str(a[0]).lower() == "on" and str(a[1]).lower() == str(a[2]).lower():
                return {"v_pass": False, "y_gold": False, "err_class": "v3_consistency", "diag": f"Self-loop (on {a[1]} {a[1]})", "extracted_pddl": pddl}
    elif dom == "gripper":
        rob = [str(a[1]).lower() for a in init_atoms if str(a[0]).lower() == "at-robby"]
        if len(rob) != 1:
            return {"v_pass": False, "y_gold": False, "err_class": "v3_consistency", "diag": f"Expected exactly 1 (at-robby ?r) in :init, found {len(rob)}", "extracted_pddl": pddl}

    # Passed V1-V3! Score with official planetarium.evaluate if available locally (box), else None for offline box pass!
    y_ok = None
    if HAS_PLANETARIUM:
        try:
            p_ok, _, eq = planetarium.evaluate(task["gold_pddl"], pddl, check_solveable=False)
            y_ok = bool(p_ok and eq)
        except Exception:
            y_ok = False
    return {"v_pass": True, "y_gold": y_ok, "err_class": "none", "diag": "", "extracted_pddl": pddl}


# =============================================================================
# 4. STRICTLY CROSS-VENDOR NEURAL MATH VERIFIER
# =============================================================================
def extract_boxed(text):
    if not text:
        return ""
    idx = text.rfind("\\boxed{")
    if idx >= 0:
        depth, out = 0, []
        for ch in text[idx + 7:]:
            if ch == "{":
                depth += 1
                out.append(ch)
            elif ch == "}":
                if depth == 0:
                    return "".join(out).strip()
                depth -= 1
                out.append(ch)
            else:
                out.append(ch)
    m = re.findall(r"(?:final answer|answer)\s*(?:is|:)\s*\$?(-?\d+)\$?", text, re.I)
    return m[-1].strip() if m else ""


def norm_int_ans(s):
    s = re.sub(r"[\s,$\\]", "", str(s or "")).strip()
    m = re.search(r"-?\d+", s)
    return str(int(m.group(0))) if m else s


def extract_json_dict_v2(text):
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


def extract_json_dict(text):
    return extract_json_dict_v2(text)


def score_math(text, task, verifier_model):
    pred = extract_boxed(text)
    y_gold = bool(pred) and (norm_int_ans(pred) == norm_int_ans(task["gold_answer"]))
    if not pred:
        return {"v_pass": False, "y_gold": False, "err_class": "incomplete", "v_conf": 0.99, "diag": "No final \\boxed{...} integer answer found.", "pred_ans": "", "v_tokens": 0, "v_latency_ms": 0.0}
    v_prompt = (
        "You are an independent Olympiad mathematics verifier. Audit the candidate solution step-by-step for arithmetic, "
        "algebraic, case-counting, or setup errors. Do not assume it is correct; explicitly verify key equations.\n"
        "Do NOT write any step-by-step essay, markdown, or preamble. Start your response immediately with '{' and end with '}'.\n"
        "Respond ONLY with a valid single-line JSON object (do NOT put unescaped backslashes inside JSON strings):\n"
        '{"verdict": "PASS" or "FAIL", "error_class": "none" or "arithmetic_algebra" or "setup_logic" or "incomplete", "confidence": 0.0 to 1.0, "diagnostic": "one crisp sentence identifying the exact first mistake or confirming verification"}\n\n'
        f"PROBLEM:\n{task['prompt_text']}\n\nCANDIDATE SOLUTION:\n{text[:3000]}"
    )
    is_thinking_verifier = verifier_model == "gemini-2.5-flash"
    v_mtok = 4096 if is_thinking_verifier else 1000
    vr = llm_call(verifier_model, v_prompt, temperature=0.0, max_tokens=v_mtok, eff_max_override=v_mtok)
    vd = extract_json_dict_v2(vr["content"]) if vr["ok"] else None
    v_toks = vr["prompt_tokens"] + vr["completion_tokens"]
    if not vd or str(vd.get("verdict", "")).upper() not in ("PASS", "FAIL"):
        # Strict FAIL-CLOSED fallback (zero fail-open ship-on-crash)
        return {"v_pass": False, "y_gold": y_gold, "err_class": "parse_error", "v_conf": 0.0, "diag": "Malformed verifier JSON (fail-closed).", "pred_ans": pred, "v_tokens": v_toks, "v_latency_ms": vr["latency_ms"]}
    v_pass = str(vd["verdict"]).upper() == "PASS"
    ecls = "none" if v_pass else str(vd.get("error_class", "setup_logic")).lower()
    if ecls not in ("none", "arithmetic_algebra", "setup_logic", "incomplete"):
        ecls = "setup_logic"
    try:
        v_conf = max(0.0, min(1.0, float(vd.get("confidence", 0.7))))
    except Exception:
        v_conf = 0.7
    diag = "" if v_pass else str(vd.get("diagnostic", "Error detected in derivation."))[:240]
    return {"v_pass": v_pass, "y_gold": y_gold, "err_class": ecls, "v_conf": round(v_conf, 3), "diag": diag, "pred_ans": pred, "v_tokens": v_toks, "v_latency_ms": vr["latency_ms"]}


# =============================================================================
# PROMPTS & MULTI-ARM EXECUTION
# =============================================================================
def build_os_prompt(task):
    s = task["suite"]
    if s == "bcb_code":
        return (
            "Complete the following Python function according to the specification. "
            "Output ONLY complete runnable Python code inside a single ```python ... ``` block.\n\n"
            f"{task['prompt_text']}"
        )
    if s == "lcb_code":
        return (
            "Solve the following competitive programming problem in Python 3. "
            "Read input from standard input (sys.stdin) and write the exact answer to standard output (stdout). "
            "Output ONLY a complete self-contained Python 3 program inside a single ```python ... ``` block.\n\n"
            f"PROBLEM ({task.get('title', '')}):\n{task['prompt_text'][:3500]}"
        )
    if s in ("pddl_explicit", "pddl_abstract"):
        dom = task["pddl_domain"]
        hint = {
            "blocksworld": "Requirements: (:requirements :strips). Predicates: (on ?x ?y), (on-table ?x), (clear ?x), (arm-empty), (holding ?x). Untyped (:objects b1 b2 ...).",
            "gripper": "Requirements: (:requirements :strips). Predicates: (room ?r), (ball ?b), (gripper ?g), (at-robby ?r), (at ?b ?r), (free ?g), (carry ?b ?g). Untyped (:objects ...).",
        }[dom]
        return (
            f"Translate the following {dom} planning problem into a valid PDDL problem file.\n{hint}\n"
            f"Output ONLY the PDDL inside a single ```pddl ... ``` block.\n\nProblem:\n{task['prompt_text']}"
        )
    if s == "math_xfam":
        return (
            "Solve the following Olympiad mathematics problem carefully step by step. "
            "Express your final integer answer inside \\boxed{...}.\n\n"
            f"PROBLEM:\n{task['prompt_text']}"
        )
    raise ValueError(s)


def run_one_instance(model_alias, task):
    suite = task["suite"]
    is_tier_a = model_alias in TIER_A_MODELS
    os_prompt = build_os_prompt(task)
    v_id = {
        "bcb_code": "unittest_first2",
        "lcb_code": "lcb_public_stdin",
        "pddl_explicit": "pddl_sexp_v1_v3",
        "pddl_abstract": "pddl_sexp_v1_v3",
        "math_xfam": MATH_VERIFIER_MAP[model_alias],
    }[suite]

    mtok = {"bcb_code": 1100, "lcb_code": 1400, "pddl_explicit": 1300, "pddl_abstract": 1300, "math_xfam": 2000}[suite]
    if is_tier_a and suite == "math_xfam":
        mtok = 1600

    def score_fn(txt):
        if suite == "bcb_code": return score_bcb(txt, task)
        if suite == "lcb_code": return score_lcb(txt, task)
        if suite in ("pddl_explicit", "pddl_abstract"): return score_pddl(txt, task)
        if suite == "math_xfam": return score_math(txt, task, v_id)
        raise ValueError(suite)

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
            "diag": sc["diag"] if is_tier_a else sc["err_class"],
        }
        if "v_conf" in sc: step["v_conf"] = sc["v_conf"]
        if "v_tokens" in sc: step["v_tokens"] = sc["v_tokens"]
        if "v_latency_ms" in sc: step["v_latency_ms"] = sc["v_latency_ms"]
        if "v_k1" in sc:
            step["v_k1"], step["v_k2"], step["v_k3"] = sc["v_k1"], sc["v_k2"], sc["v_k3"]
        if is_tier_a:
            step["raw_text"] = llm_res["content"]
        if "extracted_pddl" in sc and not HAS_PLANETARIUM:
            step["extracted_pddl"] = sc["extracted_pddl"]
        return step

    def make_sr(prev):
        return (
            f"{os_prompt}\n\nHere is your previous attempt:\n{prev[:2500]}\n\n"
            "Carefully audit your previous attempt for edge cases, calculation mistakes, or specification mismatches. "
            "Provide your corrected complete answer in the exact required format."
        )

    def make_rep(prev, diag):
        return (
            f"{os_prompt}\n\nYour previous attempt failed automated verification:\n{prev[:2500]}\n\n"
            f"VERIFIER DIAGNOSTIC:\n{diag}\n\n"
            "Fix the diagnosed issue and output your corrected complete answer in the exact required format."
        )

    def make_rv(prev):
        return (
            f"{os_prompt}\n\nYour previous attempt failed automated verification (no error details available):\n{prev[:2500]}\n\n"
            "Revise your attempt to produce a corrected complete answer in the exact required format."
        )

    # 1. OS
    r0 = llm_call(model_alias, os_prompt, temperature=0.6, max_tokens=mtok)
    s0 = score_fn(r0["content"]) if r0["ok"] else {"v_pass": False, "y_gold": False, "err_class": "api_err", "diag": r0.get("api_err", "API error")}
    step_os = pack_step(r0, s0, round_idx=0)

    # 2. SR1
    sr1_r = llm_call(model_alias, make_sr(r0["content"]), temperature=0.6, max_tokens=mtok)
    sr1_s = score_fn(sr1_r["content"]) if sr1_r["ok"] else {"v_pass": False, "y_gold": False, "err_class": "api_err", "diag": ""}
    step_sr1 = pack_step(sr1_r, sr1_s, round_idx=1)

    rec = {
        "schema": "verirecover_trace/v1",
        "tier": "A_open_weight_cc_by_4" if is_tier_a else "B_closed_api_eval_only",
        "model": model_alias,
        "verifier_id": v_id,
        "suite": suite,
        "subset": task["subset"],
        "task_id": task["task_id"],
        "split_5050": task["split_5050"],
        "cv5_fold": task["cv5_fold"],
        "problem_sha256": task["problem_sha256"],
        "os": step_os,
        "sr1": step_sr1,
    }

    if s0["v_pass"]:
        rec["rep"] = [step_os]
        rec["rv"] = [step_os]
        rec["red"] = [step_os]
        rec["rep_then_red"] = step_os
        rec["arr_fixed_point"] = step_os
        return rec

    # 3. REP (rounds 1-2)
    rep_trace, cur_txt, cur_diag = [], r0["content"], s0["diag"]
    for rd in (1, 2):
        rr = llm_call(model_alias, make_rep(cur_txt, cur_diag), temperature=0.6, max_tokens=mtok)
        rs = score_fn(rr["content"]) if rr["ok"] else {"v_pass": False, "y_gold": False, "err_class": "api_err", "diag": ""}
        rep_trace.append(pack_step(rr, rs, round_idx=rd))
        if rs["v_pass"]:
            break
        cur_txt, cur_diag = rr["content"], rs["diag"]
    rec["rep"] = rep_trace

    # 4. RV (rounds 1-2)
    rv_trace, cur_txt = [], r0["content"]
    for rd in (1, 2):
        rr = llm_call(model_alias, make_rv(cur_txt), temperature=0.6, max_tokens=mtok)
        rs = score_fn(rr["content"]) if rr["ok"] else {"v_pass": False, "y_gold": False, "err_class": "api_err", "diag": ""}
        rv_trace.append(pack_step(rr, rs, round_idx=rd))
        if rs["v_pass"]:
            break
        cur_txt = rr["content"]
    rec["rv"] = rv_trace

    # 5. RED (rounds 1-3: covers RED-1, RED-2, AND matched-cost Best-of-3 / SPLIT-EB full non-repair grid!)
    red_trace = []
    for rd in (1, 2, 3):
        rr = llm_call(model_alias, os_prompt, temperature=0.7, max_tokens=mtok)
        rs = score_fn(rr["content"]) if rr["ok"] else {"v_pass": False, "y_gold": False, "err_class": "api_err", "diag": ""}
        red_trace.append(pack_step(rr, rs, round_idx=rd))
        if rs["v_pass"]:
            break
    rec["red"] = red_trace

    # 6. Non-stationary REP->RED (Corollary 2.1)
    rec["rep_then_red"] = rep_trace[0] if rep_trace[0]["v_pass"] else red_trace[0]

    # 7. ARR-FixedPoint (faithful black-box adaptation of Bilal et al., arXiv:2610.28294):
    # If REP-1 passes -> return REP-1; else if error class or output stagnates -> switch to fresh RED; else continue REP-2!
    if rep_trace[0]["v_pass"]:
        rec["arr_fixed_point"] = rep_trace[0]
    else:
        stagnated = (
            rep_trace[0]["err_class"] == step_os["err_class"]
            or rep_trace[0]["output_sha256"] == step_os["output_sha256"]
        )
        rec["arr_fixed_point"] = red_trace[0] if stagnated else rep_trace[-1]

    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--suites", nargs="+", default=None)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = [json.loads(l) for l in open(args.manifest) if l.strip()]
    if args.suites:
        tasks = [t for t in tasks if t["suite"] in set(args.suites)]
    if args.limit > 0:
        tasks = tasks[:args.limit]

    print(f"Loaded {len(tasks)} tasks for models={args.models} | HAS_PLANETARIUM={HAS_PLANETARIUM} | workers={args.workers}", flush=True)

    for model in args.models:
        safe_m = model.replace(":", "_")
        out_path = out_dir / f"traces_{safe_m}.jsonl"
        done = set()
        if out_path.exists():
            for line in out_path.open():
                if line.strip():
                    try:
                        r = json.loads(line)
                        if r.get("os", {}).get("ok"):
                            done.add((r["suite"], r["task_id"]))
                    except Exception:
                        pass
        todo = [t for t in tasks if (t["suite"], t["task_id"]) not in done]
        print(f"\n=== MODEL {model}: {len(done)} already done, {len(todo)} remaining -> {out_path} ===", flush=True)
        if not todo:
            continue

        lock = threading.Lock()
        t_start = time.monotonic()
        completed = 0
        errs = 0

        def worker(t):
            return run_one_instance(model, t)

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(worker, t): t for t in todo}
            for fut in as_completed(futs):
                rec = fut.result()
                with lock:
                    with out_path.open("a") as f:
                        f.write(json.dumps(rec) + "\n")
                    completed += 1
                    if not rec["os"]["ok"]:
                        errs += 1
                    if completed % 10 == 0 or completed == len(todo):
                        elapsed = time.monotonic() - t_start
                        rate = completed / max(elapsed, 1e-6)
                        eta_m = (len(todo) - completed) / max(rate, 1e-6) / 60.0
                        print(f"  [{model}] {len(done)+completed}/{len(done)+len(todo)} done ({errs} api_err) | {rate*60:.1f} inst/min | ETA {eta_m:.1f}m", flush=True)


if __name__ == "__main__":
    main()
