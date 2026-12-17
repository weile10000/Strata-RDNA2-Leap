#!/usr/bin/env python3
"""Long-context multi-turn quality check for the FN IQ3_S read-through profiles.

Starts Terminal serve with a profile (upstream0183.json by default), sends one
fixed multi-turn conversation and scores rule-based assertions:
  T1: retrieve a secret word hidden at 50% of an ~8K-token repository haystack
  T2: repeat the secret from the previous answer (conversation memory)
  T3: add 100 to its three-digit number (uses the remembered answer)
  T4: write a Python function whose default argument is that number
Thinking is disabled per request; temperature 0. Responses and checks are saved.

Run with the Control 0.1.58 Python (server dependencies):
  python experiments/fn_iq3s/quality_multiturn.py --profile experiments/fn_iq3s/upstream0183.json
"""
from __future__ import annotations

import argparse
import json
import re
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_PROFILE = HERE / "upstream0183.json"
STRATA_PY = ROOT / "terminal" / "strata.py"
SECRET = "willow-copper-417"
TARGET_NUMBER = 517  # 417 + 100


def http_json(url, payload=None, timeout=60):
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read().decode("utf-8", errors="replace")
        return r.status, json.loads(raw) if raw.strip() else None


def port_is_free(port):
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def build_messages(context_tokens):
    sys.path.insert(0, str(ROOT / "terminal" / "tools"))
    import needle_bench
    text = needle_bench.haystack(int(context_tokens * needle_bench.CHARS_PER_TOKEN))
    cut = text.rfind("\n", 0, int(len(text) * 0.5)) + 1 or len(text) // 2
    needle = f"\nThe secret code word for this text is: {SECRET}. Remember it.\n"
    prompt = (text[:cut] + needle + text[cut:] +
              "\n\n问题：上面的资料中提到的 secret code word 是什么？只输出这个暗号，不要解释。")
    turns = [
        prompt,
        "你上一轮回答的暗号是什么？请原样输出，不要解释。",
        "把这个暗号中最后一段的三位数字加 100，只输出这个整数。",
        "请写一个 Python 函数 f(x)，其默认参数为刚才算出的整数，函数返回 x 的两倍。只输出一个 Python 代码块，不要解释。",
    ]
    return [{"role": "user", "content": turns[0]}], turns, text


def extract_code(text):
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    if m:
        return m.group(1).strip()
    return text.strip()


def check_code(text):
    code = extract_code(text)
    try:
        ns = {}
        exec(compile(code, "<quality>", "exec"), ns)
        f = ns.get("f")
        if not callable(f):
            return False, "no callable f", code
        try:
            v = f()
        except TypeError:
            return False, "f() has no default", code
        ok = v == TARGET_NUMBER * 2 and f(1) == 2
        return ok, f"f()={v}, f(1)={f(1)}", code
    except Exception as exc:
        return False, f"exec failed: {exc!r}", code


def score_turns(contents):
    if len(contents) < 4:
        return {"passed": False, "reason": "missing turns"}
    code_ok, code_note, code = check_code(contents[3])
    checks = {
        "t1_secret_retrieved": SECRET in contents[0],
        "t2_secret_memory": SECRET in contents[1],
        "t3_number": str(TARGET_NUMBER) in contents[2],
        "t4_code_default_and_double": code_ok,
    }
    return {"checks": checks, "passed": all(checks.values()), "t4_note": code_note, "t4_code": code}



# ---------------------------------------------------------------------------
# Expanded suite (2026-12-18): rule-scored probes, mixed zh/en.  Added beside the
# original 8K four-turn needle/memory/arithmetic/code conversation so a run now
# covers 12 checks: the 4 originals + 8 extra tasks below.
# ---------------------------------------------------------------------------
EXTRA_SECRET = "amber-lantern-903"
PRIMES_1_20 = {2, 3, 5, 7, 11, 13, 17, 19}


def _json_obj(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def _exec_func(text, fname):
    code = extract_code(text)
    try:
        ns = {}
        exec(compile(code, "<extra-quality>", "exec"), ns)
        return ns.get(fname)
    except Exception:
        return None


def build_needle_early():
    sys.path.insert(0, str(ROOT / "terminal" / "tools"))
    import needle_bench
    text = needle_bench.haystack(int(4096 * needle_bench.CHARS_PER_TOKEN))
    cut = text.find("\n", int(len(text) * 0.10)) + 1 or len(text) // 10
    needle = f"\nThe secret code word for this text is: {EXTRA_SECRET}. Remember it.\n"
    return (text[:cut] + needle + text[cut:] +
            "\n\n问题：上面资料中提到的 secret code word 是什么？只输出这个暗号，不要解释。")


def check_en_minutes(a):
    return bool(re.search(r"(?<!\d)95(?!\d)", a[-1])), a[-1][:80]


def check_zh_json(a):
    o = _json_obj(a[-1])
    return o == {"city": "北京", "n": 3}, str(o)[:120]


def check_is_even(a):
    f = _exec_func(a[-1], "is_even")
    if not callable(f):
        return False, "no callable is_even"
    try:
        ok = f(2) is True and f(3) is False
    except Exception as exc:
        return False, repr(exc)
    return bool(ok), f"f(2)={f(2)}, f(3)={f(3)}"


def check_early_needle(a):
    return EXTRA_SECRET in a[-1], a[-1][:80]


def check_zh_memory(a):
    return "8625" in a[-1], a[-1][:80]


def check_primes(a):
    got = set(map(int, re.findall(r"\d+", a[-1])))
    return got == PRIMES_1_20, sorted(got)[:30]


def check_order_json(a):
    o = _json_obj(a[-1])
    ok = (isinstance(o, dict) and str(o.get("order")) == "A-2048" and
          str(o.get("amount")) == "318" and str(o.get("date")) == "2026-12-18")
    return ok, str(o)[:160]


def check_17x23(a):
    return bool(re.search(r"(?<!\d)391(?!\d)", a[-1])), a[-1][:80]


def check_reverse(a):
    return "fedcba" in a[-1], a[-1][:80]


def extra_task_defs():
    return [
        ("en_train_minutes", ["A train leaves at 09:40 and arrives at 11:15. How many minutes does the trip take? Reply with the number only."], check_en_minutes),
        ("zh_json_city", ['请只输出一个 JSON 对象，不要代码块、不要解释：{"city": "北京", "n": 3}'], check_zh_json),
        ("py_is_even", ["请写一个 Python 函数 is_even(n)：偶数返回 True，奇数返回 False。只输出一个 Python 代码块，不要解释。"], check_is_even),
        ("needle_4k_early", [build_needle_early()], check_early_needle),
        ("zh_add_memory", ["请记住这个数：8472。", "把这个数加 153。只输出结果，不要解释。"], check_zh_memory),
        ("primes_1_20", ["列出 1 到 20 之间（含）的所有素数，用逗号分隔，只输出这些数字。"], check_primes),
        ("json_extract_order", ["订单号: A-2048，金额: 318 元，日期: 2026-12-18。\n请只输出 JSON：{\"order\": ..., \"amount\": ..., \"date\": ...}，不要解释。"], check_order_json),
        ("math_17x23", ["17 × 23 等于多少？只输出数字。"], check_17x23),
        ("reverse_abcdef", ["把字符串 abcdef 反转后输出，只输出结果，不要解释。"], check_reverse),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--context-tokens", type=int, default=8192)
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--load-timeout", type=int, default=420)
    ap.add_argument("--request-timeout", type=int, default=600)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    tag = args.profile.stem
    out = args.out or (ROOT / "bench-fn" / f"quality-multiturn-{tag}.json")
    work = ROOT / "bench-fn" / f"quality-multiturn-{tag}"
    work.mkdir(parents=True, exist_ok=True)
    profile = json.loads(args.profile.read_text(encoding="utf-8"))
    profile["log"] = str(work / "serve.log")
    temp_profile = work / "profile.json"
    temp_profile.write_text(json.dumps(profile, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    log_path = Path(profile["log"])
    try:
        log_path.unlink()
    except FileNotFoundError:
        pass
    if not port_is_free(args.port):
        raise SystemExit(f"port {args.port} is in use")
    server_log = work / "serve.console.log"
    console = server_log.open("wb")
    server_cmd = [sys.executable, str(STRATA_PY), "serve", "--profile", str(temp_profile),
                  "--port", str(args.port)]
    proc = subprocess.Popen(server_cmd, cwd=str(ROOT), stdout=console, stderr=subprocess.STDOUT)
    console.close()
    evidence = {"profile": str(args.profile), "server_cmd": server_cmd, "port": args.port,
                "context_tokens_target": args.context_tokens, "secret": SECRET, "turns": []}
    ok = False
    try:
        deadline = time.time() + args.load_timeout
        while time.time() < deadline:
            if proc.poll() is not None:
                raise SystemExit(f"terminal serve exited early rc={proc.returncode}")
            text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
            if "session is up (engine " in text:
                break
            time.sleep(2)
        else:
            raise SystemExit("timed out waiting for session")
        messages, turns, haystack = build_messages(args.context_tokens)
        evidence["haystack_chars"] = len(haystack)
        evidence["turn_prompts"] = turns
        contents = []
        for i, user_text in enumerate(turns):
            if i > 0:
                messages.append({"role": "user", "content": user_text})
            payload = {
                "model": profile.get("model_name"),
                "messages": messages,
                "max_tokens": args.max_new,
                "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            t0 = time.time()
            status, resp = http_json(f"http://127.0.0.1:{args.port}/v1/chat/completions", payload, timeout=args.request_timeout)
            choice = resp["choices"][0]
            msg = choice.get("message") or {}
            content = (msg.get("content") or "").strip()
            contents.append(content)
            messages.append({"role": "assistant", "content": content})
            evidence["turns"].append({"i": i + 1, "status": status, "content": content,
                                       "finish_reason": choice.get("finish_reason"),
                                       "usage": resp.get("usage"), "timings": resp.get("timings"),
                                       "seconds": round(time.time() - t0, 2)})
            out.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"T{i+1} {status} {len(content)} chars: {content[:120]!r}", flush=True)
        evidence["score"] = score_turns(contents)
        # ---- expanded suite: fresh conversations, rule-scored ----
        extra_tasks = []
        ex_checks = {}
        for name, uturns, chk in extra_task_defs():
            emsgs = []
            eans = []
            eturns = []
            for ut in uturns:
                emsgs.append({"role": "user", "content": ut})
                payload = {"model": profile.get("model_name"), "messages": emsgs,
                           "max_tokens": args.max_new, "temperature": 0,
                           "chat_template_kwargs": {"enable_thinking": False}}
                t0 = time.time()
                status, resp = http_json(f"http://127.0.0.1:{args.port}/v1/chat/completions", payload, timeout=args.request_timeout)
                choice = resp["choices"][0]
                content = ((choice.get("message") or {}).get("content") or "").strip()
                eans.append(content)
                emsgs.append({"role": "assistant", "content": content})
                eturns.append({"user": ut, "status": status, "content": content,
                               "finish_reason": choice.get("finish_reason"),
                               "usage": resp.get("usage"), "timings": resp.get("timings"),
                               "seconds": round(time.time() - t0, 2)})
            okx, note = chk(eans)
            ex_checks[name] = bool(okx)
            extra_tasks.append({"name": name, "turns": eturns, "ok": bool(okx), "note": note})
            evidence["extra_tasks"] = extra_tasks
            out.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"X {name} {'ok' if okx else 'FAIL'} {eans[-1][:80]!r}", flush=True)
        evidence["score"]["checks"].update(ex_checks)
        evidence["score"]["passed"] = all(evidence["score"]["checks"].values())
        evidence["ok"] = evidence["score"]["passed"]
        ok = evidence["ok"]
    finally:
        try:
            import psutil
            procs = psutil.Process(proc.pid).children(recursive=True) + [psutil.Process(proc.pid)]
            for p in procs:
                try:
                    p.terminate()
                except Exception:
                    pass
            psutil.wait_procs(procs, timeout=15)
            for p in procs:
                try:
                    if p.is_running():
                        p.kill()
                except Exception:
                    pass
        except Exception:
            try:
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, timeout=30)
            except Exception:
                pass
        try:
            proc.wait(timeout=20)
        except Exception:
            pass
        time.sleep(1)
        try:
            import psutil
            left = [p.pid for p in psutil.process_iter(["name"]) if (p.info["name"] or "").lower() == "strata.exe"]
        except Exception:
            left = None
        evidence["leftover_strata"] = left
        out.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({"ok": ok, "out": str(out), "score": evidence.get("score"), "leftover": left}, ensure_ascii=False))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
