#!/usr/bin/env python3
r"""Isolated Terminal serve smoke for the upstream 0.1.83 IQ3_S profile.

Run with the installed Control 0.1.58 Python interpreter (it has the server
dependencies and can import the source checkout terminal):
  C:\Users\weile\AppData\Local\Strata\components\control\0.1.58\python\python.exe \
    experiments/fn_iq3s/smoke_serve.py

It starts terminal/strata.py serve on a private port with upstream0183.json,
waits for the session, reads the engine child environment with psutil (to
prove STRATA_RDNA2_PERF=0 reached the engine), sends one short chat request,
checks the required log lines, stops the server tree and reports any leftover
strata.exe. All evidence goes to bench-fn/serve-smoke-0183.json (ignored).
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_PROFILE = HERE / "upstream0183.json"
STRATA_PY = ROOT / "terminal" / "strata.py"


def http_json(url, payload=None, timeout=30):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--out", type=Path, default=ROOT / "bench-fn" / "serve-smoke-0183.json")
    ap.add_argument("--ready-file", type=Path, default=ROOT / "bench-fn" / "serve-ready-0183.json")
    ap.add_argument("--server-log", type=Path, default=ROOT / "bench-fn" / "serve-smoke-0183.console.log")
    ap.add_argument("--load-timeout", type=int, default=420)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--prompt", default="请只回复两个字：正常")
    args = ap.parse_args()

    profile = json.loads(args.profile.read_text(encoding="utf-8"))
    log_path = Path(profile["log"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for p in (args.ready_file, args.server_log, args.out, log_path):
        try:
            p.unlink()
        except FileNotFoundError:
            pass
    if not port_is_free(args.port):
        raise SystemExit(f"port {args.port} is already in use")

    server_cmd = [sys.executable, str(STRATA_PY), "serve", "--profile", str(args.profile),
                  "--port", str(args.port), "--ready-file", str(args.ready_file)]
    console = args.server_log.open("wb")
    proc = subprocess.Popen(server_cmd, cwd=str(ROOT), stdout=console, stderr=subprocess.STDOUT)
    console.close()

    evidence = {
        "server_cmd": server_cmd,
        "server_pid": proc.pid,
        "profile": str(args.profile),
        "log": str(log_path),
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    ok = False
    try:
        deadline = time.time() + args.load_timeout
        health = None
        while time.time() < deadline:
            if proc.poll() is not None:
                raise SystemExit(f"terminal serve exited early rc={proc.returncode}; see {args.server_log}")
            text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
            if "session is up (engine 0.1.83)" in text:
                break
            if args.ready_file.exists():
                try:
                    _, health = http_json(f"http://127.0.0.1:{args.port}/health", timeout=10)
                except Exception:
                    pass
            time.sleep(2)
        else:
            raise SystemExit("timed out waiting for the 0.1.83 session")

        import psutil

        engine = None
        for child in psutil.Process(proc.pid).children(recursive=True):
            try:
                if child.name().lower() == "strata.exe":
                    engine = child
                    break
            except psutil.Error:
                pass
        if engine is None:
            raise SystemExit("no strata.exe child found")
        env = engine.environ()
        env_subset = {k: v for k, v in env.items() if k.upper().startswith("STRATA_")}
        evidence["engine_pid"] = engine.pid
        evidence["engine_cmdline"] = engine.cmdline()
        evidence["engine_env_subset"] = dict(sorted(env_subset.items()))
        evidence["engine_create_time"] = engine.create_time()

        _, health = http_json(f"http://127.0.0.1:{args.port}/health")
        _, models = http_json(f"http://127.0.0.1:{args.port}/v1/models")
        evidence["health"] = health
        evidence["models"] = models

        payload = {
            "model": profile.get("model_name"),
            "messages": [{"role": "user", "content": args.prompt}],
            "max_tokens": args.max_new,
            "temperature": 0,
            "stream": False,
        }
        t0 = time.time()
        status, response = http_json(f"http://127.0.0.1:{args.port}/v1/chat/completions", payload, timeout=180)
        evidence["request"] = payload
        evidence["response_status"] = status
        evidence["response_seconds"] = round(time.time() - t0, 2)
        evidence["response"] = response
        if isinstance(response, dict) and response.get("choices"):
            msg = response["choices"][0].get("message") or {}
            evidence["response_content"] = msg.get("content")
            evidence["finish_reason"] = response["choices"][0].get("finish_reason")
        time.sleep(2)
        text = log_path.read_text(encoding="utf-8", errors="replace")
        engine_started = next((l for l in text.splitlines() if "engine started:" in l), None)
        auto_requested = env_subset.get("STRATA_FN_IQ3S_AUTO") == "1"
        auto_preset_log = "FN IQ3_S auto policy: RDNA2 perf preset OFF" in text
        auto_pcie_log = "FN IQ3_S auto policy: --pcie-frac 0.40" in text
        evidence["auto_requested"] = auto_requested
        evidence["auto_preset_log"] = auto_preset_log
        evidence["auto_pcie_log"] = auto_pcie_log
        checks = {
            "engine_started_line": engine_started,
            "argv_adapt_every_1": "--adapt-every 1" in (engine_started or ""),
            "argv_pcie_frac_040": ("--pcie-frac 0.40" in (engine_started or "")) or (auto_requested and auto_pcie_log),
            "env_rdna2_perf_0": env_subset.get("STRATA_RDNA2_PERF") == "0" or (auto_requested and env_subset.get("STRATA_RDNA2_PERF") in (None, "") and auto_preset_log),
            "env_adapt_fetch_1": env_subset.get("STRATA_ADAPT_FETCH") == "1",
            "no_rdna2_preset_on": "RDNA2 perf preset ON" not in text,
            "arena_portable_ok": "cudaHostRegister PORTABLE ok" in text,
            "large_pages_2097152": "large pages (2097152 B)" in text,
            "no_arena_failed": "cudaHostRegister of the whole arena FAILED" not in text,
            "engine_0183": "session is up (engine 0.1.83)" in text,
            "http_200": status == 200,
            "content_nonempty": bool(evidence.get("response_content")),
            "auto_policy_if_requested": (not auto_requested) or (auto_preset_log and auto_pcie_log),
        }
        evidence["checks"] = checks
        evidence["ok"] = all(v for k, v in checks.items() if isinstance(v, bool))
        ok = evidence["ok"]
    finally:
        # Stop the terminal and its engine tree, then verify nothing of ours remains.
        try:
            import psutil
            procs = psutil.Process(proc.pid).children(recursive=True) + [psutil.Process(proc.pid)]
            for p in procs:
                try:
                    p.terminate()
                except psutil.Error:
                    pass
            psutil.wait_procs(procs, timeout=15)
            for p in procs:
                try:
                    if p.is_running():
                        p.kill()
                except psutil.Error:
                    pass
        except Exception as exc:
            evidence["stop_error"] = repr(exc)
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
            left = [{"pid": p.pid, "name": p.info["name"], "cmdline": (p.info.get("cmdline") or [])[:3]}
                    for p in psutil.process_iter(["name", "cmdline"]) if (p.info["name"] or "").lower() == "strata.exe"]
        except Exception:
            left = None
        evidence["leftover_strata"] = left
        evidence["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        args.out.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({"ok": ok, "out": str(args.out), "checks": evidence.get("checks"), "leftover": left}, indent=2, ensure_ascii=False))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
