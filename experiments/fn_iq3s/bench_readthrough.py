#!/usr/bin/env python3
"""Reproducible FN IQ3_S read-through benchmarks (upstream-anchored branch).

The two JSON profiles in this directory are the source of truth for the strong
config. Every run is rejected unless its log proves a pinned expert arena:
  cudaHostRegister PORTABLE ok; large pages (2097152 B)
and does not contain "cudaHostRegister of the whole arena FAILED".
For the 0.1.83 arm the log must not contain "RDNA2 perf preset ON" and the
child environment must carry STRATA_RDNA2_PERF=0 (the profile sets it).

Examples (from the repository root, any Python 3.10+ interpreter):
  python experiments/fn_iq3s/bench_readthrough.py pair --max-new 384
  python experiments/fn_iq3s/bench_readthrough.py matrix --arm old --repeats 2
  python experiments/fn_iq3s/bench_readthrough.py pcie --arm old --fracs 0.30,0.35,0.40
  python experiments/fn_iq3s/bench_readthrough.py flag --env STRATA_B6_MMVQ_ROWS=1 --repeats 1

Defaults point at this machine (RX 6800 XT, Windows HIP). Pass --out to
write logs somewhere else; bench-fn/ is ignored by git.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROFILES = {"old": HERE / "readthrough-0158.json", "new": HERE / "upstream0183.json"}
PROMPT = HERE / "prompt_long_code.txt"
ARENA_FAIL = "cudaHostRegister of the whole arena FAILED"
ARENA_OK = "cudaHostRegister PORTABLE ok"
LARGE_PAGES = "large pages (2097152 B)"
PRESET_ON = "RDNA2 perf preset ON"
EXPECTED_ENGINE = {"old": "0.1.58", "new": "0.1.83"}


def load_profile(arm):
    with PROFILES[arm].open(encoding="utf-8") as f:
        return json.load(f)


def set_env(env, key, value):
    for k in [k for k in env if k.upper() == key.upper()]:
        del env[k]
    env[key] = value


def make_env(profile, extra=None):
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("STRATA_")}
    env.update({str(k): str(v) for k, v in (profile.get("env") or {}).items()})
    if extra:
        env.update({str(k): str(v) for k, v in extra.items()})
    dirs = [str(Path(profile["exe"]).parent)] + [str(d) for d in profile.get("lib_dirs") or []]
    path_key = next((k for k in env if k.upper() == "PATH"), "PATH")
    old_path = env.get(path_key, "")
    env[path_key] = ";".join(dirs + ([old_path] if old_path else []))
    return env


def get_line(text, pattern):
    m = re.search(pattern, text, re.M)
    return m.group(1).strip() if m else None


def parse_record(text):
    decode = get_line(text, r"^decode\s+(.+)$")
    tok_s = None
    if decode:
        m = re.search(r"->\s*([0-9.]+)\s*tok/s", decode)
        if m:
            tok_s = float(m.group(1))
    return {
        "decode": decode,
        "tok_s": tok_s,
        "prefill": get_line(text, r"^prefill\s+(\d.*)$"),
        "spec": get_line(text, r"^speculation\s+(.+)$"),
        "adaptive": get_line(text, r"^adaptive tier\s+(.+)$"),
        "fetch": get_line(text, r"^fetch admission\s+(.+)$"),
        "engine": get_line(text, r"session is up \(engine ([^)]+)\)"),
    }


def strata_processes():
    if os.name != "nt":
        return None
    try:
        out = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq strata.exe", "/FO", "CSV", "/NH"],
            capture_output=True, text=True, timeout=20,
        ).stdout
    except Exception:
        return None
    return [line for line in out.splitlines() if "strata.exe" in line.lower()]


def run_one(arm, label, extra_args, env_extra, max_new, outdir, index, timeout, max_attempts):
    profile = load_profile(arm)
    prompt = PROMPT.read_text(encoding="utf-8").strip()
    args = [profile["exe"]] + list(profile["args"]) + [
        "--tokens", prompt, "--max-new", str(max_new), "--greedy"
    ] + list(extra_args or [])
    env = make_env(profile, env_extra)
    if arm == "new" and env.get("STRATA_RDNA2_PERF") != "0":
        raise SystemExit("refusing new arm without STRATA_RDNA2_PERF=0")
    log = outdir / f"{index:02d}-{label}-{arm}.log"
    attempts = []
    rc = None
    wall = 0.0
    valid = False
    checks = {}
    parsed = {}
    for attempt in range(1, max_attempts + 1):
        t0 = time.time()
        try:
            with log.open("wb") as f:
                p = subprocess.run(args, env=env, cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT, timeout=timeout)
            rc = p.returncode
        except subprocess.TimeoutExpired:
            rc = None
        wall = round(time.time() - t0, 1)
        text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
        arena_failed = ARENA_FAIL in text
        parsed = parse_record(text)
        checks = {
            "arena_ok": ARENA_OK in text,
            "large_pages": LARGE_PAGES in text,
            "arena_failed": arena_failed,
            "preset_on": PRESET_ON in text,
            "engine_ok": parsed["engine"] == EXPECTED_ENGINE[arm],
            "rc_ok": rc == 0,
        }
        valid = (checks["arena_ok"] and checks["large_pages"] and checks["rc_ok"]
                 and checks["engine_ok"] and not checks["arena_failed"] and not checks["preset_on"])
        attempts.append({"attempt": attempt, "rc": rc, "wall_s": wall, "valid": valid, **checks})
        if valid or attempt == max_attempts:
            break
        print(f"  INVALID attempt {attempt} for {label}/{arm}: {checks}", flush=True)
        time.sleep(4)
    rec = {
        "i": index, "arm": arm, "label": label, "rc": rc, "wall_s": wall,
        "valid": valid, "attempts": attempts, "invalid_attempts": len(attempts) - 1,
        "rdna2_perf": env.get("STRATA_RDNA2_PERF"),
        "log": str(log),
        **parsed,
    }
    if not valid:
        rec["tok_s"] = None
    left = strata_processes()
    rec["leftover_strata"] = len(left) if left is not None else None
    brief = {k: rec.get(k) for k in ("i", "label", "arm", "rc", "wall_s", "tok_s", "valid", "engine", "invalid_attempts", "leftover_strata")}
    print(json.dumps(brief, ensure_ascii=False), flush=True)
    return rec


def summarize(records):
    labels = []
    for r in records:
        if r["label"] not in labels:
            labels.append(r["label"])
    out = {}
    for lab in labels:
        vals = [r["tok_s"] for r in records if r["label"] == lab and r.get("valid") and r.get("tok_s") is not None]
        out[lab] = {"values": vals, "median": statistics.median(vals) if vals else None, "n": len(vals)}
    return out


def write_summary(outdir, command, args, records):
    summary = {
        "command": command,
        "argv": sys.argv,
        "max_new": args.max_new,
        "records": records,
        "medians": summarize(records),
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def parse_env_list(items):
    out = {}
    for item in items or []:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise SystemExit(f"--env expects KEY=VALUE, got {item!r}")
        out[key] = value
    return out


def add_common(p):
    p.add_argument("--max-new", type=int, default=384)
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--max-attempts", type=int, default=4)
    p.add_argument("--out", type=Path, default=None)


def cmd_pair(args):
    order = [x.strip() for x in args.order.split(",") if x.strip()]
    bad = [a for a in order if a not in PROFILES]
    if bad:
        raise SystemExit(f"unknown arms: {bad}; use old,new")
    outdir = args.out or ROOT / "bench-fn" / "upstream0183-pair"
    outdir.mkdir(parents=True, exist_ok=True)
    records = []
    for i, arm in enumerate(order):
        records.append(run_one(arm, arm, [], None, args.max_new, outdir, i, args.timeout, args.max_attempts))
        write_summary(outdir, "pair", args, records)
    print(json.dumps(summarize(records), indent=2, ensure_ascii=False))


def cmd_matrix(args):
    conds = {
        "a4f0": ("0", "4"), "a4f1": ("1", "4"), "a4f2": ("2", "4"),
        "a1f0": ("0", "1"), "a1f1": ("1", "1"), "a1f2": ("2", "1"),
        "a2f2": ("2", "2"),
    }
    order = list(conds) * args.repeats
    outdir = args.out or ROOT / "bench-fn" / f"readthrough-matrix-{args.arm}"
    outdir.mkdir(parents=True, exist_ok=True)
    records = []
    for i, name in enumerate(order):
        fetch, every = conds[name]
        rec = run_one(args.arm, name, ["--adapt-every", every],
                      {"STRATA_ADAPT_FETCH": fetch}, args.max_new, outdir, i, args.timeout, args.max_attempts)
        records.append(rec)
        write_summary(outdir, "matrix", args, records)
    print(json.dumps(summarize(records), indent=2, ensure_ascii=False))


def cmd_pcie(args):
    fracs = [float(x) for x in args.fracs.split(",") if x.strip()]
    outdir = args.out or ROOT / "bench-fn" / f"readthrough-pcie-{args.arm}"
    outdir.mkdir(parents=True, exist_ok=True)
    records = []
    i = 0
    for _ in range(args.repeats):
        for frac in fracs:
            name = "p%03d" % round(frac * 100)
            rec = run_one(args.arm, name, ["--pcie-frac", f"{frac:.2f}"], None,
                          args.max_new, outdir, i, args.timeout, args.max_attempts)
            records.append(rec)
            i += 1
            write_summary(outdir, "pcie", args, records)
    print(json.dumps(summarize(records), indent=2, ensure_ascii=False))


def cmd_flag(args):
    extra = parse_env_list(args.env)
    if not extra:
        raise SystemExit("flag needs at least one --env KEY=VALUE")
    outdir = args.out or ROOT / "bench-fn" / "readthrough-flag"
    outdir.mkdir(parents=True, exist_ok=True)
    seq = [("base", {}), ("flag", extra), ("flag", extra), ("base", {})] * args.repeats
    records = []
    for i, (name, envx) in enumerate(seq):
        rec = run_one("new", name, [], envx, args.max_new, outdir, i, args.timeout, args.max_attempts)
        records.append(rec)
        write_summary(outdir, "flag", args, records)
    print(json.dumps(summarize(records), indent=2, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pair", help="paired old 0.1.58 vs new 0.1.83 (preset off)")
    add_common(p)
    p.add_argument("--order", default="old,new,new,old,old,new")
    p.set_defaults(func=cmd_pair)
    p = sub.add_parser("matrix", help="STRATA_ADAPT_FETCH x --adapt-every matrix")
    add_common(p)
    p.add_argument("--arm", choices=["old", "new"], default="old")
    p.add_argument("--repeats", type=int, default=2)
    p.set_defaults(func=cmd_matrix)
    p = sub.add_parser("pcie", help="--pcie-frac sweep")
    add_common(p)
    p.add_argument("--arm", choices=["old", "new"], default="old")
    p.add_argument("--fracs", default="0.30,0.35,0.40")
    p.add_argument("--repeats", type=int, default=1)
    p.set_defaults(func=cmd_pcie)
    p = sub.add_parser("flag", help="ABBA on the new 0.1.83 arm for one or more env flags")
    add_common(p)
    p.add_argument("--env", action="append", default=[])
    p.add_argument("--repeats", type=int, default=1)
    p.set_defaults(func=cmd_flag)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
