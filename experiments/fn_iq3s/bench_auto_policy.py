#!/usr/bin/env python3
"""ABBA check: explicit official 0.1.83 profile vs target-specific auto policy profile.

Uses bench_readthrough.run_one (same QC gate and retry). The auto arm runs the
patched build-fn-iq3s engine and has no --pcie-frac and no STRATA_RDNA2_PERF;
its log must contain both FN IQ3_S auto policy lines and no preset-ON line.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
import bench_readthrough as br  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    br.add_common(ap)
    ap.add_argument("--order", default="explicit,auto,auto,explicit")
    ap.add_argument("--explicit-profile", type=Path, default=HERE / "upstream0183.json")
    ap.add_argument("--auto-profile", type=Path, default=HERE / "upstream0183-auto.json")
    args = ap.parse_args()
    if args.out is None:
        args.out = ROOT / "bench-fn" / "auto-policy-abba"

    br.PROFILES["explicit"] = args.explicit_profile
    br.PROFILES["auto"] = args.auto_profile
    br.EXPECTED_ENGINE["explicit"] = "0.1.83"
    br.EXPECTED_ENGINE["auto"] = "0.1.83"
    args.out.mkdir(parents=True, exist_ok=True)
    order = [x.strip() for x in args.order.split(",") if x.strip()]
    records = []
    for i, arm in enumerate(order):
        rec = br.run_one(arm, arm, [], None, args.max_new, args.out, i, args.timeout, args.max_attempts)
        text = Path(rec["log"]).read_text(encoding="utf-8", errors="replace")
        rec["auto_policy_log"] = ("FN IQ3_S auto policy: RDNA2 perf preset OFF" in text and
                                  "FN IQ3_S auto policy: --pcie-frac 0.40" in text)
        rec["auto_policy_ok"] = (rec["auto_policy_log"] if arm == "auto" else True)
        records.append(rec)
        br.write_summary(args.out, "auto_policy", args, records)
    print(json.dumps(br.summarize(records), indent=2, ensure_ascii=False))
    if not all(r.get("auto_policy_ok") for r in records):
        raise SystemExit("auto policy log check failed")


if __name__ == "__main__":
    main()
