"""Check all engine patches in temporary Git indexes. No checkout or GPU required."""
from pathlib import Path
import os
import subprocess
import tempfile

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixture import BASE, HERE, request

ROOT = HERE.parents[1]


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, env=env).strip()


with tempfile.TemporaryDirectory() as tmp:
    env = dict(os.environ, GIT_INDEX_FILE=str(Path(tmp) / "index"))
    patches = sorted(HERE.glob("R*/*.patch"))
    for patch in patches:
        git("read-tree", "fc106643c" if patch.parent.name in ("R511", "R512", "R512B", "R512C", "R512D", "R512E", "R512F", "R512G", "R512H", "R513") else BASE)
        if patch.parent.name in ("R512G", "R512H"):
            for dep in ("R512B/plan.patch", "R512D/local.patch"):
                git("apply", "--cached", str(HERE / dep))
            if patch.name in ("serial.patch", "wide.patch", "fast_serial.patch"):
                git("apply", "--cached", str(HERE / "R512G/token.patch"))
            if patch.name == "wide.patch":
                git("apply", "--cached", str(HERE / "R512G/serial.patch"))
        if patch == HERE / "R512F/width.patch":
            for dep in ("R512E/precision.patch", "R512B/plan.patch", "R512D/local.patch"):
                git("apply", "--cached", str(HERE / dep))
        git("apply", "--cached", "--check", str(patch))
    git("read-tree", BASE)
    for patch in ("R57/R57.patch", "R59/fix.patch"):
        git("apply", "--cached", str(HERE / patch))
    git("diff", "--cached", "--exit-code", "fc106643c", "--", "engine")
    for patch in ("R512E/precision.patch", "R512B/plan.patch", "R512D/local.patch"):
        git("apply", "--cached", str(HERE / patch))
    git("read-tree", "fc106643c")
    for patch in ("R511/candidate.patch", "R512/order.patch"):
        git("apply", "--cached", str(HERE / patch))
    for symbol in ("PLJ", "SHJ"):
        body = request("test", symbol)
        assert body["messages"][0]["content"][body["strata_prefix"]["chars"]:] == (
            f"Return {symbol} as a decimal integer only.")
    print(f"{len(patches)} patches checked. R5.7 + R5.9 engine matches fc106643c.")
