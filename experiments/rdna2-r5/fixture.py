"""Reconstruct the two historical R5.10 requests without storing prompt text."""
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "R54"))
from prefix import shared_text

BASE = "971d8d0a10337d289a6655684ccba2101c069860"


def request(model, symbol):
    if symbol not in ("PLJ", "SHJ"):
        raise ValueError(symbol)
    kernel = subprocess.check_output(
        ["git", "show", BASE + ":engine/src/kernels/cuda/rdna_prog2.cuh"], cwd=HERE
    ).decode("utf8").replace("\r\n", "\n")
    stable = "Run 1. Reference artifact. Ticket: oak-8101.\n" + kernel + "\nEnd of source.\n"
    messages = [{"role": "user", "content": stable + f"Return {symbol} as a decimal integer only."}]
    return dict(model=model, messages=messages, max_tokens=128, temperature=0,
                reasoning_effort="none", **shared_text(messages, 0, stable))


if __name__ == "__main__":
    model, symbol = sys.argv[1:]
    print(json.dumps(request(model, symbol)))
