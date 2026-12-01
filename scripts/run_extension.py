"""Sealed extension run: evaluation of the seed-0 checkpoints on the cohort, then the pre-registered analysis.

  cd ../../toolkit && python3 -m prt heavy -- <pkg>/environment/.venv/bin/python <pkg>/scripts/run_extension.py
"""
import json
import os
import sys
import time

PKG = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(PKG, "src", "study"))

import guard  # noqa: E402
from prt.integrity import open_new, run_with_receipt  # noqa: E402

OUT = os.path.join(PKG, "results", "extension")


def main():
    guard.require_seal()
    guard.new_dir(OUT)
    os.makedirs(os.path.join(OUT, "receipts"))
    study = os.path.join(PKG, "src", "study")
    steps = [
        ("eval", [sys.executable, os.path.join(study, "eval_extension.py"), "--out_dir", os.path.join(OUT, "eval")]),
        ("analyze", [sys.executable, os.path.join(study, "analyze_extension.py"),
                     "--inputs", os.path.join(OUT, "eval", "per-episode.json.gz"), "--out", os.path.join(OUT, "analysis.json")]),
    ]
    record = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "calls": []}
    for name, cmd in steps:
        r = run_with_receipt(cmd, os.path.join(OUT, "receipts", f"{name}.json.gz"), cwd=PKG, timeout=3 * 3600)
        record["calls"].append({"name": name, "cmd": cmd, "returncode": r["returncode"], "seconds": r["seconds"]})
        print(r["stdout"][-3000:], r["stderr"][-3000:], sep="\n", flush=True)
        if r["returncode"] != 0:
            break
    record["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    with open_new(os.path.join(OUT, "run-record.json"), "x") as f:
        json.dump(record, f, indent=1)
    return 0 if all(c["returncode"] == 0 for c in record["calls"]) and len(record["calls"]) == len(steps) else 1


if __name__ == "__main__":
    sys.exit(main())
