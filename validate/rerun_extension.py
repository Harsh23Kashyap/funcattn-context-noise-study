#!/usr/bin/env python3
"""Clean rerun of extension run 1 into results/rerun-1/ (PROTOCOL.md, Rerun tolerance).

The sealed evaluation and analysis scripts are called as subprocesses with the fresh environment in
rerun-env/.venv (built with uv sync --frozen and UV_NO_CACHE=1), a cleared process environment, no bytecode
reads or writes, and a new output directory. Nothing from src/ is imported here.

  cd ../../toolkit && python3 -m prt heavy -- python3 <pkg>/validate/rerun_extension.py
"""
import json
import os
import sys
import time

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(PKG, "..", "..", "toolkit")))

from prt.integrity import check_seal, open_new, run_with_receipt  # noqa: E402

OUT = os.path.join(PKG, "results", "rerun-1")
PY = os.path.join(PKG, "rerun-env", ".venv", "bin", "python")


def main():
    changed = check_seal(PKG)
    if changed:
        sys.exit("seal broken, refusing to rerun: " + "; ".join(changed))
    os.makedirs(OUT)  # fails if the directory exists, so a first rerun is never overwritten
    os.makedirs(os.path.join(OUT, "receipts"))
    empty_prefix = os.path.join(OUT, "empty-pycache-prefix")
    os.makedirs(empty_prefix)
    env = {"HOME": os.environ.get("HOME", "/tmp"), "PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1",
           "PYTHONPYCACHEPREFIX": empty_prefix, "PYTHONNOUSERSITE": "1"}
    study = os.path.join(PKG, "src", "study")
    steps = [
        ("eval", [PY, "-B", os.path.join(study, "eval_extension.py"), "--out_dir", os.path.join(OUT, "eval")]),
        ("analyze", [PY, "-B", os.path.join(study, "analyze_extension.py"),
                     "--inputs", os.path.join(OUT, "eval", "per-episode.json.gz"), "--out", os.path.join(OUT, "analysis.json")]),
    ]
    record = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "environment": env, "python": PY, "calls": []}
    for name, cmd in steps:
        r = run_with_receipt(cmd, os.path.join(OUT, "receipts", f"{name}.json.gz"), cwd=PKG, timeout=3 * 3600, env=env)
        record["calls"].append({"name": name, "cmd": cmd, "returncode": r["returncode"], "seconds": r["seconds"],
                                "stderr_tail": r["stderr"][-500:]})
        print(name, r["returncode"], r["seconds"], r["stdout"][-500:], r["stderr"][-1500:], sep="\n", flush=True)
        if r["returncode"] != 0:
            break
    record["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    with open_new(os.path.join(OUT, "run-record.json"), "x") as f:
        json.dump(record, f, indent=1)
    os.rmdir(empty_prefix)
    return 0 if len(record["calls"]) == len(steps) and all(c["returncode"] == 0 for c in record["calls"]) else 1


if __name__ == "__main__":
    sys.exit(main())
