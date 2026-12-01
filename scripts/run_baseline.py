"""Baseline run: train the four reported models at seed 0 in parallel, then evaluations A (paper protocol) and B (paired development slice).

Run through the heavy wrapper:
  cd ../../toolkit && python3 -m prt heavy -- <pkg>/environment/.venv/bin/python <pkg>/scripts/run_baseline.py
"""
import concurrent.futures as cf
import json
import os
import platform
import sys
import time

PKG = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.abspath(os.path.join(PKG, "..", "..", "toolkit")))

from prt.integrity import open_new, run_with_receipt, sha256_file  # noqa: E402

PY = sys.executable
OUT = os.path.join(PKG, "results", "baseline-dev")
THREADS = {"intention": 6, "attention": 3, "transolver": 2, "funcattn": 2}
SEED = 0


def main():
    os.makedirs(OUT)  # fails if a previous baseline run exists
    ck, rc = os.path.join(OUT, "checkpoints"), os.path.join(OUT, "receipts")
    os.makedirs(ck)
    os.makedirs(rc)
    record = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "python": sys.version, "platform": platform.platform(),
              "uv_lock_sha256": sha256_file(os.path.join(PKG, "environment", "uv.lock")),
              "upstream_sha256": {f: sha256_file(os.path.join(PKG, "src", "upstream", f))
                                  for f in sorted(os.listdir(os.path.join(PKG, "src", "upstream")))
                                  if os.path.isfile(os.path.join(PKG, "src", "upstream", f))},
              "calls": []}
    train = os.path.join(PKG, "src", "study", "train_model.py")

    def job(name):
        cmd = [PY, train, "--model", name, "--seed", str(SEED), "--threads", str(THREADS[name]), "--out_dir", ck]
        r = run_with_receipt(cmd, os.path.join(rc, f"train-{name}.json.gz"), cwd=PKG, timeout=4 * 3600)
        return {"cmd": cmd, "returncode": r["returncode"], "seconds": r["seconds"], "timed_out": r["timed_out"]}

    with cf.ThreadPoolExecutor(max_workers=len(THREADS)) as pool:
        record["calls"] += list(pool.map(job, ["intention", "attention", "transolver", "funcattn"]))

    ev = os.path.join(PKG, "src", "study", "eval_baseline.py")
    if all(c["returncode"] == 0 for c in record["calls"]):
        for mode in ("paper", "paired"):
            out = os.path.join(OUT, f"eval-{mode}.json")
            cmd = [PY, ev, "--mode", mode, "--ckpt_dir", ck, "--seed", str(SEED), "--out", out]
            r = run_with_receipt(cmd, os.path.join(rc, f"eval-{mode}.json.gz"), cwd=PKG, timeout=3600)
            record["calls"].append({"cmd": cmd, "returncode": r["returncode"], "seconds": r["seconds"], "timed_out": r["timed_out"]})
    record["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    with open_new(os.path.join(OUT, "run-record.json"), "x") as f:
        json.dump(record, f, indent=1)
    print(json.dumps(record["calls"], indent=1))
    return 0 if all(c["returncode"] == 0 for c in record["calls"]) else 1


if __name__ == "__main__":
    sys.exit(main())
