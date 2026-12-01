"""Secondary measure S6: retrain FuncAttn and Intention at seeds 1 and 2 with the authors' recipe, then evaluate them on
the cohort at noise levels 0 and 0.1 and run the same analysis.

  cd ../../toolkit && python3 -m prt heavy -- <pkg>/environment/.venv/bin/python <pkg>/scripts/run_seed_replication.py
"""
import concurrent.futures as cf
import json
import os
import sys
import time

PKG = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(PKG, "src", "study"))

import cohort  # noqa: E402
import guard  # noqa: E402
from prt.integrity import open_new, run_with_receipt  # noqa: E402

OUT = os.path.join(PKG, "results", "seed-replication")
THREADS = {"intention": 5, "funcattn": 2}


def main():
    guard.require_seal()
    guard.new_dir(OUT)
    ck, rc = os.path.join(OUT, "checkpoints"), os.path.join(OUT, "receipts")
    os.makedirs(ck)
    os.makedirs(rc)
    study = os.path.join(PKG, "src", "study")
    record = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "calls": []}

    def train(job):
        name, seed = job
        cmd = [sys.executable, os.path.join(study, "train_model.py"), "--model", name, "--seed", str(seed),
               "--threads", str(THREADS[name]), "--out_dir", ck]
        r = run_with_receipt(cmd, os.path.join(rc, f"train-{name}-seed{seed}.json.gz"), cwd=PKG, timeout=4 * 3600)
        return {"name": f"train {name} seed {seed}", "cmd": cmd, "returncode": r["returncode"], "seconds": r["seconds"]}

    jobs = [(n, s) for s in cohort.REPLICATION_SEEDS for n in ("intention", "funcattn")]
    with cf.ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        record["calls"] += list(pool.map(train, jobs))

    if all(c["returncode"] == 0 for c in record["calls"]):
        for seed in cohort.REPLICATION_SEEDS:
            ev = os.path.join(OUT, f"eval-seed{seed}")
            for name, cmd in (
                ("eval", [sys.executable, os.path.join(study, "eval_extension.py"), "--ckpt_dir", ck, "--seed", str(seed),
                          "--methods", "Intention", "FuncAttn", "--sigmas", "0.0", "0.1", "--out_dir", ev]),
                ("analyze", [sys.executable, os.path.join(study, "analyze_extension.py"),
                             "--inputs", os.path.join(ev, "per-episode.json.gz"), "--out", os.path.join(OUT, f"analysis-seed{seed}.json")]),
            ):
                r = run_with_receipt(cmd, os.path.join(rc, f"{name}-seed{seed}.json.gz"), cwd=PKG, timeout=3600)
                record["calls"].append({"name": f"{name} seed {seed}", "cmd": cmd, "returncode": r["returncode"], "seconds": r["seconds"]})
    record["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    with open_new(os.path.join(OUT, "run-record.json"), "x") as f:
        json.dump(record, f, indent=1)
    print(json.dumps(record["calls"], indent=1))
    return 0 if all(c["returncode"] == 0 for c in record["calls"]) else 1


if __name__ == "__main__":
    sys.exit(main())
