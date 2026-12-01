#!/usr/bin/env python3
"""Compare the clean rerun (results/rerun-1/) with extension run 1 by PROTOCOL.md, Rerun tolerance, and write
results/rerun.json. Gated: every cell mean MSE and every cell R within 1e-4 in log10, the same primary category and
mechanism verdict, identical cohort and checkpoint hashes. Everything else is reported as a diagnostic.

  python3 validate/compare_rerun.py --out results/rerun.json     (or --dry to print without writing)
"""
import argparse
import gzip
import hashlib
import json
import math
import os

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG10_TOL = 1e-4
META_EXACT = ["train_seed", "methods", "sigmas", "K_grid", "episodes", "jacobian_episodes", "M", "cohort_base_seed",
              "threads", "torch", "episode_sha256", "checkpoints"]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(run):
    base = os.path.join(PKG, "results", run)
    with gzip.open(os.path.join(base, "eval", "per-episode.json.gz"), "rt") as f:
        raw = json.load(f)
    with open(os.path.join(base, "analysis.json")) as f:
        analysis = json.load(f)
    return raw, analysis


def lgap(a, b):
    if a == b:
        return 0.0
    if a <= 0 or b <= 0:
        return math.inf
    return abs(math.log10(a / b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", default="extension")
    ap.add_argument("--rerun", default="rerun-1")
    ap.add_argument("--out")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    raw0, an0 = load(a.first)
    raw1, an1 = load(a.rerun)
    diffs, compared = [], []

    for key in META_EXACT:
        compared.append(f"eval/meta.json:{key}")
        if raw0["meta"].get(key) != raw1["meta"].get(key):
            diffs.append({"field": f"eval/meta.json:{key}", "first": raw0["meta"].get(key), "rerun": raw1["meta"].get(key)})

    worst_mean, worst_r = 0.0, 0.0
    for cell, c0 in an0["cells"].items():
        c1 = an1["cells"][cell]
        for m, v0 in c0["mean_mse"].items():
            g = lgap(v0, c1["mean_mse"][m])
            worst_mean = max(worst_mean, g)
            if g > LOG10_TOL:
                diffs.append({"field": f"analysis.json:cells.{cell}.mean_mse.{m}", "first": v0, "rerun": c1["mean_mse"][m], "log10_gap": g})
        g = lgap(c0["ratio"]["ratio"], c1["ratio"]["ratio"])
        worst_r = max(worst_r, g)
        if g > LOG10_TOL:
            diffs.append({"field": f"analysis.json:cells.{cell}.ratio.ratio", "first": c0["ratio"]["ratio"], "rerun": c1["ratio"]["ratio"], "log10_gap": g})
    compared += ["analysis.json:cells.*.mean_mse (100 values)", "analysis.json:cells.*.ratio.ratio (20 values)"]

    for field in ("ratio", "category", "outcome"):
        compared.append(f"analysis.json:primary.{field}")
        v0, v1 = an0["primary"][field], an1["primary"][field]
        bad = lgap(v0, v1) > LOG10_TOL if field == "ratio" else v0 != v1
        if bad:
            diffs.append({"field": f"analysis.json:primary.{field}", "first": v0, "rerun": v1})
    compared.append("analysis.json:mechanism.verdict")
    if an0["mechanism"]["verdict"] != an1["mechanism"]["verdict"]:
        diffs.append({"field": "analysis.json:mechanism.verdict", "first": an0["mechanism"]["verdict"], "rerun": an1["mechanism"]["verdict"]})

    n_values = n_identical = 0
    worst_episode = 0.0
    for K, byK in raw0["mse"].items():
        for s, cell in byK.items():
            for m, v0 in cell.items():
                v1 = raw1["mse"][K][s][m]
                n_values += len(v0)
                n_identical += sum(x == y for x, y in zip(v0, v1))
                worst_episode = max(worst_episode, max(abs(x - y) / max(abs(x), abs(y), 1e-300) for x, y in zip(v0, v1)))
    jac_identical = all(raw0["jacobian_gain"][K][m] == raw1["jacobian_gain"][K][m] for K in raw0["jacobian_gain"] for m in raw0["jacobian_gain"][K])
    ci_gap = max(max(lgap(c["ratio"]["ci95"][0], an1["cells"][k]["ratio"]["ci95"][0]), lgap(c["ratio"]["ci95"][1], an1["cells"][k]["ratio"]["ci95"][1]))
                 for k, c in an0["cells"].items())
    lin_gap = max(abs(raw0["meta"]["linearity_error"][K][m] - raw1["meta"]["linearity_error"][K][m])
                  for K in raw0["meta"]["linearity_error"] for m in raw0["meta"]["linearity_error"][K])
    slopes = {m: [an0["noise_gain"][m]["loglog_slope"], an1["noise_gain"][m]["loglog_slope"]] for m in an0["noise_gain"] if "loglog_slope" in an0["noise_gain"][m]}

    with open(os.path.join(PKG, "results", a.rerun, "run-record.json")) as f:
        run = json.load(f)
    rec = {
        "label": "clean rerun",
        "environment": ("fresh venv rerun-env/.venv built by uv sync --frozen from environment/uv.lock with UV_NO_CACHE=1 and --no-cache "
                        "(no shared wheel cache); subprocess environment cleared to HOME, PATH=/usr/bin:/bin, PYTHONDONTWRITEBYTECODE=1, "
                        "PYTHONNOUSERSITE=1 and an empty PYTHONPYCACHEPREFIX, so no existing __pycache__ was read; python -B; "
                        "new output directory results/rerun-1/; same sealed scripts, checkpoints and seeds; 8 torch threads set by the script"),
        "environment_build": {
            "command": "cd rerun-env && env -i HOME=$HOME PATH=/usr/bin:/bin:/opt/homebrew/bin UV_NO_CACHE=1 PYTHONDONTWRITEBYTECODE=1 uv sync --frozen --no-cache --python /opt/homebrew/opt/python@3.11/bin/python3.11",
            "log": "rerun-env/sync.log",
            "started": open(os.path.join(PKG, "rerun-env", "sync-started.txt")).read().strip(),
            "finished": open(os.path.join(PKG, "rerun-env", "sync-finished.txt")).read().strip(),
            "lockfile_sha256": {p: sha256_file(os.path.join(PKG, p)) for p in ("environment/uv.lock", "rerun-env/uv.lock")},
        },
        "commands": [" ".join(c["cmd"]) for c in run["calls"]],
        "runner": "from the package folder: cd ../../toolkit && PYTHONDONTWRITEBYTECODE=1 python3 -m prt heavy -- python3 -B ../projects/study-004/validate/rerun_extension.py",
        "run": {"started": run["started"], "finished": run["finished"], "calls": [{k: c[k] for k in ("name", "returncode", "seconds")} for c in run["calls"]]},
        "compared": compared,
        "excluded_fields": ["timings (meta.seconds, progress.jsonl seconds, run-record times, receipts)",
                            "receipt contents (paths, stdout, timings)", "linearity_error (float64 rounding level; reported below as a diagnostic)"],
        "tolerances": {"cell mean MSE": f"|log10 ratio| <= {LOG10_TOL}", "R (every cell and primary)": f"|log10 ratio| <= {LOG10_TOL}",
                       "primary category, outcome, mechanism verdict": "equal", "eval/meta.json cohort, checkpoint and grid fields": "equal"},
        "matched": not diffs,
        "differences": diffs,
        "diagnostics": {
            "worst_cell_mean_log10_gap": worst_mean, "worst_cell_R_log10_gap": worst_r, "worst_ci_bound_log10_gap": ci_gap,
            "per_episode_values_bit_identical": f"{n_identical} of {n_values}", "worst_per_episode_relative_difference": worst_episode,
            "jacobian_gains_bit_identical": jac_identical, "worst_linearity_error_abs_difference": lin_gap, "loglog_slopes_first_rerun": slopes,
            "primary_first": an0["primary"], "primary_rerun": an1["primary"],
            "mechanism_first": an0["mechanism"]["verdict"], "mechanism_rerun": an1["mechanism"]["verdict"],
        },
        "inputs": {p: sha256_file(os.path.join(PKG, p)) for p in (
            f"results/{a.first}/eval/per-episode.json.gz", f"results/{a.first}/analysis.json",
            f"results/{a.rerun}/eval/per-episode.json.gz", f"results/{a.rerun}/analysis.json", f"results/{a.rerun}/run-record.json")},
    }
    if a.dry or not a.out:
        print(json.dumps({k: rec[k] for k in ("matched", "differences", "diagnostics")}, indent=1)[:4000])
        return 0
    with open(os.path.join(PKG, a.out), "x") as f:
        json.dump(rec, f, indent=1)
        f.write("\n")
    print("matched", rec["matched"], "differences", len(diffs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
