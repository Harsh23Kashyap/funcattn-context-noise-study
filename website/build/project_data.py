"""Write public/data.json and public/cases-<K>.json from validated results only.

Fails if a validation did not pass, an input hash changed, the rerun did not match, or the regenerated cohort's sha256
differs from the run's record. Numbers the page prints come from claims.json; the per-task values in the case files come
from the run of record's per-episode file (claim C24).
"""
import gzip
import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, "..", ".."))
PUBLIC = os.path.join(HERE, "..", "public")
EXT = os.path.join(PKG, "results", "extension")
PER_EPISODE = "results/extension/eval/per-episode.json.gz"
METHODS = ["FuncAttn", "Intention", "Attention", "Transolver", "FamilyOLS"]
SIGMAS = ["0.0", "0.01", "0.03", "0.1", "0.3"]
KS = ["5", "10", "20", "40"]


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def sig4(v):
    return float(f"{v:.4g}")


def manifest_digest(rel):
    for line in open(os.path.join(EXT, "MANIFEST.sha256")):
        digest, name = line.split(maxsplit=1)
        if os.path.normpath(os.path.join("results/extension", name.strip())) == os.path.normpath(rel):
            return digest
    raise AssertionError(f"{rel} not in MANIFEST.sha256")


def checked_inputs():
    names = [f for f in os.listdir(os.path.join(PKG, "results")) if f.endswith("-validation.json")]
    assert names, "no validation results"
    for name in names:
        rec = json.load(open(os.path.join(PKG, "results", name)))
        assert rec["passed"] is True, f"{name} did not pass"
        for rel, digest in rec["inputs"].items():
            assert sha256(os.path.join(PKG, rel)) == digest, f"{rel} changed after {name}"
    assert json.load(open(os.path.join(PKG, "results", "rerun.json")))["matched"] is True, "rerun did not match"
    digest = sha256(os.path.join(PKG, PER_EPISODE))
    assert digest == manifest_digest(PER_EPISODE), "per-episode file differs from MANIFEST.sha256"
    meta = json.load(open(os.path.join(EXT, "eval", "meta.json")))
    cohort = json.load(open(os.path.join(HERE, "cohort-extract.json")))
    for K in KS:
        assert cohort["K"][K]["sha256"] == meta["episode_sha256"][K], f"cohort K = {K} differs from meta.json"
    return digest, cohort


def claim_map():
    return {c["id"]: c for c in json.load(open(os.path.join(PKG, "claims.json")))["claims"]}


def build():
    pe_digest, cohort = checked_inputs()
    raw = json.load(gzip.open(os.path.join(PKG, PER_EPISODE)))
    analysis = json.load(open(os.path.join(EXT, "analysis.json")))
    claims = claim_map()

    os.makedirs(PUBLIC, exist_ok=True)
    cases = {}
    for K in KS:
        body = {"schema": 1, "K": int(K), "tasks": cohort["tasks_per_K"], "methods": METHODS, "sigmas": [float(s) for s in SIGMAS],
                "source": PER_EPISODE, "source_sha256": pe_digest,
                "amplitude": cohort["K"][K]["amplitude"], "phase": cohort["K"][K]["phase"],
                "mse": {m: [[sig4(raw["mse"][K][s][m][t]) for s in SIGMAS] for t in range(cohort["tasks_per_K"])] for m in METHODS}}
        name = f"cases-{K}.json"
        with open(os.path.join(PUBLIC, name), "w") as f:
            json.dump(body, f, separators=(",", ":"))
        cases[K] = {"file": name, "sha256": sha256(os.path.join(PUBLIC, name))}

    saved = cohort["saved"]
    k, t = str(saved["K"]), saved["task"]
    c23 = claims["C23"]["display_values"]
    saved_out = {"K": saved["K"], "task": t, "amplitude": cohort["K"][k]["amplitude"][t], "phase": cohort["K"][k]["phase"][t],
                 "x": saved["x"], "y_clean": saved["y_clean"], "z": saved["z"],
                 "curve_label": f"{c23[3]} sin(x - {c23[4]})",
                 "mse_display": {"FuncAttn": c23[10:15], "Intention": c23[15:20]},
                 "mse": {m: [raw["mse"][k][s][m][t] for s in SIGMAS] for m in ("FuncAttn", "Intention")}}

    c26 = claims["C26"]["display_values"]
    chart = {"K": 20, "mean_mse": {m: [analysis["cells"][f"K=20 sigma={s}"]["mean_mse"][m] for s in SIGMAS] for m in ("FuncAttn", "Intention")},
             "mean_display": {"FuncAttn": c26[7:12], "Intention": c26[12:17]},
             "brackets": [{"sigma": 0.0, "claim": "C3", "label": claims["C3"]["display_values"][1]},
                          {"sigma": 0.1, "claim": "C1", "label": claims["C1"]["display_values"][2]},
                          {"sigma": 0.3, "claim": "C7", "label": claims["C7"]["display_values"][2]}]}

    c25 = claims["C25"]["display_values"][2:]
    cells = []
    for i, (K, s) in enumerate((K, s) for K in KS for s in SIGMAS):
        cell = analysis["cells"][f"K={K} sigma={s}"]
        r = cell["ratio"]
        cells.append({"K": int(K), "sigma": float(s), "ratio": r["ratio"], "ci95": r["ci95"],
                      "category": "tie" if r["category"].startswith("tie") else "persists",
                      "display": c25[i * 5 + 2:i * 5 + 5], "mean_mse": {m: cell["mean_mse"][m] for m in METHODS}})

    data = {"schema": 1, "package_version": "1.0.0",
            "claims": [{k2: c[k2] for k2 in ("id", "text", "label", "display_values")} for c in claims.values()],
            "methods": METHODS, "sigmas": [float(s) for s in SIGMAS], "K_grid": [int(K) for K in KS],
            "run_of_record": "results/extension/", "per_episode_sha256": pe_digest,
            "cases": cases, "saved": saved_out, "chart": chart, "cells": cells}
    body = json.dumps(data, sort_keys=True)
    data["data_sha256"] = hashlib.sha256(body.encode()).hexdigest()
    with open(os.path.join(PUBLIC, "data.json"), "w") as f:
        json.dump(data, f, indent=1)
    print("wrote public/data.json and", len(cases), "case files; data_sha256", data["data_sha256"][:12])


if __name__ == "__main__":
    build()
