"""Compare every field in dist/data.json and dist/cases-<K>.json back to claims.json and results/. Exit 1 on any difference."""
import gzip
import hashlib
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, "..", ".."))
DIST = os.path.join(HERE, "..", "dist")
EXT = os.path.join(PKG, "results", "extension")
SIGMAS = ["0.0", "0.01", "0.03", "0.1", "0.3"]


def close(a, b, rel=5.1e-4):
    return math.isclose(a, b, rel_tol=rel, abs_tol=1e-300)


def main():
    problems = []
    data = json.load(open(os.path.join(DIST, "data.json")))
    claims = {c["id"]: c for c in json.load(open(os.path.join(PKG, "claims.json")))["claims"]}
    raw = json.load(gzip.open(os.path.join(EXT, "eval", "per-episode.json.gz")))
    analysis = json.load(open(os.path.join(EXT, "analysis.json")))
    cohort = json.load(open(os.path.join(HERE, "cohort-extract.json")))

    body = {k: v for k, v in data.items() if k != "data_sha256"}
    if hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest() != data["data_sha256"]:
        problems.append("data_sha256 does not match the file")
    if {c["id"] for c in data["claims"]} != set(claims):
        problems.append("claim ids differ from claims.json")
    for c in data["claims"]:
        src = claims.get(c["id"])
        if src and any(src[k] != c[k] for k in ("text", "label", "display_values")):
            problems.append(f"claim {c['id']} differs from claims.json")

    saved = data["saved"]
    k, t = str(saved["K"]), saved["task"]
    for m, shown in saved["mse_display"].items():
        for i, s in enumerate(SIGMAS):
            if not close(raw["mse"][k][s][m][t], float(shown[i]), 5.1e-3) or shown[i] not in claims["C23"]["display_values"]:
                problems.append(f"saved {m} noise {s}: {shown[i]} not backed by the raw file and C23")
    if saved["x"] != cohort["saved"]["x"] or saved["z"] != cohort["saved"]["z"] or saved["y_clean"] != cohort["saved"]["y_clean"]:
        problems.append("saved task geometry differs from cohort-extract.json")

    for m, vals in data["chart"]["mean_mse"].items():
        for i, s in enumerate(SIGMAS):
            if vals[i] != analysis["cells"][f"K=20 sigma={s}"]["mean_mse"][m]:
                problems.append(f"chart {m} noise {s} differs from analysis.json")
            if data["chart"]["mean_display"][m][i] not in claims["C26"]["display_values"]:
                problems.append(f"chart label {data['chart']['mean_display'][m][i]} not in C26")
    for b in data["chart"]["brackets"]:
        if b["label"] not in claims[b["claim"]]["display_values"]:
            problems.append(f"bracket {b['label']} not in {b['claim']}")

    for cell in data["cells"]:
        src = analysis["cells"][f"K={cell['K']} sigma={'0.0' if cell['sigma'] == 0 else cell['sigma']}"]
        if cell["ratio"] != src["ratio"]["ratio"] or cell["ci95"] != src["ratio"]["ci95"]:
            problems.append(f"cell K={cell['K']} sigma={cell['sigma']} differs from analysis.json")
        if any(v not in claims["C25"]["display_values"] for v in cell["display"]):
            problems.append(f"cell K={cell['K']} sigma={cell['sigma']} label not in C25")

    checked = 0
    for K, rec in data["cases"].items():
        path = os.path.join(DIST, rec["file"])
        if hashlib.sha256(open(path, "rb").read()).hexdigest() != rec["sha256"]:
            problems.append(f"{rec['file']} sha256 differs from data.json")
            continue
        cases = json.load(open(path))
        if cases["amplitude"] != cohort["K"][K]["amplitude"] or cases["phase"] != cohort["K"][K]["phase"]:
            problems.append(f"{rec['file']} amplitude or phase differs from cohort-extract.json")
        for m, rows in cases["mse"].items():
            for task, row in enumerate(rows):
                for i, s in enumerate(SIGMAS):
                    checked += 1
                    if not close(raw["mse"][K][s][m][task], row[i]):
                        problems.append(f"{rec['file']} {m} task {task} noise {s} differs from the per-episode file")
    for p in problems[:20]:
        print("FAIL", p)
    print(f"compared {checked} per-task values")
    print("projection check", "FAIL" if problems else "PASS")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
