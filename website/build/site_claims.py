"""Add the site's claims C23 to C26 to claims.json from the raw files, and their rows to CLAIMS.md.

C23 is the saved example: task 0 at K = 20, picked by position and not by outcome. C24 describes the case bench data.
C25 is the ratio in all 20 cells and C26 the K = 20 cell means drawn in the closing-gap chart.
Running it again rewrites the same four claims, so it is safe to repeat.
"""
import gzip
import json
import os
import re

PKG = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXT = os.path.join(PKG, "results", "extension")
SIGMAS = ["0.0", "0.01", "0.03", "0.1", "0.3"]
KS = ["5", "10", "20", "40"]
SITE_IDS = ("C23", "C24", "C25", "C26")
RULE = ("6. C23 to C26 were added by the site stage from the raw files (`website/build/site_claims.py`): C23 is the saved example, "
        "C24 describes the case bench data, C25 and C26 are the cell values the site tabulates and plots. They are not headline claims.")


def sci(v):
    """Three significant figures in e notation, the one number format the site uses for errors."""
    mant, exp = f"{v:.2e}".split("e")
    return f"{mant}e{int(exp)}"


def sig3(v):
    return f"{v:.3g}"


def noise(s):
    return "0" if s == "0.0" else s


def site_claims():
    raw = json.load(gzip.open(os.path.join(EXT, "eval", "per-episode.json.gz")))
    analysis = json.load(open(os.path.join(EXT, "analysis.json")))
    cohort = json.load(open(os.path.join(os.path.dirname(__file__), "cohort-extract.json")))
    saved = cohort["saved"]
    k, t = str(saved["K"]), saved["task"]
    amp, phase = cohort["K"][k]["amplitude"][t], cohort["K"][k]["phase"][t]
    fa = [sci(raw["mse"][k][s]["FuncAttn"][t]) for s in SIGMAS]
    it = [sci(raw["mse"][k][s]["Intention"][t]) for s in SIGMAS]
    c23 = (f"Saved example, picked by position and not by outcome: task {t} of the 2,000 at {k} context points, "
           f"the curve {amp:.2f} sin(x - {phase:.2f}). On this task FuncAttn's mean squared error at noise 0, 0.01, 0.03, 0.1 and 0.3 "
           f"was {', '.join(fa[:4])} and {fa[4]}, and Intention's was {', '.join(it[:4])} and {it[4]}.")
    c23_values = [str(t), "2,000", k, f"{amp:.2f}", f"{phase:.2f}", "0", "0.01", "0.03", "0.1", "0.3", *fa, *it]

    c24 = ("The case bench holds all 8,000 evaluation tasks, 2,000 at each of K = 5, 10, 20 and 40: each task's mean squared error "
           "for five methods at five noise levels (200,000 values from the run of record, rounded to 3 significant figures for display "
           "and 4 in the export) and its amplitude and phase, regenerated from the protocol's Data section with a sha256 that matched "
           "the run's record at 4 of 4 K. Its export lists every value, and website/tools/check_case_export.py compares each one with the per-episode file.")
    c24_values = ["8,000", "2,000", "5", "10", "20", "40", "200,000", "3", "4", "4", "4"]

    parts, c25_values = [], []
    for K in KS:
        for s in SIGMAS:
            r = analysis["cells"][f"K={K} sigma={s}"]["ratio"]
            cat = "tie" if r["category"].startswith("tie") else "persists"
            vals = [sig3(r["ratio"]), sig3(r["ci95"][0]), sig3(r["ci95"][1])]
            parts.append(f"K = {K}, noise {noise(s)}: {vals[0]} ({vals[1]} to {vals[2]}), {cat}")
            c25_values += [K, noise(s), *vals]
    c25 = ("Ratio of Intention's mean squared error to FuncAttn's, with its 95% interval and category, in each of the 20 combinations of "
           "K and noise level: " + "; ".join(parts) + ".")
    c25_values = ["95%", "20", *c25_values]

    means = {m: [sci(analysis["cells"][f"K=20 sigma={s}"]["mean_mse"][m]) for s in SIGMAS] for m in ("FuncAttn", "Intention")}
    c26 = ("At 20 context points, mean squared error over the 2,000 tasks at noise 0, 0.01, 0.03, 0.1 and 0.3 was "
           f"{', '.join(means['FuncAttn'][:4])} and {means['FuncAttn'][4]} for FuncAttn, and "
           f"{', '.join(means['Intention'][:4])} and {means['Intention'][4]} for Intention.")
    c26_values = ["20", "2,000", "0", "0.01", "0.03", "0.1", "0.3", *means["FuncAttn"], *means["Intention"]]

    pe = "results/extension/eval/per-episode.json.gz"
    return [
        {"id": "C23", "text": c23, "label": "clean rerun",
         "evidence": [pe, "results/extension/eval/meta.json#/episode_sha256/20", "results/rerun.json#/matched",
                      "website/build/cohort-extract.json#/saved", "website/build/site_claims.py"],
         "display_values": c23_values},
        {"id": "C24", "text": c24, "label": "locally QA checked",
         "evidence": [pe, "results/extension/eval/meta.json#/episode_sha256", "website/build/extract_cohort.py",
                      "website/build/project_data.py", "website/build/check_projection.py", "website/tools/check_case_export.py"],
         "display_values": c24_values},
        {"id": "C25", "text": c25, "label": "clean rerun",
         "evidence": ["results/extension/analysis.json#/cells", "results/extension-validation.json#/recomputed", "results/rerun.json#/matched"],
         "display_values": c25_values},
        {"id": "C26", "text": c26, "label": "clean rerun",
         "evidence": ["results/extension/analysis.json#/cells", "results/extension-validation.json#/recomputed", "results/rerun.json#/matched"],
         "display_values": c26_values},
    ]


def update_claims_md(claims):
    path = os.path.join(PKG, "CLAIMS.md")
    lines = [ln for ln in open(path).read().rstrip("\n").split("\n")
             if not ln.startswith(tuple(f"| {i} |" for i in SITE_IDS)) and not ln.startswith("6. C23 to C26")]
    text = "\n".join(lines)
    text = text.replace("\n\n## Claims\n", f"\n{RULE}\n\n## Claims\n", 1)
    rows = [f"| {c['id']} | {c['text']} | {c['label']} | " + "; ".join(f"`{e}`" for e in c["evidence"][:3]) + " |" for c in claims]
    with open(path, "w") as f:
        f.write(text + "\n" + "\n".join(rows) + "\n")


def main():
    path = os.path.join(PKG, "claims.json")
    doc = json.load(open(path))
    new = site_claims()
    doc["claims"] = [c for c in doc["claims"] if c["id"] not in SITE_IDS] + new
    body = json.dumps(doc, indent=1, ensure_ascii=False)
    # Keep the writer's layout: each display_values list on one line.
    body = re.sub(r'"display_values": \[\n\s*(.*?)\n\s*\]', lambda m: '"display_values": [' + re.sub(r",\n\s*", ", ", m.group(1)) + "]", body, flags=re.S)
    with open(path, "w") as f:
        f.write(body + "\n")
    update_claims_md(new)
    for c in new:
        print(c["id"], c["text"][:160])


if __name__ == "__main__":
    main()
