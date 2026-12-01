"""Apply the BASELINE_FIDELITY.md tolerance (T1 ordering, T2 headline ratios, T3 magnitudes) to evaluation A."""
import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common  # noqa: E402,F401
from prt.integrity import open_new, sha256_file  # noqa: E402

PAPER = {  # Figure 2 (bottom), digitized from figure/figure7.pdf of the arXiv source bundle
    "Attention": [1.59e+00, 4.02e-01, 1.39e-01, 6.91e-02, 4.28e-02, 2.72e-02, 1.99e-02, 1.69e-02],
    "Intention": [1.40e-02, 3.93e-03, 2.24e-03, 1.57e-03, 1.14e-03, 1.02e-03, 8.87e-04, 8.20e-04],
    "Transolver": [1.47e+00, 4.26e-01, 1.71e-01, 1.01e-01, 6.65e-02, 4.84e-02, 4.23e-02, 3.49e-02],
    "FuncAttn": [1.06e-02, 3.79e-04, 5.09e-05, 3.47e-05, 3.06e-05, 3.03e-05, 2.95e-05, 2.82e-05],
}
K_LIST = [5, 10, 15, 20, 25, 30, 35, 40]


def verdict(ours):
    v = {m: [ours[m][str(k)] for k in K_LIST] for m in PAPER}
    t1 = []
    for i, k in enumerate(K_LIST):
        if k == 5:
            ok = v["FuncAttn"][i] < 2 * v["Intention"][i]
        else:
            ok = v["FuncAttn"][i] < v["Intention"][i] < min(v["Attention"][i], v["Transolver"][i])
        t1.append({"K": k, "ok": bool(ok)})
    i40, i20, i5 = K_LIST.index(40), K_LIST.index(20), K_LIST.index(5)
    t2 = [
        {"check": "Attention / FuncAttn at K = 40 >= 100", "value": v["Attention"][i40] / v["FuncAttn"][i40]},
        {"check": "Transolver / FuncAttn at K = 40 >= 100", "value": v["Transolver"][i40] / v["FuncAttn"][i40]},
        {"check": "Intention / FuncAttn at K = 20 >= 10", "value": v["Intention"][i20] / v["FuncAttn"][i20]},
        {"check": "FuncAttn at K = 5 below Attention at K = 40", "value": v["FuncAttn"][i5] / v["Attention"][i40]},
    ]
    for c, limit in zip(t2, (100, 100, 10, None)):
        c["ok"] = bool(c["value"] < 1) if limit is None else bool(c["value"] >= limit)
    t3 = [{"method": m, "K": k, "paper": PAPER[m][i], "ours": v[m][i], "log10_ratio": math.log10(v[m][i] / PAPER[m][i]),
           "ok": abs(math.log10(v[m][i] / PAPER[m][i])) <= 0.5} for m in PAPER for i, k in enumerate(K_LIST)]
    n_ok = sum(c["ok"] for c in t3)
    res = {"T1_ordering": {"pass": all(c["ok"] for c in t1), "per_K": t1},
           "T2_headline": {"pass": all(c["ok"] for c in t2), "checks": t2},
           "T3_magnitude": {"pass": n_ok >= 24, "within": n_ok, "of": len(t3), "points": t3}}
    if res["T1_ordering"]["pass"] and res["T2_headline"]["pass"] and res["T3_magnitude"]["pass"]:
        res["verdict"] = "within tolerance"
    elif res["T1_ordering"]["pass"] and res["T2_headline"]["pass"]:
        res["verdict"] = "ordering reproduced, magnitudes outside tolerance"
    else:
        res["verdict"] = "discrepancy in ordering or headline ratios"
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper_eval", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with open(a.paper_eval) as f:
        ours = json.load(f)["mse"]
    res = verdict(ours)
    res["input"] = {os.path.basename(a.paper_eval): sha256_file(a.paper_eval)}
    with open_new(a.out, "x") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: (v["pass"] if isinstance(v, dict) and "pass" in v else v) for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    main()
