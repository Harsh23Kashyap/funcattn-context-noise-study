"""Analysis of the extension outputs as fixed in PROTOCOL.md: primary ratio with a paired bootstrap interval, outcome
category, per-cell ratios, noise gains and their slopes over K, orderings, sign test and the family reference."""
import argparse
import gzip
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cohort  # noqa: E402
import common  # noqa: E402
import guard  # noqa: E402
import numpy as np  # noqa: E402

from prt.integrity import open_new, sha256_file  # noqa: E402


def clean(values):
    """Non-finite episode MSEs get the largest finite value in the same cell; returns the array and the failure count."""
    a = np.asarray(values, dtype=float)
    bad = ~np.isfinite(a)
    if bad.any():
        a = a.copy()
        a[bad] = np.max(a[~bad]) if (~bad).any() else np.inf
    return a, int(bad.sum())


def ratio_ci(num, den, resamples=cohort.BOOTSTRAP_RESAMPLES, seed=cohort.BOOTSTRAP_SEED, chunk=1000):
    """Ratio of means num/den with a paired percentile bootstrap 95% interval over episodes."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    rng = np.random.default_rng(seed)
    n, ratios = len(num), []
    for start in range(0, resamples, chunk):
        idx = rng.integers(0, n, size=(min(chunk, resamples - start), n))
        ratios.append(num[idx].mean(axis=1) / den[idx].mean(axis=1))
    ratios = np.concatenate(ratios)
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return {"ratio": float(num.mean() / den.mean()), "ci95": [float(lo), float(hi)]}


def category(lo, hi, factor=cohort.TIE_FACTOR):
    if lo > factor:
        return "denominator better (advantage persists)"
    if hi < 1 / factor:
        return "numerator better (advantage reversed)"
    if lo >= 1 / factor and hi <= factor:
        return "tie (within a factor of 2)"
    return "inconclusive"


def loglog_slope(Ks, gains):
    x, y = np.log10(np.asarray(Ks, float)), np.log10(np.asarray(gains, float))
    return float(np.polyfit(x, y, 1)[0])


def sign_test(num, den, min_gap=cohort.SIGN_TEST_MIN_LOG10_GAP, min_pairs=cohort.SIGN_TEST_MIN_PAIRS):
    """Episodes where the denominator model has the lower MSE, among pairs whose log10 gap exceeds min_gap."""
    gap = np.log10(np.asarray(num, float)) - np.log10(np.asarray(den, float))
    used = gap[np.abs(gap) > min_gap]
    n, wins = int(len(used)), int((used > 0).sum())
    if n < min_pairs:
        return {"pairs": n, "denominator_wins": wins, "p_two_sided": None, "status": "uninformative (too few discordant pairs)"}
    k = min(wins, n - wins)
    logp = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2) for i in range(k + 1)]
    return {"pairs": n, "denominator_wins": wins, "p_two_sided": float(min(1.0, 2 * sum(math.exp(v) for v in logp))), "status": "ok"}


def analyze(data):
    mse, gains, meta = data["mse"], data["jacobian_gain"], data["meta"]
    num_m, den_m = cohort.PRIMARY["numerator"], cohort.PRIMARY["denominator"]
    out = {"meta": meta, "cells": {}, "noise_gain": {}, "failures": {}}
    for K, by_sigma in mse.items():
        for s, row in by_sigma.items():
            cell = {"mean_mse": {}, "ordering": None}
            arrays = {}
            for m, v in row.items():
                arrays[m], fails = clean(v)
                cell["mean_mse"][m] = float(arrays[m].mean())
                out["failures"][f"K={K} sigma={s} {m}"] = fails
            learned = [m for m in arrays if m != "FamilyOLS"]
            cell["ordering"] = sorted(learned, key=lambda m: cell["mean_mse"][m])
            if num_m in arrays and den_m in arrays:
                cell["ratio"] = ratio_ci(arrays[num_m], arrays[den_m])
                cell["ratio"]["category"] = category(*cell["ratio"]["ci95"])
                cell["sign_test"] = sign_test(arrays[num_m], arrays[den_m])
            cell["ratio_to_family_ols"] = {m: cell["mean_mse"][m] / cell["mean_mse"]["FamilyOLS"] for m in learned}
            out["cells"][f"K={K} sigma={s}"] = cell
    Ks = sorted(int(k) for k in gains)
    for m in sorted({m for g in gains.values() for m in g}):
        g = [float(np.mean(gains[str(K)][m])) for K in Ks]
        out["noise_gain"][m] = {"K": Ks, "mean_gain": g, "loglog_slope": loglog_slope(Ks, g)}
    sigmas = sorted({float(s) for by_sigma in mse.values() for s in by_sigma})
    for m in sorted({m for by_sigma in mse.values() for row in by_sigma.values() for m in row} - {"FamilyOLS"}):
        emp = {}
        for K in Ks:
            base = out["cells"][f"K={K} sigma=0.0"]["mean_mse"][m]
            emp[str(K)] = {repr(s): (out["cells"][f"K={K} sigma={s!r}"]["mean_mse"][m] - base) / s ** 2 for s in sigmas if s > 0}
        out["noise_gain"].setdefault(m, {})["empirical_gain"] = emp

    key = f"K={cohort.PRIMARY['K']} sigma={cohort.PRIMARY['sigma']!r}"
    prim = out["cells"].get(key, {}).get("ratio")
    if prim is not None:
        n_eps = meta["episodes"]
        fail_frac = max(out["failures"][f"{key} {m}"] / n_eps for m in (num_m, den_m))
        verdict = prim["category"] if fail_frac <= cohort.NONFINITE_LIMIT else "failure: non-finite predictions above 1%"
        out["primary"] = {"cell": key, "numerator": num_m, "denominator": den_m, **prim, "nonfinite_fraction": fail_frac,
                          "outcome": verdict}
        ng = out["noise_gain"]
        if den_m in ng and num_m in ng and "loglog_slope" in ng[den_m] and "loglog_slope" in ng[num_m]:
            gd, gn = ng[den_m]["mean_gain"], ng[num_m]["mean_gain"]
            iK = Ks.index(cohort.PRIMARY["K"])
            if ng[den_m]["loglog_slope"] < ng[num_m]["loglog_slope"] - 0.5 and gd[iK] < gn[iK]:
                mech = "pooling supported"
            elif all(d > n for d, n in zip(gd, gn)):
                mech = "amplification supported"
            else:
                mech = "mixed"
            lin = meta.get("linearity_error", {})
            worst = max((lin[str(K)][m] for K in Ks for m in (num_m, den_m) if str(K) in lin and m in lin[str(K)]), default=None)
            if worst is None or worst > cohort.LINEARITY_LIMIT:
                mech = "mixed (linearity check missing or above the limit)"
            out["mechanism"] = {"rule": "pooling if slope(FuncAttn) < slope(Intention) - 0.5 and g(FuncAttn) < g(Intention) at K = 20; "
                                        "amplification if g(FuncAttn) > g(Intention) at every K; otherwise mixed; "
                                        "mixed whenever the linearity error of either model exceeds the limit",
                                "worst_linearity_error": worst, "verdict": mech}
    return out


def dev_consistency(out, dev_mean_mse):
    """S7: noise-free cohort means against the development slice at the same K (a sanity check, not a test)."""
    rows = {}
    for key, cell in out["cells"].items():
        K, s = key.split()
        if s != "sigma=0.0" or K[2:] not in dev_mean_mse:
            continue
        dev = dev_mean_mse[K[2:]]
        rows[K] = {m: {"cohort": v, "dev": dev[m], "ratio": v / dev[m], "within_factor_2": 0.5 <= v / dev[m] <= 2}
                   for m, v in cell["mean_mse"].items() if m in dev and m != "FamilyOLS"}
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True, help="per-episode.json.gz written by eval_extension.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dev", default=os.path.join(common.PKG, "results", "baseline-dev", "eval-paired.json"))
    a = ap.parse_args()
    guard.require_seal()
    with gzip.open(a.inputs) as f:
        data = json.loads(f.read())
    res = analyze(data)
    if os.path.exists(a.dev):
        with open(a.dev) as f:
            res["dev_consistency"] = dev_consistency(res, json.load(f)["mean_mse"])
    res["inputs"] = {os.path.basename(a.inputs): sha256_file(a.inputs)}
    with open_new(a.out, "x") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res.get("primary"), indent=1))
    print(json.dumps(res.get("mechanism"), indent=1))


if __name__ == "__main__":
    main()
