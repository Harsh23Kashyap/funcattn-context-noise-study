"""Discriminating-power check on the development slice (noise-free context, training seed 0, base seed 1001).

Can the planned design show the paper's ordering, and resolve the primary ratio, at the cohort size?
"""
import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import analyze_extension as ax  # noqa: E402
import cohort  # noqa: E402
import numpy as np  # noqa: E402

from prt.integrity import open_new, sha256_file  # noqa: E402

Z = 1.959964 + 0.841621  # two-sided alpha 0.05, power 0.80


def log10_se(num, den, resamples=4000, seed=7):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), size=(resamples, len(num)))
    return float(np.std(np.log10(num[idx].mean(1) / den[idx].mean(1)), ddof=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paired_eval", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cohort_n", type=int, default=cohort.EPISODES)
    a = ap.parse_args()
    with open(a.paired_eval) as f:
        dev = json.load(f)
    n_dev = dev["episodes"]
    scale = math.sqrt(n_dev / a.cohort_n)
    res = {"input": {os.path.basename(a.paired_eval): sha256_file(a.paired_eval)}, "dev_episodes": n_dev,
           "cohort_episodes": a.cohort_n, "ordering": [], "primary_proxy": None, "tail_share_top5pct": {}}
    for K, row in dev["per_episode_mse"].items():
        arr = {m: np.asarray(v, float) for m, v in row.items()}
        means = {m: float(v.mean()) for m, v in arr.items()}
        worst_other = "Attention" if means["Attention"] < means["Transolver"] else "Transolver"
        fi = ax.ratio_ci(arr["Intention"], arr["FuncAttn"], resamples=4000)
        io = ax.ratio_ci(arr[worst_other], arr["Intention"], resamples=4000)
        se_fi = log10_se(arr["Intention"], arr["FuncAttn"]) * scale
        se_io = log10_se(arr[worst_other], arr["Intention"]) * scale
        res["ordering"].append({
            "K": int(K), "mean_mse": means,
            "paper_order_holds": means["FuncAttn"] < means["Intention"] < min(means["Attention"], means["Transolver"]),
            "Intention_over_FuncAttn": fi, "best_of_attention_transolver_over_Intention": {"method": worst_other, **io},
            "cohort_projected_ci95_halfwidth_log10": {"Intention_over_FuncAttn": 1.96 * se_fi, "other_over_Intention": 1.96 * se_io},
            "ordering_resolved_at_cohort_size": bool(abs(math.log10(fi["ratio"])) > 1.96 * se_fi and abs(math.log10(io["ratio"])) > 1.96 * se_io),
        })
        res["tail_share_top5pct"][K] = {m: float(np.sort(v)[-max(1, len(v) // 20):].sum() / v.sum()) for m, v in arr.items()}
    K = str(cohort.PRIMARY["K"])
    num, den = (np.asarray(dev["per_episode_mse"][K][m], float) for m in (cohort.PRIMARY["numerator"], cohort.PRIMARY["denominator"]))
    se = log10_se(num, den) * scale
    gap = np.log10(num) - np.log10(den)
    res["primary_proxy"] = {
        "cell": f"K={K}, sigma=0 (development slice; noisy cells are not looked at before the seal)",
        "ratio": float(num.mean() / den.mean()),
        "se_log10_at_cohort": se,
        "mde_log10_at_cohort": Z * se, "mde_factor_at_cohort": 10 ** (Z * se),
        "mde_factor_if_sd_triples": 10 ** (3 * Z * se),
        "decision_margin_log10": math.log10(cohort.TIE_FACTOR),
        "resolvable": bool(3 * Z * se <= math.log10(cohort.TIE_FACTOR) / 2),
        "discordant_pairs_dev": int((np.abs(gap) > cohort.SIGN_TEST_MIN_LOG10_GAP).sum()),
        "discordant_pairs_projected": int((np.abs(gap) > cohort.SIGN_TEST_MIN_LOG10_GAP).sum() * a.cohort_n / n_dev),
        "discordant_floor": cohort.SIGN_TEST_MIN_PAIRS,
    }
    res["design_ok"] = bool(res["primary_proxy"]["resolvable"] and all(o["ordering_resolved_at_cohort_size"] for o in res["ordering"] if o["K"] >= 10)
                            and res["primary_proxy"]["discordant_pairs_projected"] >= cohort.SIGN_TEST_MIN_PAIRS)
    with open_new(a.out, "x") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({"primary_proxy": res["primary_proxy"], "design_ok": res["design_ok"],
                      "ordering": [(o["K"], o["paper_order_holds"], o["ordering_resolved_at_cohort_size"]) for o in res["ordering"]]}, indent=1))


if __name__ == "__main__":
    main()
