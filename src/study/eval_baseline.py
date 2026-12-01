"""Baseline evaluations on noise-free context only.

paper: upstream plot_fig2.mse_vs_K with that script's seeds, method order, K grid and episode count.
paired: identical seeded episodes for every method (development seed), per-episode MSE kept, plus the family least-squares reference.
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common  # noqa: E402
import torch  # noqa: E402

from prt.integrity import open_new, sha256_file  # noqa: E402

K_LIST = [5, 10, 15, 20, 25, 30, 35, 40]
PAPER_ORDER = ["Attention", "Intention", "Transolver", "FuncAttn"]


def checkpoints(ckpt_dir, seed):
    return {m: os.path.join(ckpt_dir, f"{common.TRAIN_NAME[m]}_k32_seed{seed}.pth") for m in common.METHODS}


def run_paper(ckpts, episodes):
    mse_vs_K = common.paper_mse_vs_K()
    torch.manual_seed(42)
    random.seed(42)
    out = {}
    for m in PAPER_ORDER:
        model = common.load_model(m, ckpts[m])
        out[m] = {str(k): v for k, v in mse_vs_K(model, K_LIST, episodes=episodes, M=200, device="cpu").items()}
    return out


def run_paired(ckpts, episodes, base_seed):
    models = {m: common.load_model(m, ckpts[m]) for m in common.METHODS}
    out = {"base_seed": base_seed, "episodes": episodes, "per_episode_mse": {}, "mean_mse": {}}
    for k in K_LIST:
        ep = common.make_episodes(base_seed * 100 + k, episodes, k)
        row = {m: common.episode_mse(models[m], ep).tolist() for m in common.METHODS}
        row["FamilyOLS"] = common.ols_episode_mse(ep).tolist()
        out["per_episode_mse"][str(k)] = row
        out["mean_mse"][str(k)] = {m: sum(v) / len(v) for m, v in row.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["paper", "paired"], required=True)
    ap.add_argument("--ckpt_dir", required=True)
    ap.add_argument("--seed", type=int, default=0, help="training seed of the checkpoints")
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--base_seed", type=int, default=1001)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    ckpts = checkpoints(a.ckpt_dir, a.seed)
    if a.mode == "paper":
        res = {"protocol": "upstream plot_fig2.mse_vs_K, seeds 42, strict checkpoint loading", "episodes": a.episodes,
               "mse": run_paper(ckpts, a.episodes)}
    else:
        res = {"protocol": "paired seeded episodes, noise-free context", **run_paired(ckpts, a.episodes, a.base_seed)}
    res["checkpoints"] = {m: {"file": os.path.basename(p), "sha256": sha256_file(p)} for m, p in ckpts.items()}
    res["torch"] = torch.__version__
    with open_new(a.out, "x") as f:
        json.dump(res, f)
    print(json.dumps({k: v for k, v in res.items() if k not in ("per_episode_mse",)})[:4000])


if __name__ == "__main__":
    main()
