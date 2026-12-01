"""Extension evaluation: trained checkpoints on the sealed cohort episodes with Gaussian noise on the context values.

Writes per-episode MSE for every method, noise level and K, exact Jacobian noise gains for the models that are linear
in the context values, and a numerical linearity check. Refuses to run on a broken seal or into an existing directory.
"""
import argparse
import copy
import gzip
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cohort  # noqa: E402
import common  # noqa: E402
import guard  # noqa: E402
import torch  # noqa: E402

from prt.integrity import append_progress, open_new, sha256_file  # noqa: E402


def episode_digest(ep):
    h = hashlib.sha256()
    for key in ("amp", "phase", "x", "idx", "z"):
        h.update(ep[key].contiguous().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def jacobian_gain(model, ep, n):
    """Mean over the M points of the squared Jacobian of the predictions with respect to the K context values."""
    xc, _ = common.context(ep)
    K, M = ep["K"], ep["M"]
    basis = torch.eye(K).unsqueeze(-1)
    gains = []
    for e in range(n):
        J = model(xc[e:e + 1].expand(K, K, 1), basis, ep["x"][e:e + 1].expand(K, M, 1))
        gains.append(float((J.double() ** 2).sum() / M))
    return gains


@torch.no_grad()
def linearity_error(model, ep, n):
    """Largest |f(y + 0.3 z) - f(y) - 0.3 f(z)| relative to the largest |f(y)| on the first n episodes, computed in
    float64 so that float32 rounding in an ill-conditioned solve is not mistaken for nonlinearity."""
    m64 = copy.deepcopy(model).double()
    xc, yc = common.context(ep)
    xc, yc, z, xq = xc[:n].double(), yc[:n].double(), ep["z"][:n].double(), ep["x"][:n].double()
    f_y, f_z, f_sum = m64(xc, yc, xq), m64(xc, z, xq), m64(xc, yc + 0.3 * z, xq)
    return float((f_sum - f_y - 0.3 * f_z).abs().max() / f_y.abs().max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", default=os.path.join(common.PKG, cohort.CHECKPOINT_DIR))
    ap.add_argument("--seed", type=int, default=cohort.TRAIN_SEED, help="training seed of the checkpoints")
    ap.add_argument("--methods", nargs="+", default=list(common.METHODS))
    ap.add_argument("--sigmas", nargs="+", type=float, default=list(cohort.SIGMAS))
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    guard.require_seal()
    for s in a.sigmas:
        if s not in cohort.SIGMAS:
            sys.exit(f"noise level {s} is not in the sealed grid")
    guard.new_dir(a.out_dir)
    torch.set_num_threads(cohort.THREADS)
    progress = os.path.join(a.out_dir, "progress.jsonl")

    ckpts = {m: os.path.join(a.ckpt_dir, f"{common.TRAIN_NAME[m]}_k32_seed{a.seed}.pth") for m in a.methods}
    models = {m: common.load_model(m, p) for m, p in ckpts.items()}
    per_episode, gains, linearity, digests = {}, {}, {}, {}
    started = time.time()
    for K in cohort.K_GRID:
        ep = common.make_episodes(cohort.COHORT_BASE_SEED * 100 + K, cohort.EPISODES, K, cohort.M)
        digests[str(K)] = episode_digest(ep)
        per_episode[str(K)] = {}
        for s in a.sigmas:
            row = {m: common.episode_mse(model, ep, s).tolist() for m, model in models.items()}
            row["FamilyOLS"] = common.ols_episode_mse(ep, s).tolist()
            per_episode[str(K)][repr(s)] = row
            append_progress(progress, {"K": K, "sigma": s, "seconds": round(time.time() - started, 1),
                                       "mean_mse": {m: sum(v) / len(v) for m, v in row.items()}})
        gains[str(K)] = {m: jacobian_gain(models[m], ep, cohort.JACOBIAN_EPISODES)
                         for m in cohort.LINEAR_IN_CONTEXT_VALUES if m in models}
        linearity[str(K)] = {m: linearity_error(model, ep, cohort.LINEARITY_EPISODES) for m, model in models.items()}
        append_progress(progress, {"K": K, "jacobian_done": True, "seconds": round(time.time() - started, 1)})

    meta = {"train_seed": a.seed, "methods": a.methods, "sigmas": a.sigmas, "K_grid": list(cohort.K_GRID),
            "episodes": cohort.EPISODES, "jacobian_episodes": cohort.JACOBIAN_EPISODES, "M": cohort.M,
            "cohort_base_seed": cohort.COHORT_BASE_SEED, "threads": cohort.THREADS, "torch": torch.__version__,
            "episode_sha256": digests, "linearity_error": linearity,
            "checkpoints": {m: {"file": os.path.relpath(p, common.PKG), "sha256": sha256_file(p)} for m, p in ckpts.items()},
            "seconds": round(time.time() - started, 1)}
    with open_new(os.path.join(a.out_dir, "per-episode.json.gz"), "xb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        gz.write(json.dumps({"meta": meta, "mse": per_episode, "jacobian_gain": gains}).encode())
    with open_new(os.path.join(a.out_dir, "meta.json"), "x") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps({k: meta[k] for k in ("train_seed", "methods", "seconds")}))


if __name__ == "__main__":
    main()
