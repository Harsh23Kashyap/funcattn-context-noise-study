"""Regenerate the evaluation cohort from PROTOCOL.md, Data, check it against the run's recorded sha256, and keep what the site draws.

Run with the package environment (it needs torch):
  environment/.venv/bin/python website/build/extract_cohort.py
Writes website/build/cohort-extract.json: per K the regenerated sha256, every task's amplitude and phase, and the
context positions, noise-free context values and noise draws of the saved task (task 0 at K = 20).
Nothing from src/ or scripts/ is imported.
"""
import hashlib
import json
import math
import os

import torch

PKG = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(os.path.dirname(__file__), "cohort-extract.json")
KS, N, M = [5, 10, 20, 40], 2000, 200
SAVED_K, SAVED_TASK = 20, 0


def make_cohort(seed, n, K):
    g = torch.Generator().manual_seed(seed)
    amp = torch.empty(n, dtype=torch.float64).uniform_(0.1, 5.0, generator=g)
    phase = torch.empty(n, dtype=torch.float64).uniform_(0.0, math.pi, generator=g)
    x = torch.empty(n, M, dtype=torch.float32).uniform_(-6.0, 6.0, generator=g)
    target = (amp[:, None] * torch.sin(x.double() - phase[:, None])).float()
    idx = torch.stack([torch.randperm(M, generator=g)[:K] for _ in range(n)]).to(torch.int64)
    z = torch.randn(n, K, generator=g)
    h = hashlib.sha256()
    for t in (amp, phase, x, idx, z):
        h.update(t.contiguous().numpy().tobytes())
    return amp, phase, x, target, idx, z, h.hexdigest()


def main():
    meta = json.load(open(os.path.join(PKG, "results", "extension", "eval", "meta.json")))
    out = {"source": "PROTOCOL.md, Data; seeds 5521 x 100 + K", "tasks_per_K": N, "K": {}}
    for K in KS:
        amp, phase, x, target, idx, z, digest = make_cohort(5521 * 100 + K, N, K)
        assert digest == meta["episode_sha256"][str(K)], f"K = {K}: regenerated cohort does not match meta.json"
        out["K"][str(K)] = {"sha256": digest, "amplitude": [round(float(v), 6) for v in amp], "phase": [round(float(v), 6) for v in phase]}
        if K == SAVED_K:
            i = SAVED_TASK
            order = torch.argsort(x[i, idx[i]])
            ci = idx[i][order]
            out["saved"] = {
                "K": K, "task": i,
                "x": [round(float(v), 6) for v in x[i, ci]],
                "y_clean": [round(float(v), 6) for v in target[i, ci]],
                "z": [round(float(v), 6) for v in z[i][order]],
            }
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print("cohort sha256 matched meta.json at", len(KS), "of", len(KS), "K; wrote", os.path.relpath(OUT, PKG))


if __name__ == "__main__":
    main()
