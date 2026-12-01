"""Measure seconds per training step for each upstream model at the train.py settings (K = 32, batch 8)."""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "upstream"))

import torch  # noqa: E402

from train import DEFAULT_CONFIGS  # noqa: E402
from trainer import FewShotTrainer, TrainCfg  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["attention", "intention", "funcattn", "transolver"])
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    out = {"torch": torch.__version__, "threads": torch.get_num_threads(), "device": a.device, "models": {}}
    for name in a.models:
        cfg = TrainCfg(model=name, iters=a.steps + a.warmup, device=a.device, **DEFAULT_CONFIGS[name])
        tr = FewShotTrainer(cfg)
        for _ in range(a.warmup):
            tr.step()
        if a.device == "mps":
            torch.mps.synchronize()
        t0 = time.perf_counter()
        for _ in range(a.steps):
            tr.step()
        if a.device == "mps":
            torch.mps.synchronize()
        sec = (time.perf_counter() - t0) / a.steps
        out["models"][name] = {"sec_per_step": round(sec, 5), "projected_hours_50k": round(sec * 50000 / 3600, 3),
                               "params": sum(p.numel() for p in tr.model.parameters())}
        print(name, out["models"][name], flush=True)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
