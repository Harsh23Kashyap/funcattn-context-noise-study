"""Train one upstream model with the train.py settings; seeds as in train.py; writes a checkpoint, a progress log and a summary, never overwriting."""
import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common  # noqa: E402,F401  (sets the upstream and toolkit import paths)
import numpy as np  # noqa: E402
import torch  # noqa: E402

from prt.integrity import append_progress, open_new, sha256_file  # noqa: E402
from train import DEFAULT_CONFIGS  # noqa: E402
from trainer import FewShotTrainer, TrainCfg  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["attention", "intention", "funcattn", "transolver"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=50000)
    ap.add_argument("--K", type=int, default=32)
    ap.add_argument("--threads", type=int, required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--log_every", type=int, default=1000)
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    np.random.seed(a.seed)

    kw = dict(DEFAULT_CONFIGS[a.model])
    kw["K"] = a.K
    cfg = TrainCfg(model=a.model, iters=a.iters, device="cpu", **kw)
    trainer = FewShotTrainer(cfg)

    tag = f"{a.model}_k{a.K}_seed{a.seed}"
    ckpt = os.path.join(a.out_dir, f"{tag}.pth")
    progress = os.path.join(a.out_dir, f"{tag}.progress.jsonl")
    if os.path.exists(ckpt) or os.path.exists(progress):
        sys.exit(f"refusing to overwrite {tag} in {a.out_dir}")

    started = time.time()
    for it in range(1, a.iters + 1):
        loss = trainer.step()
        if it % a.log_every == 0 or it == a.iters:
            append_progress(progress, {"it": it, "loss": loss, "lr": trainer.scheduler.get_last_lr()[0],
                                       "seconds": round(time.time() - started, 2)})
    train_seconds = time.time() - started
    eval_res = trainer.eval_mse()

    with open_new(ckpt, "xb") as f:
        torch.save(trainer.model.state_dict(), f)
    summary = {"model": a.model, "seed": a.seed, "iters": a.iters, "K": a.K, "threads": a.threads,
               "config": kw, "torch": torch.__version__, "train_seconds": round(train_seconds, 1),
               "final_loss": trainer.losses[-1], "mean_loss_last_1000": float(np.mean(trainer.losses[-1000:])),
               "upstream_eval_mse": {str(k): v for k, v in eval_res.items()},
               "checkpoint": os.path.basename(ckpt), "checkpoint_sha256": sha256_file(ckpt)}
    with open_new(os.path.join(a.out_dir, f"{tag}.summary.json"), "x") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
