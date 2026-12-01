# Feasibility

Checked 2026-12-01 on the machine that runs the study: Apple M4 Pro (14 cores), 48 GB memory, macOS (Darwin 25.6.0), 12 GiB free disk at the start of this stage.

## Tool versions

| Tool | Version | Source |
|---|---|---|
| Python | 3.11.15 | Homebrew `python@3.11` |
| uv | 0.11.31 | Homebrew |
| torch | 2.15.0 (CPU and MPS build, wheel `cp311-cp311-macosx_14_0_arm64`) | PyPI wheel through uv |
| numpy | 2.4.6 | PyPI wheel |
| pytest | 9.2.0 | PyPI wheel |

matplotlib is not installed. The study never imports the plotting part of `plot_fig2.py`; `src/study/common.py` compiles only its `mse_vs_K` function.

## Install commands actually used

```
cd environment
export UV_CACHE_DIR=<workspace>/cache/uv
uv lock --python /opt/homebrew/bin/python3.11
uv sync --python /opt/homebrew/bin/python3.11
```

`uv lock` resolved 37 packages in 1.05 s (the universal lockfile includes the Linux CUDA wheels torch would use elsewhere). `uv sync` installed from the shared wheel cache in 2.1 s. The virtual environment is `environment/.venv` (695 MB as reported by `du`).

## Lockfiles and pinned inputs

| File | sha256 |
|---|---|
| `environment/pyproject.toml` | 989ab8ea47caa27f9a9432b89163038440d0c539e0005208279241ce9a219912 |
| `environment/uv.lock` | c87a89d367b8ba31d048d5ef931c2c0cba14702cc8e74544eb1e0c6c0755bcfb |
| `src/upstream/data.py` (FUNCATTN e7daa0f) | cb21ece43be2c1a4acbaad99db2eb8b728fda9c26798da762c0d2629e1fd29b4 |
| `src/upstream/models.py` | 1a57104ff7d085ee4b3c3ad52c7ede07e2fa15f846c0d8a0b5c2c6998e216da5 |
| `src/upstream/trainer.py` | cbcdc7912c25314e02109dffbb23d62bd32cc40a6d3ee486ab6af10f515b44d0 |
| `src/upstream/train.py` | 53f619c07e9b47b7d5ce799b6bbea1d86609e4cad5350170ddafb2bbd5eb1764 |
| `src/upstream/plot_fig2.py` | 8c6b29a8951100ca92b05eccb476a54e10eff00421dea3f0d773f1c6f89bc7f9 |
| `src/upstream/LICENSE` (MIT, Copyright (c) 2026 Jiefang Xiao) | e37133bb475826fa4429e3a92934e98f850782132948ab1fc4d1cdb96ba0a92f |
| Paper PDF, arXiv 2605.31559v1 | 7b0bec49db1299885de037b15f93ed2092f195ccde12ef1290e37281517a6d4d |

The five upstream files are byte copies of `Few-Shot-Regression/` at commit e7daa0f71633f9881a23f40f80f20b23928ab5d6 (checked against the clone in `private/src-clone/`).

## Preflight results

- Import check: Python 3.11.15, torch 2.15.0, numpy 2.4.6; `torch.backends.mps.is_available()` is True.
- Step timing (`scripts/time_steps.py`, 40 timed steps after 10 warm-up steps, K = 32, batch 8, run through `prt heavy`). Seconds per step:

| Setting | Attention | Intention | FuncAttn | Transolver |
|---|---:|---:|---:|---:|
| CPU, 10 threads | 0.00985 | 0.02348 | 0.00304 | 0.00537 |
| CPU, 3 threads | 0.00731 | 0.04646 | 0.00561 | 0.00776 |
| MPS (Apple GPU) | 0.00581 | 0.02129 | 0.00545 | 0.00668 |

  The GPU does not help the costly model (Intention, 21 ms against 23 ms), so the study uses the CPU for everything. Logs: `results/preflight/timing-*.log`.
- Smoke test: 30 training steps per model, then both baseline evaluations on 5 and 20 episodes. Checkpoints load with `strict=True` against the `plot_fig2.py` constructors, the family least-squares reference returns MSE near 1e-15 on noise-free data, and a second training call into the same directory exits with "refusing to overwrite". Outputs in `results/preflight/smoke/` are checks, not results.
- Baseline wall time with the four models training in parallel (threads 6, 3, 2, 2): recorded in `results/baseline-dev/run-record.json` after the run.

## Budget fit

- Baseline: four models, 50,000 steps each, in parallel: under 40 minutes of wall time on the measured step times.
- Extension (evaluation only on the seed-0 checkpoints, 4 models x 4 values of K x 5 noise levels x 2,000 episodes, plus Jacobians on 500 episodes per K): a few minutes.
- Optional seed replication (FuncAttn and Intention at seeds 1 and 2): about 45 minutes of wall time, dominated by Intention.
- Disk: package 750 MB including the environment, far under the 3 GB cap; checkpoints are 0.2 to 12 MB each.
- No GPU, paid API, account or network service is needed after installation.
