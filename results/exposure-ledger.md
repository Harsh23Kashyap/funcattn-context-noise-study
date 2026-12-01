# Exposure ledger

Every evaluation that looked at model outputs before the seal, with the random seeds it used. The sealed cohort must use seeds and conditions that appear nowhere above the seal line.

| Time, 2026-12-01 (IST) | What ran | Models | Seeds used | Conditions seen | Purpose |
|---|---|---|---|---|---|
| 07:52 to 07:55 | Step timing, 40 steps per model after 10 warm-up steps (`scripts/time_steps.py`), CPU at 10 and 3 threads and MPS | all four, untrained | torch seed 0 | training loss only, no evaluation | Feasibility |
| 07:59 to 08:00 | Smoke test, 30 training steps per model, then 5 paper-protocol episodes and 20 paired episodes | all four, 30 steps | training seed 0; paper seeds 42; paired base seed 1001 (episode seeds 100105 to 100140) | noise-free context only | Check that the scripts run; outputs in `results/preflight/smoke/` are not results |
| 08:09 onward, each test run | `pytest tests` | untrained models built from the constructors (torch seeds 0 to 3), plus FuncAttn trained for 3 steps at seed 0 | episode seeds 3, 5, 7, 8, 9, 11 and 7705, 7710, 7720, 7740 (end-to-end pipeline test) | linearity and Jacobian checks with noisy context on untrained models; family least squares at sigma 0.1 | Unit tests; untrained models say nothing about the trained ones |
| 08:00 | First baseline attempt, crashed before training (hashing a `__pycache__` directory); kept in `results/failed/baseline-dev-attempt1/` | none | none | none | Baseline fidelity |
| 08:01 to 08:31 | Baseline training, 50,000 steps (`scripts/run_baseline.py`) | all four | training seed 0 | training loss; upstream `eval_mse` on its own random draws after training | Baseline fidelity |
| 08:31 to 08:32 | Evaluation A, paper protocol | all four, seed 0 | seeds 42 | noise-free context, K = 5 to 40 | Baseline fidelity |
| 08:32 | Evaluation B, paired development slice | all four, seed 0 | base seed 1001 (episode seeds 100105 to 100140) | noise-free context, K = 5 to 40 | Discriminating-power check |
| 08:36 | `baseline_verdict.py` and `power_check.py` on the saved outputs of evaluations A and B | none (no model run) | bootstrap seeds 7 and the default 20261201 | the same noise-free outputs | Verdict and discriminating-power check |

Not looked at before the seal: any noisy-context condition (sigma > 0) for any trained model; any model trained at a seed other than 0; any episode seed outside the rows above. The sealed cohort uses base seed 5521 (episode seeds 552105, 552110, 552120, 552140) and training seeds 1 and 2 for the replication.

## After the seal

| Time, 2026-12-01 (IST) | What ran | Models | Seeds used | Conditions seen | Purpose |
|---|---|---|---|---|---|
| 08:46 to 08:51 | Extension run 1, sealed runner `scripts/run_extension.py` through `prt heavy`; outputs in `results/extension/` | all four, training seed 0 | cohort base seed 5521 (episode seeds 552105, 552110, 552120, 552140); bootstrap 20261201 | sigma 0, 0.01, 0.03, 0.1 and 0.3 at K = 5, 10, 20 and 40, 2,000 episodes per K | Primary and secondary analysis (`results/RUNS.md`) |
| 08:52 to 08:55 | Reading `analysis.json` for the report (no model run) | none | none | the outputs of extension run 1 | `results/RUNS.md` |

The evaluation cohort has now been seen. Any new cut of it is exploratory. Training seeds 1 and 2 are still unused (S6 is unrun).
