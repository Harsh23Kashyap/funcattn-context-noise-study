# scripts

Runners. On the shared laptop each one goes through the heavy-job queue:

```
cd ../../toolkit && python3 -m prt heavy -- <pkg>/environment/.venv/bin/python <pkg>/scripts/<runner>.py
```

- `time_steps.py`: seconds per training step for each upstream model at the `train.py` settings (K = 32, batch 8).
- `run_baseline.py`: trains the four models at seed 0, then evaluation A (paper protocol) and evaluation B (paired development slice). Output `results/baseline-dev/`; it took 31 minutes of wall time here.
- `run_extension.py` (sealed): the run of record. Evaluates the seed-0 checkpoints on the cohort, then runs the pre-registered analysis. Output `results/extension/`; it refuses a broken seal or an existing output directory. It took about 5 minutes here.
- `run_seed_replication.py` (sealed): secondary measure S6. Retrains FuncAttn and Intention at seeds 1 and 2, evaluates them at noise 0 and 0.1 and runs the same analysis. Output `results/seed-replication/`. Unrun; about 45 minutes by PROTOCOL.md, Costs.
