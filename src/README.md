# src

- `upstream/`: the authors' five `Few-Shot-Regression` files from FUNCATTN at commit e7daa0f (`data.py`, `models.py`, `trainer.py`, `train.py`, `plot_fig2.py`), copied unmodified with their MIT `LICENSE`. A test checks that they still equal the commit's copies.
- `study/`: our code.
  - `cohort.py`: the evaluation cohort and analysis constants fixed by PROTOCOL.md.
  - `common.py`: paths, upstream imports, seeded episodes (`make_episodes`) and checkpoint loading.
  - `guard.py`: refuses to run on a broken seal or into an existing output directory.
  - `train_model.py`: trains one upstream model with the `train.py` settings and never overwrites a checkpoint.
  - `eval_baseline.py`, `baseline_verdict.py`: the noise-free baseline (paper protocol and paired development slice) and its verdict against BASELINE_FIDELITY.md.
  - `power_check.py`: the discriminating-power check on the development slice.
  - `eval_extension.py`: evaluates the checkpoints on the cohort with Gaussian noise on the context values, with exact Jacobian noise gains and a linearity check.
  - `analyze_extension.py`: the pre-registered analysis (ratio R with a paired bootstrap interval, categories, gain slopes, orderings, sign test, least-squares reference).

The files listed in `results/freeze.json` (both folders' code included) are sealed. Check them with `cd ../toolkit && python3 -m prt check-seal <package folder>`. A change needs an `AMENDMENT-<n>.md` and a new run directory.
