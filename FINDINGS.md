# Findings: study-004

This study asks whether FuncAttn's advantage on the paper's few-shot sinusoid task survives Gaussian noise on the context values. The paper is Xiao, Gao, Weber, Yang and Cremers, "Functional Attention: From Pairwise Affinities to Functional Correspondences", ICML 2026, arXiv 2605.31559v1 (Section 5.1, Figure 2). The models are the authors' released code, trained once per model at seed 0 on this laptop's CPU. The protocol (PROTOCOL.md) was sealed at 2026-12-01T08:40:30+0530, before any model was evaluated with noise in its context values.

## Primary result: a tie, with both targets missed

At noise of standard deviation 0.1 on K = 20 context points, Intention's mean squared error was 1.52 times FuncAttn's: R = 1.523, paired bootstrap 95% interval 1.460 to 1.590, over 2,000 episodes (10,000 resamples). The interval lies inside the factor-of-2 margin fixed before the run, so the protocol's category is "tie".

- Both pre-registered targets were missed. Pooling (H1) predicted R above 2 with its interval above 2, and the upper bound is 1.590. Amplification (H2) predicted R below 1/2 with its interval below 1/2, and the lower bound is 1.460.
- FuncAttn is still ahead in this cell. The interval excludes 1, and FuncAttn had the lower error in 1,378 of the 1,799 episodes where the two models differed by more than 0.05 in log10 (76.6%, two-sided sign test p = 2.2e-118).
- The result carries the label `clean rerun`: a separately written validator recomputed it and a clean rerun reproduced it bit for bit (see How the result was checked). Each model was trained at one seed, so the interval covers task and noise sampling, not training-seed variation, and the seed replication (S6) is unrun.

## The control beside it

The control is Intention, the strongest baseline in the paper's Figure 2. It was trained by the authors' code on the same task distribution for the same 50,000 steps at K = 32, and it received the same context values, noise included, in every episode. The table uses the same 2,000 episodes at K = 20.

| Noise sigma | Intention mean MSE | FuncAttn mean MSE | R (95% interval) | Category |
|---|---|---|---|---|
| 0 | 8.57e-4 | 6.19e-5 | 13.9 (13.4 to 14.4) | advantage persists |
| 0.1 (primary) | 3.070e-3 | 2.015e-3 | 1.52 (1.46 to 1.59) | tie |
| 0.3 | 2.074e-2 | 1.758e-2 | 1.18 (1.13 to 1.23) | tie |

Noise of standard deviation 0.1, which equals the smallest task amplitude and is 2% of the largest, shrinks the advantage from 13.9-fold to 1.52-fold.

## Mechanism: mixed

For fixed context positions, FuncAttn, Intention and Transolver as implemented are linear in the context values (float64 linearity error at most 9.1e-12, limit 1e-3). For such a model the expected error is MSE(sigma) = MSE(0) + sigma^2 g, where the noise gain g is the squared Frobenius norm of the Jacobian of the 200 predictions with respect to the K context values, divided by 200. Mean gain over the first 500 episodes per K:

| K | FuncAttn | Intention | Intention / FuncAttn |
|---|---|---|---|
| 5 | 0.889 | 1.211 | 1.36 |
| 10 | 0.437 | 0.499 | 1.14 |
| 20 | 0.199 | 0.226 | 1.13 |
| 40 | 0.092 | 0.109 | 1.18 |

- Pooling (H1) needed FuncAttn's log-log slope of gain over K to be lower than Intention's by more than 0.5. The slopes are -1.093 for FuncAttn and -1.158 for Intention, so FuncAttn's is higher by 0.065. Its gain at K = 20 is below Intention's, the only H1 prediction met (1 of 3).
- Amplification (H2) needed FuncAttn's gain above Intention's at all four K. It is below at 4 of 4, so neither H2 prediction was met (0 of 2).

Both readouts pass the noise through at nearly the same gain, and both gains fall roughly as 1/K. On this evidence FuncAttn's readout neither pools the noise in its softmax over points (H1) nor amplifies it in its 8 x 8 ridge solve (H2). As sigma grows the noise term dominates and R approaches the gain ratio: at sigma 0.3 and K = 20, R is 1.18 against a gain ratio of 1.13. The measured gains match how the error grows with sigma: the curvature of mean error in sigma divided by the Jacobian gain was 0.91 to 1.03 in 12 of 12 model and K pairs (`separately implemented local validation`).

## Secondary measures

- S1, all 20 cells (K = 5, 10, 20, 40 by sigma 0, 0.01, 0.03, 0.1, 0.3): the advantage persisted in 15, tied in 5, reversed in 0 and was inconclusive in 0. The ties are K = 10 at sigma 0.3, and K = 20 and K = 40 at sigma 0.1 and 0.3. At sigma 0.1, R is 15.0 at K = 5, 2.67 at K = 10, 1.52 at K = 20 and 1.63 at K = 40.
- S2: the gain table and slopes above. Transolver's slope is -0.462.
- S3: the ordering FuncAttn, Intention, Attention, Transolver (best first) held in 20 of 20 cells. The attention discrepancy below applies to Attention's place in it.
- S4: at sigma 0.1, FuncAttn's mean error was 2.40, 2.10, 1.95 and 1.96 times that of least squares on sin(x) and cos(x) at K = 5, 10, 20 and 40, and Intention's was 36.1, 5.59, 2.97 and 3.20 times. That estimator knows the two-parameter task family exactly, so it is a floor, not a control.
- S5: the sign test above. 1,799 of 2,000 episodes passed the 0.05 log10 discordance floor (the minimum was 200).
- S7: the cohort's noise-free means were within a factor of 2 of the development slice in 16 of 16 model and K pairs (ratios 0.856 to 1.397).
- S6, seed replication: unrun (see Unrun).

## Baseline and its discrepancy

Before the extension we trained the authors' four models once at seed 0 and evaluated them with the paper's protocol (`plot_fig2.py`, 1,000 episodes per K, K = 5 to 40 in steps of 5). These numbers carry the label `actual local execution`. The paper gives this result only as a log-scale plot with no error bars and no seed count, and its values were read from the figure's vector source (BASELINE_FIDELITY.md, Reported).

- The ordering check passed at 8 of 8 K (FuncAttn below Intention below the better of Attention and Transolver at K = 10 to 40, and FuncAttn below twice Intention at K = 5). Transolver matched the paper's curve within 8% at every K. FuncAttn's noise-free error at K = 20 was 12.6 times lower than Intention's, against about 45 in the figure. That fits the text's "one order of magnitude lower than Intention".
- Our softmax-attention baseline had 3.9 to 10 times lower error than the paper's curve from K = 10 on. On our run the gap from attention to FuncAttn at K = 40 is 30 times (about 1.5 orders of magnitude), where the text says up to three orders of magnitude, and FuncAttn with five observations (MSE 5.43e-3) did not beat attention with forty (1.68e-3). Intention at K = 5 was 18 times worse than the paper's curve.
- We read the baseline gaps as differences in setup: one training seed, a CPU run in float32, and the released code's layer widths where the paper's Table 8 lists others (value and decoder widths of 128 in the table, 256 in the code). One training run cannot tell which of these, or the seed, explains the attention curve.

The extension compares only FuncAttn and Intention, and that pair passed its checks (ordering at every K, Intention / FuncAttn = 12.6 at K = 20 against a required 10). Its noise-free margin is smaller on our checkpoints than in the figure, so checkpoints closer to the paper's could keep a larger margin under noise. We did not test that.

## How the result was checked

- Seal: protocol, runners, code, the authors' files, tests, lockfiles, the four seed-0 checkpoints and the development-slice output (23 files) were sealed before any evaluation with noise (`results/freeze.json`, `results/exposure-ledger.md`). `prt check-seal` passed before and after the run.
- Run of record: `results/extension/`, 2026-12-01 08:46:02 to 08:51:14 IST. Evaluation 306.9 s and analysis 5.9 s, both exit 0 with empty stderr. Non-finite predictions: 0 in 100 of 100 method and cell pairs.
- Validator: `validate/validate_extension.py`, written from PROTOCOL.md and the raw outputs before any producer code was read, imports nothing from `src/` or `scripts/`. It passed 23 of 23 checks and rejected 11 of 11 planted corruptions. It regenerated the cohort from the Data section and matched the per-K episode sha256 at 4 of 4 K (K = 40 prefix `4967677e63f5`). Its recomputed cell means (100), ratios with bootstrap bounds (20 cells), categories, gains, slopes and mechanism verdict equal `analysis.json`.
- Clean rerun: a fresh environment built from the lockfile without the uv cache, a cleared subprocess environment and a new directory `results/rerun-1/` (09:24:05 to 09:28:49 IST, evaluation 272.2 s, analysis 11.5 s). 200,000 of 200,000 per-episode values and all Jacobian gains were bit-identical (`results/rerun.json`: matched, 0 differences). It reused the sealed checkpoints and did not retrain.

## Precision floor

The discriminating-power check, run before the seal on the noise-free development slice, put the minimum detectable effect for R at 2,000 episodes at a factor of 1.044 (80% power, two-sided 0.05), or 1.136 if the spread triples under noise. The primary interval, 1.460 to 1.590, crosses neither 2 nor 1/2, and the design resolves factors far smaller than the margin. So the result is a tie, not inconclusive.

## What failed

- Both hypotheses. H1 met 1 of 3 predictions and H2 met 0 of 2, and the mechanism verdict is mixed.
- Three validator thresholds fixed before the validator's first run failed on the clean data (Intention's quadratic residual, a per-episode curvature correlation, and Transolver's pairing correlation of 0.142). Each was revised once, with old value, new value and reason in `results/extension-validation.json` (`threshold_revisions`).
- Intention's float32 per-episode error is not exactly quadratic in sigma: median deviation 9.2e-5 to 5.0e-4 of the episode's largest error, maximum 2.7e-2 at K = 40. The float64 linearity check (9.1e-12) does not describe the float32 evaluation. Intention's cell means are consistent with its gain (curvature over gain 0.96 to 1.03).
- Report text: 108 of 109 numbers in `results/RUNS.md` match the raw outputs. The exception is the K = 40 hash prefix, written there as `4967677e62f5` where `eval/meta.json` has `4967677e63f5`. RUNS.md was not edited.
- The first baseline launch crashed before any training while hashing a `__pycache__` directory. It is kept in `results/failed/baseline-dev-attempt1/`.

## Limits

- One training seed per model, so the intervals leave out training-seed variation.
- The models were trained on noise-free context. A model trained with noise in its context might learn to pool. This study does not test that.
- One task family (the paper's sinusoids), noise only on the context values and not on the positions, five noise levels and four values of K.
- The factor-of-2 margin was set before the run. Read with no margin, the primary says FuncAttn's error is lower by a factor of 1.52 (1.46 to 1.59).
- One laptop CPU, float32, 8 torch threads.

## Unrun

- S6, seed replication: FuncAttn and Intention retrained at training seeds 1 and 2, then evaluated on the same cohort at sigma 0 and 0.1. About 45 minutes of wall time (PROTOCOL.md, Costs). It did not fit in the time box. Command: `cd <workspace>/toolkit && python3 -m prt heavy -- ./environment/.venv/bin/python ./scripts/run_seed_replication.py`
- Training was not rerun. The clean rerun reran the evaluation from the sealed checkpoints.

## Evidence

Run of record `results/extension/` (`analysis.json`, `eval/per-episode.json.gz`, `eval/meta.json`, `MANIFEST.sha256`). Validation `results/extension-validation.json`. Rerun `results/rerun.json` and `results/rerun-1/`. Baseline `results/baseline-dev/` and BASELINE_FIDELITY.md. Run notes `results/RUNS.md`. Every claim with its label and pointers: CLAIMS.md and claims.json.
