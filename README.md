# FuncAttn's lead when the context values carry noise

[Study website](https://harsh23kashyap.github.io/funcattn-context-noise-study/)

An independent study of "Functional Attention: From Pairwise Affinities to Functional Correspondences" (Xiao, Gao, Weber, Yang and Cremers, ICML 2026, arXiv 2605.31559v1). It is not affiliated with or endorsed by the authors. Built by Harsh Kashyap.

## The question

On the paper's few-shot sinusoid regression task (Section 5.1, Figure 2), FuncAttn has a much lower error than Intention, softmax attention and Transolver when the K context values are exact. Does that lead survive Gaussian noise on the context values? Two hypotheses were registered before any evaluation with noise: pooling (H1), where FuncAttn keeps a lead of more than a factor of 2, and amplification (H2), where its least-squares readout amplifies the noise and Intention ends up more than 2 times better.

## The finding

At noise of standard deviation 0.1 on K = 20 context points, Intention's mean squared error was 1.52 times FuncAttn's: R = 1.523, paired bootstrap 95% interval 1.460 to 1.590, over 2,000 episodes. The interval lies inside the factor-of-2 margin fixed before the run, so the protocol's category is a tie.

- Both pre-registered targets were missed: H1 needed the interval above 2, H2 needed it below 1/2.
- FuncAttn is still ahead in this cell: the interval excludes 1, and FuncAttn had the lower error in 1,378 of the 1,799 episodes where the two models differed by more than 0.05 in log10.
- Each model was trained at one seed, so the interval covers task and noise sampling only. The seed replication (S6) is unrun.

The control is Intention, the strongest baseline in Figure 2, trained by the authors' code with the same recipe and given the same context values in every episode. Same 2,000 episodes at K = 20:

| Noise sigma | Intention mean MSE | FuncAttn mean MSE | R (95% interval) | Category |
|---|---|---|---|---|
| 0 | 8.57e-4 | 6.19e-5 | 13.9 (13.4 to 14.4) | advantage persists |
| 0.1 (primary) | 3.070e-3 | 2.015e-3 | 1.52 (1.46 to 1.59) | tie |
| 0.3 | 2.074e-2 | 1.758e-2 | 1.18 (1.13 to 1.23) | tie |

Mechanism: mixed. FuncAttn and Intention pass the noise through at nearly the same Jacobian gain (Intention over FuncAttn 1.13 to 1.36 across K = 5 to 40), and both gains fall roughly as 1/K. H1 met 1 of 3 of its predictions and H2 met 0 of 2.

## What was reproduced, extended and built

- Reproduced: the four models of Figure 2 (bottom), trained once at seed 0 on a laptop CPU with the authors' released code and scored with the paper's protocol. The ordering check passed at 8 of 8 K and Transolver matched the paper's curve within 8% at every K. Our softmax-attention baseline had 3.9 to 10 times lower error than the paper's curve from K = 10 on, so the attention gap at K = 40 is 30 times rather than up to three orders of magnitude, and FuncAttn at K = 5 did not beat attention at K = 40. We read these gaps as differences in setup (one training seed, CPU float32, the released code's layer widths where the paper's Table 8 lists others), and one training run cannot tell which explains them. Details: BASELINE_FIDELITY.md and FINDINGS.md, Baseline and its discrepancy.
- Extended and measured: noise levels 0, 0.01, 0.03, 0.1 and 0.3 on the context values at K = 5, 10, 20 and 40 (20 cells), the exact Jacobian noise gain of each linear model, and secondary measures S1 to S5 and S7. The protocol was sealed before any model saw noise (`results/freeze.json`).
- Built: a static site (`website/`). It shows the result and the control on the first screen, one saved task with its noise levels, the ratio in all 20 cells, and a case bench over all 8,000 evaluated tasks where two methods can be compared and a case exported. `website/tools/check_case_export.py` checks an export against the run of record.

## Run it

Needs Python 3.11, uv 0.11 or later, Node with npm, and the `prt` toolkit beside this folder for the seal and manifest checks.

```
cd environment && uv sync --frozen --python python3.11 && cd ..
environment/.venv/bin/python -m pytest -q tests                      # 17 passed
environment/.venv/bin/python validate/validate_extension.py --out ../validation-check.json
python3 website/tools/check_case_export.py qa/exports/study-004-K10-task1234.json --selftest
cd website && npm ci && npm run build && npm run check && npm run preview
```

The run of record (about 5 minutes on 8 CPU threads) is `scripts/run_extension.py`. It writes `results/extension/` and refuses to overwrite it. To rerun the evaluation into a new folder, call the sealed scripts directly:

```
environment/.venv/bin/python src/study/eval_extension.py --out_dir results/rerun-2/eval
environment/.venv/bin/python src/study/analyze_extension.py --inputs results/rerun-2/eval/per-episode.json.gz --out results/rerun-2/analysis.json
python3 validate/compare_rerun.py --first extension --rerun rerun-2 --out ../rerun-2-compare.json
```

## Evidence labels

- `clean rerun`: the primary result and S1 to S5 and S7. A separately written validator recomputed them, and a clean rerun reproduced all 200,000 per-episode values bit for bit (it reran the evaluation from the sealed checkpoints, not the training).
- `separately implemented local validation`: the validator's own checks, such as the curvature-to-gain agreement (0.91 to 1.03 in 12 of 12 model and K pairs).
- `actual local execution`: the baseline numbers.
- `locally frozen`: the sealed protocol, code and checkpoints.
- `locally QA checked`: the site and its bench data.
- `unrun`: S6, seed replication.

Every claim with its label and evidence is in CLAIMS.md and claims.json.

## Limits

- One training seed per model, so the intervals leave out training-seed variation.
- The models were trained on noise-free context. A model trained with noise in its context might learn to pool. Not tested.
- One task family, noise on the context values only (not the positions), five noise levels, four values of K.
- The factor-of-2 margin was set before the run. With no margin, FuncAttn's error is lower by a factor of 1.52 (1.46 to 1.59).
- One laptop CPU, float32, 8 torch threads. The validator was written by the same model family as the producer code: a separate implementation, not an independent replication.

## Licenses and credits

Our code and text: MIT (`LICENSE`). `src/upstream/` holds five unmodified files from the authors' FUNCATTN repository (commit e7daa0f) under their MIT license. THIRD_PARTY_NOTICES.md credits the fonts, build tools and design-review method. DATA_AND_LICENSES.md covers data and licenses, and SOURCES.md lists every source with its version.
