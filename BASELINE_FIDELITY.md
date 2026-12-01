# Baseline fidelity: few-shot sinusoid regression (Figure 2, bottom)

The sections Reported, Ours and Tolerance were written on 2026-12-01 before any baseline training or evaluation ran. Verdict is filled after the run.

## Reported

Source: Xiao, Gao, Weber, Yang and Cremers, "Functional Attention: From Pairwise Affinities to Functional Correspondences", ICML 2026, arXiv 2605.31559v1. Section 5.1 (p. 6), Figure 2 (bottom), Appendix C.1 and Table 8 (p. 19).

The paper gives the result only as a log-scale plot, one curve per method, no error bars and no seed count. The values below were read from the plotted vertices of the vector source file `figure/figure7.pdf` (private/notes/figure2-bottom-digitized.txt), not from a released table. Mean squared error on the query points, averaged over tasks, models trained at K = 32:

| K | 5 | 10 | 15 | 20 | 25 | 30 | 35 | 40 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Attention | 1.59e+00 | 4.02e-01 | 1.39e-01 | 6.91e-02 | 4.28e-02 | 2.72e-02 | 1.99e-02 | 1.69e-02 |
| Intention | 1.40e-02 | 3.93e-03 | 2.24e-03 | 1.57e-03 | 1.14e-03 | 1.02e-03 | 8.87e-04 | 8.20e-04 |
| Transolver | 1.47e+00 | 4.26e-01 | 1.71e-01 | 1.01e-01 | 6.65e-02 | 4.84e-02 | 4.23e-02 | 3.49e-02 |
| FuncAttn | 1.06e-02 | 3.79e-04 | 5.09e-05 | 3.47e-05 | 3.06e-05 | 3.03e-05 | 2.95e-05 | 2.82e-05 |

Text claims tied to this figure: errors "up to three orders of magnitude lower than vanilla attention and Transolver, and one order of magnitude lower than Intention", and FuncAttn "achieves lower error with only five observations than the scaled dot-product attention with forty observations". From the digitized values: Attention / FuncAttn = 600 and Transolver / FuncAttn = 1,240 at K = 40; Intention / FuncAttn = 45 at K = 20 and 1.32 at K = 5.

## Ours

- Code: the authors' `Few-Shot-Regression` files at FUNCATTN commit e7daa0f (MIT), copied unmodified into `src/upstream/` with the LICENSE. Models, data sampler, optimizer (Adam with cosine annealing over 50,000 steps), loss and per-model settings come from `train.py` `DEFAULT_CONFIGS` at K = 32, batch 8, 200 query points.
- Hardware: Apple M4 Pro CPU, torch 2.15.0, float32. The code picks CUDA when present; the paper does not say which device ran this experiment.
- Process layout: each model trains in its own process, with `torch.manual_seed(0)`, `random.seed(0)` and `np.random.seed(0)` set before the model is built, as `train.py` does. Upstream `train.py` trains the models one after another in one process, so each model's random stream there depends on the models trained before it; here it does not. The paper does not give the command or model order the authors used, so the authors' exact random stream cannot be recovered either way. Torch thread counts are fixed per process (Intention 6, Attention 3, Transolver 2, FuncAttn 2) and recorded.
- Reported models only: Attention, Intention, Transolver, FuncAttn. The fifth config in `train.py` (`linear_attention`) is not in the paper and is not trained.
- Evaluation A, paper protocol (the tolerance applies to this one): upstream `plot_fig2.mse_vs_K` with the `plot_fig2.py` constructors, `torch.manual_seed(42)` and `random.seed(42)` set once, methods evaluated in the script's order, K = 5 to 40 in steps of 5, 1,000 episodes per K, 200 points per task with the K context points drawn from the scored 200. One change: checkpoints load with `strict=True` instead of `strict=False`, so a constructor mismatch raises an error instead of passing silently.
- Evaluation B, paired development slice (not used for the tolerance): the same four checkpoints on episodes from our own generator with development seed 1001, identical tasks and context draws for every method, per-episode MSE kept. It feeds the discriminating-power check.
- Also recorded, not used for the tolerance: the upstream end-of-training `eval_mse` (200 episodes, K = 5, 10, 20, 40, context and queries drawn independently).
- Table 8 lists widths and heads that differ from the code (Attention value encoder and decoder 128 against 256 in code, Transolver 128 against 256, Intention 8 heads against 4). We follow the released code.

## Tolerance

Stated before running. The paper is a single unseeded run read off a plot, so the tolerance targets the ordering and the headline ratios first and the magnitudes second.

- T1, ordering: at every K from 10 to 40, FuncAttn < Intention < min(Attention, Transolver). At K = 5, FuncAttn < 2 x Intention (the paper's gap there is a factor of 1.32).
- T2, headline ratios: at K = 40, Attention / FuncAttn >= 100 and Transolver / FuncAttn >= 100; at K = 20, Intention / FuncAttn >= 10; FuncAttn at K = 5 below Attention at K = 40.
- T3, magnitudes: |log10(ours / paper)| <= 0.5 (within a factor of 3.16) for at least 24 of the 32 method and K points.
- Decision: all three pass means "within tolerance". If T1 and T2 pass and T3 fails, the ordering is reproduced but the magnitudes are not; the extension may proceed on our checkpoints and every baseline number we report carries the discrepancy. If T1 or T2 fails for the FuncAttn and Intention pair, the extension as designed depends on a gap we did not reproduce: stop, record it here, and redesign before the seal.

## Verdict

Run 2026-12-01, 08:01 to 08:32 IST (`scripts/run_baseline.py` through `prt heavy`; every call returned 0; record in `results/baseline-dev/run-record.json`, one gzip receipt per call in `results/baseline-dev/receipts/`). Training wall time per model: Intention 1,832 s, Attention 897 s, Transolver 532 s, FuncAttn 302 s, with another heavy job sharing the CPU for the last part of the Intention run. Evaluation A took 28.5 s and evaluation B 8.9 s. A first launch crashed before any training (it tried to hash a `__pycache__` directory); it is kept in `results/failed/baseline-dev-attempt1/`.

Evaluation A, paper protocol, MSE (`results/baseline-dev/eval-paper.json`, sha256 5a9a5e92da88fc080f27fc2121a6b762a691cad27b17c5a5c0b8882b7cfc5cca):

| K | 5 | 10 | 15 | 20 | 25 | 30 | 35 | 40 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Attention | 8.36e-01 | 1.03e-01 | 2.84e-02 | 1.07e-02 | 4.57e-03 | 2.86e-03 | 2.14e-03 | 1.68e-03 |
| Intention | 2.56e-01 | 6.50e-03 | 1.57e-03 | 8.17e-04 | 5.69e-04 | 5.19e-04 | 4.85e-04 | 5.00e-04 |
| Transolver | 1.38e+00 | 3.93e-01 | 1.62e-01 | 9.57e-02 | 6.70e-02 | 4.85e-02 | 4.25e-02 | 3.40e-02 |
| FuncAttn | 5.43e-03 | 1.56e-04 | 7.94e-05 | 6.49e-05 | 5.95e-05 | 6.02e-05 | 5.77e-05 | 5.53e-05 |

Ours divided by the paper's digitized value:

| K | 5 | 10 | 15 | 20 | 25 | 30 | 35 | 40 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Attention | 0.53 | 0.26 | 0.20 | 0.16 | 0.11 | 0.11 | 0.11 | 0.10 |
| Intention | 18.32 | 1.65 | 0.70 | 0.52 | 0.50 | 0.51 | 0.55 | 0.61 |
| Transolver | 0.94 | 0.92 | 0.95 | 0.95 | 1.01 | 1.00 | 1.01 | 0.97 |
| FuncAttn | 0.51 | 0.41 | 1.56 | 1.87 | 1.95 | 1.99 | 1.96 | 1.96 |

Checks (`results/baseline-dev/verdict.json`):

- T1 ordering: pass at all 8 values of K. FuncAttn < Intention < min(Attention, Transolver) at K = 10 to 40, and FuncAttn < 2 x Intention at K = 5.
- T2 headline ratios: 2 of 4 pass. Transolver / FuncAttn at K = 40 is 614 (needs 100; paper 1,240) and Intention / FuncAttn at K = 20 is 12.6 (needs 10; paper 45). Attention / FuncAttn at K = 40 is 30 (needs 100; paper 600), and FuncAttn at K = 5 (5.43e-3) is not below Attention at K = 40 (1.68e-3).
- T3 magnitudes: 24 of 32 points within a factor of 3.16, exactly the threshold. The 8 points outside are Attention at K = 10 to 40, where ours is 3.9 to 10 times lower than the paper's curve, and Intention at K = 5, where ours is 18 times higher.

Verdict: discrepancy in the headline ratios that involve softmax attention. With the authors' code and settings, our softmax-attention baseline is 3.9 to 10 times more accurate than the paper's curve from K = 10 on, so two of the paper's text claims do not hold on our run: the gap to attention at K = 40 is 30x (about 1.5 orders of magnitude, not three), and FuncAttn with five observations does not beat attention with forty. Transolver matches the paper within 8% at every K. One training run cannot tell whether the paper's attention curve comes from a different configuration (Table 8 lists value and decoder widths of 128, the code 256), a different seed, or an unlucky run.

Decision under the pre-stated rule: the T1 and T2 checks for the FuncAttn and Intention pair pass (ordering at every K; ratio 12.6 at K = 20), so the extension, which compares exactly that pair, proceeds on our seed-0 checkpoints. Two caveats travel with every result that uses them: the FuncAttn advantage over Intention is smaller on our run than in the paper (12.6x against 45x at K = 20; 8.6x to 10.1x from K = 25 to 40 on the paired development slice), and Intention at K = 5 is 18 times worse than the paper's curve.

Evaluation B, paired development slice (`results/baseline-dev/eval-paired.json`, 1,000 episodes per K, base seed 1001) agrees with evaluation A: Intention / FuncAttn is 13.2 at K = 20 with a bootstrap 95% interval of [12.6, 13.7]. It feeds the discriminating-power check below.

## Discriminating-power check

Run on evaluation B only, noise-free context (`src/study/power_check.py`, output `results/baseline-dev/power-check.json`, sha256 d8ce6ae3a4052eebd2ebbd1cbb69a705ddc27cad755e0ea053c4c24c826fc2e7). Noisy conditions were not looked at.

- Ordering: at all 8 values of K, both adjacent gaps in the paper's ordering (Intention over FuncAttn, and the better of Attention and Transolver over Intention) are resolved at the planned 2,000 episodes per K; the projected 95% half-widths are 0.007 to 0.23 in log10 against observed gaps of 0.51 to 1.70 in log10.
- Primary endpoint, using the K = 20 noise-free cell as a stand-in: the standard error of log10 R projected to 2,000 episodes is 0.0066, so the minimum detectable effect at 80% power and two-sided 0.05 is a factor of 1.044, or 1.136 if the spread triples under noise. Both are far inside the decision margin of a factor of 2.
- Discordant pairs: 1,000 of 1,000 development episodes differ by more than 0.05 in log10 between the two models, against a floor of 200.
- Heavy tails: at K = 5 the worst 5% of episodes carry 91% of FuncAttn's total error and 70% of Intention's, which is why the K = 5 interval is wide ([22, 98]); at K = 20 the shares are 20% and 21%. The primary cell is K = 20.

Result: the design can show the paper's ordering and resolve the endpoint at 2,000 episodes per K, so it is kept unchanged.

Correction, 2026-12-01 (audit finding A1): the attention range above was first printed as 3.8 to 10. `results/baseline-dev/verdict.json` gives 3.895 to 10.067 (Attention at K = 10 and above), so it now reads 3.9 to 10. No other number changed.
