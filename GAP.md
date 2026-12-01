# Gap analysis: few-shot sinusoid regression in Functional Attention

Paper: Xiao, Gao, Weber, Yang and Cremers, "Functional Attention: From Pairwise Affinities to Functional Correspondences", ICML 2026 (arXiv 2605.31559v1). Component: Section 5.1, Figure 2, Appendix C.1, Table 8. Code: FUNCATTN at commit e7daa0f, `Few-Shot-Regression/` (MIT).

## Demonstrated

- Task: each episode is one sine wave a sin(x - gamma) with a uniform in [0.1, 5], gamma uniform in [0, pi] and x uniform in [-6, 6]. A model sees K (x, y) pairs and predicts y at 200 points with no gradient update. Metric: MSE on those points, averaged over tasks.
- Result (Figure 2, bottom, digitized from the vector figure): with all four models trained at K = 32 for 50,000 Adam steps, FuncAttn has the lowest MSE at every K from 5 to 40. At K = 40 its MSE (2.8e-5) is 600 times lower than softmax attention and 1,240 times lower than Transolver; at K = 20 it is 45 times lower than Intention. At K = 5 the gap to Intention is a factor of 1.32.
- Stated mechanism (Section 5.1): attention "interpolates values through normalized affinities", FuncAttn "regresses spectral coefficients via least-squares", so it can generalize from sparse observations.
- Assumptions under which this was shown, from the paper and the code: observations carry no noise (`data.py` returns a sin(x - gamma) exactly); test tasks come from the training distribution; one training run per method (`train.py` default seed 0, no error bars in the figure); the scored 200 points include the K context points (`plot_fig2.py`); the FuncAttn readout uses a fixed ridge lambda = 1e-4 inside `(1 - lambda) Kt Kt^T + lambda I`.

## Reproducible here

- The whole sinusoid experiment runs on this laptop with the authors' code. Measured on the Apple M4 Pro CPU at 10 threads (results/preflight/timing-default-threads.log, 40 timed steps per model): 3.0 ms per step for FuncAttn, 5.4 for Transolver, 9.9 for Attention and 23.5 for Intention, so 50,000 steps take about 2.5, 4.5, 8 and 20 minutes. Data are generated in code, so there is no download or data license.
- Not reproducible here: the six PDE benchmarks (A40 GPU, 500 epochs, Google Drive data with no stated license), RNA segmentation, AirfRANS, Burgers super-resolution and the runtime and memory curves (A40 hardware).

## Weakness

1. Noise-free contexts only. The FuncAttn readout solves a ridge least-squares problem with a fixed lambda of 1e-4. Proposition 4.5 bounds the layer's local Lipschitz constant by C1/lambda + C2/lambda^2, and Section 6 lists other regularizers as untried. A least-squares fit with almost no regularization is the classic case where observation noise gets amplified, yet the experiment that supports the mechanism claim never adds noise. Whether the 45x advantage over Intention survives noisy observations is not known.
2. One run per method with no spread, so "up to three orders of magnitude" rests on one trained network per method.
3. The tested model differs from the described one: the code normalizes the slice softmax over points (Eq. 9 normalizes over k), never projects queries onto a basis (Eq. 8 uses Phi), and uses k = 8 where the Figure 2 caption says 2.
4. Confounded baseline comparison: FuncAttn and Transolver share the slicing code but differ in width (128 against 256) and initialization (normal with std 0.01 against PyTorch default), not only in the readout.
5. The scored set contains the context points, which slightly favors models that interpolate their context.

## Prior work

- The paper itself: Section 5.1 and Appendix C.1 contain no noisy-observation experiment (all 26 pages read). The lambda study (Table 13, Figure 7) is on the Elasticity PDE benchmark and reports condition numbers and test error, not noise.
- Works citing the paper: Semantic Scholar listed two on 2026-12-01, HiPPO Functional Memory (arXiv 2610.24501, irregular time series) and ReDT (arXiv 2610.25517, multi-view reconstruction). From their abstracts, neither revisits the sinusoid experiment or tests FuncAttn under observation noise.
- Related in-context regression work studies noise for transformers on linear tasks: Akyurek et al. 2022 (arXiv 2211.15661) find trained in-context learners close to ridge regression and least squares, and Bai et al. 2023 (arXiv 2306.04637) construct a transformer that selects among algorithms in context and is nearly Bayes-optimal on noisy linear models with mixed noise levels. These concern standard transformers on linear regression, not a fixed-ridge readout over learned slice tokens. Garnelo and Czarnecki 2023 (arXiv 2305.10203) introduce Intention, the least-squares baseline here; its abstract does not mention observation noise and I did not read its full text.
- The general fact that near-unregularized least squares can amplify noise is textbook. What is untested is how it plays out for FuncAttn's specific readout, where the slice softmax averages the context values before the solve.

## Outcomes

Primary condition: context noise with standard deviation 0.1 added to the observed y values, K = 20, authors' recipe at training seed 0, MSE against the noise-free function.

- Useful, either direction: the 95% interval for the MSE ratio Intention / FuncAttn lies above 2 (the advantage survives noise) or below 1/2 (noise reverses it), together with a measured noise gain per method across K that tells the pooling account from the amplification account (IDEAS.md).
- Tie: the interval lies inside [1/2, 2]. That would mean noise at this level erases a 45x noise-free advantage, which limits the paper's claim to noise-free observations.
- Failure: the baseline ordering does not reproduce (BASELINE_FIDELITY.md T1 or T2 fails for FuncAttn and Intention), the interval straddles a category boundary (inconclusive), or more than 1% of episodes give non-finite predictions for either model.
