# Extension ideas

Costs use the measured step times in GAP.md (50,000 steps: FuncAttn about 2.5 minutes, Intention about 20 at 10 threads).

## Candidates

1. Context noise on the trained models (chosen). Add Gaussian noise to the observed y values at test time and compare FuncAttn with Intention, Attention and Transolver. Mechanism: a ridge solve with lambda = 1e-4 can amplify noise, while the slice softmax averages context values before the solve. Cost: evaluation only, about one minute per noise level on the seed-0 checkpoints.
2. Readout swap at matched width and initialization. A 2 x 2 design: least-squares or softmax readout, crossed with the FuncAttn settings (width 128, normal init with std 0.01) or the Transolver settings (width 256, default init). It separates the readout from the width and init confounds in the paper's FuncAttn against Transolver comparison. Cost: four trainings per seed, about 15 minutes.
3. The model as written in the paper. Train FuncAttn with the slice softmax over k (Eq. 9) and with a query basis Phi (Eq. 8), against the code's version. It tests whether the reported curve depends on the departures from the equations. Cost: two or three FuncAttn trainings per seed, about 3 minutes each.
4. Number of slices k from 2 to 32 (the caption says 2, the code uses 8), scored on in-family tasks and on frequency-shifted sines. It tests the compression ratio k/n that Section 6 says is not connected to approximation error. Cost: five FuncAttn trainings per seed.
5. Seed spread of the ordering. Retrain all four models at 3 to 5 seeds and report the spread of the "three orders of magnitude" claim. Cost: about 35 minutes per seed, mostly Intention.
6. Out-of-family tasks on the trained models: frequencies other than 1, amplitudes above 5, queries outside [-6, 6]. Cost: evaluation only. Weakly linked to the stated mechanism, because every learned model is expected to fail outside its training family.
7. Training with noisy contexts, so each model can learn its own noise handling (FuncAttn can shrink its feature norms, which raises its effective ridge). Cost: retraining all four models per noise level.

## Novelty check

About ten minutes of searching on 2026-12-01: arXiv API title and abstract queries (saved in private/novelty/arxiv-search.json) and the Semantic Scholar citation list of arXiv 2605.31559 (private/novelty/s2-citations.json). Closest work found:

| Work | Link | What it covers | Overlap with candidate 1 |
|---|---|---|---|
| Garnelo and Czarnecki 2023, Intention | https://arxiv.org/abs/2305.10203 | Least-squares key-value-query module, the Intention baseline | Abstract does not mention observation noise; full text not read |
| Akyurek et al. 2022 | https://arxiv.org/abs/2211.15661 | Trained in-context learners on linear regression match ridge regression and least squares | Noise studied for transformers on linear tasks, not for slice-token least-squares readouts |
| Bai et al. 2023, Transformers as Statisticians | https://arxiv.org/abs/2306.04637 | Transformers that select algorithms in context; one construction is nearly Bayes-optimal on noisy linear models with mixed noise levels | Same as above |
| Garg et al. 2022 | https://arxiv.org/abs/2208.01066 | In-context learning of simple function classes | Abstract does not cover FuncAttn or this task |
| Kim et al. 2019, Attentive Neural Processes | https://arxiv.org/abs/1901.05761 | Attention for meta-regression on 1-D functions | Attention-based regression, no least-squares readout |
| Does Transolver really need a Transformer? (2026) | https://arxiv.org/abs/2609.32525 | On 3D fluid benchmarks, replacing Transolver's token attention with a constant linear map leaves accuracy unchanged; slicing carries the effect | Relevant to candidate 2 (readout swap), not to noise |
| HiPPO Functional Memory (2026), cites FuncAttn | https://arxiv.org/abs/2610.24501 | Functional-memory attention for irregular time series with a Gram-based readout | Abstract does not revisit the sinusoid task or test FuncAttn under noise |
| ReDT (2026), cites FuncAttn | https://arxiv.org/abs/2610.25517 | Basis tokens for high-resolution multi-view reconstruction | Unrelated task |

I found no work that measures FuncAttn's sinusoid advantage under noisy observations. Most rows above were checked at the abstract level only, so a full-text overlap cannot be ruled out. The idea that least squares with little regularization amplifies noise is standard. The open question is the size and direction of the effect for this readout.

## Chosen hypothesis

Candidate 1, context noise, tested on the authors' recipe.

Mechanism. For fixed context positions, the FuncAttn, Intention and Transolver predictions are linear in the context values y_c (read from `models.py`), so with zero-mean noise of standard deviation sigma on y_c, the expected MSE is MSE(sigma) = MSE(0) + sigma^2 g, where g is the mean squared norm of the Jacobian of the predictions with respect to y_c (the noise gain). Two accounts predict different g:

- Pooling. FuncAttn's slice softmax runs over the context points, so each of its 8 slice values is a weighted mean of several noisy y values before the ridge solve. If the slices spread their weight, the noise reaching the solve shrinks as K grows, so g for FuncAttn falls roughly as 1/K. Intention solves over the raw K points with a ridge of about 1e-4, which nearly interpolates the noise, so its g stays roughly flat in K. Prediction: FuncAttn keeps an advantage under noise.
- Amplification. With lambda = 1e-4 and nearly redundant slice tokens, the 8 x 8 slice Gram matrix is ill-conditioned and the solve multiplies the noise (the 1/lambda^2 term of Proposition 4.5). Prediction: FuncAttn's g exceeds Intention's and the advantage reverses.

Primary endpoint: the ratio R of mean MSE, Intention over FuncAttn, at sigma = 0.1 and K = 20, MSE measured against the noise-free function. Under the paper's noise-free conditions R is about 45. Distinguishable outcomes: R above 2 with the 95% interval above 2 supports pooling; R below 1/2 with the interval below 1/2 supports amplification; an interval inside [1/2, 2] is a tie, meaning the advantage is erased; anything else is inconclusive. The noise gain g per method at K = 5, 10, 20 and 40 is the mechanism check. Pooling predicts a log-log slope near -1 for FuncAttn and near 0 for Intention; amplification predicts a larger g for FuncAttn at every K.

Why this candidate: it tests the stated mechanism directly in the condition the paper leaves out, both outcomes are informative, it reuses the baseline checkpoints, and its evaluation costs minutes. Its main limit: the models never saw noise during training (candidate 7 is the follow-up), and the primary uses one trained network per method. A secondary replication at training seeds 1 and 2 addresses the second limit if time allows.
