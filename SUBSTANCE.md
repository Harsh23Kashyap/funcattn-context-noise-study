# Substance: study-004

## What an expert learns

On the paper's sinusoid task, Gaussian noise of standard deviation 0.1 on the context values shrinks FuncAttn's error advantage over Intention at K = 20 from 13.9-fold to 1.52-fold (95% interval 1.46 to 1.59, 2,000 episodes, one training seed), because both readouts are linear in the context values and pass the noise through at nearly the same gain (Intention's is 1.13 to 1.36 times FuncAttn's, and both fall roughly as 1/K), so FuncAttn's readout neither pools the noise in its softmax over points nor amplifies it in its ridge solve.

## Strongest objection

The result comes from one training seed per model, and from models trained without noise. The interval covers task and noise sampling only; the seed replication (S6) that would cover training-seed variation is unrun, and a model trained with noisy context might learn to pool, which this study does not test. A second objection comes from the baseline: our noise-free gap at K = 20 is 12.6x against about 45x in the paper's figure, so checkpoints closer to the paper's could keep a larger margin under noise. We did not test that either. Against the objection that the factor-of-2 margin hides a real difference: the margin was fixed before any noisy evaluation, and the report gives the 1.52 factor, its interval and the sign test (1,378 of 1,799) beside the category.

## Auditor verdict

Accept (stage 17 re-check, 2026-12-01). The auditor recomputed the ratios, gains and slopes in the sentence above from the raw per-episode file: 13.9-fold without noise (C3), 1.52-fold at 2,000 episodes (C1), the gain ratio of 1.13 to 1.36 and slopes of -1.09 and -1.16 (C5). The interval (C1) and the curvature check (C6) are the validator's recomputations, read from its record. The result is a pre-registered tie with both targets missed, sealed before any noisy evaluation, checked by a separately written validator and reproduced bit for bit by a clean rerun of the evaluation. The auditor corrected one attribution in this sentence and in FINDINGS.md: amplification (H2) was predicted for the ridge solve, not for the softmax. The "because" rests on gains measured on one training seed per model; S6 is unrun, and the strongest objection above stands as written.
