"""Evaluation cohort and analysis constants fixed by PROTOCOL.md. Changing any value breaks the seal."""

CHECKPOINT_DIR = "results/baseline-dev/checkpoints"
TRAIN_SEED = 0
REPLICATION_SEEDS = (1, 2)

COHORT_BASE_SEED = 5521  # episode generator seed for K is COHORT_BASE_SEED * 100 + K; never used before the seal
K_GRID = (5, 10, 20, 40)
SIGMAS = (0.0, 0.01, 0.03, 0.1, 0.3)
EPISODES = 2000
JACOBIAN_EPISODES = 500
LINEARITY_EPISODES = 20
M = 200
THREADS = 8

PRIMARY = {"K": 20, "sigma": 0.1, "numerator": "Intention", "denominator": "FuncAttn"}
TIE_FACTOR = 2.0
BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 20261201
NONFINITE_LIMIT = 0.01
LINEARITY_LIMIT = 1e-3
SIGN_TEST_MIN_LOG10_GAP = 0.05
SIGN_TEST_MIN_PAIRS = 200

LINEAR_IN_CONTEXT_VALUES = ("Intention", "Transolver", "FuncAttn")
