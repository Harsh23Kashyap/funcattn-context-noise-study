# tests

`test_study.py` holds 17 pytest cases for the study code: the upstream files equal the commit's copies; episodes are deterministic; context values are scored points plus scaled noise; least squares on the task family is exact without noise; three models are linear in the context values; the Jacobian gain matches Monte Carlo noise; the ratio interval and categories; non-finite handling; the sign-test floor; the log-log slope; refusal to overwrite or to run on a broken seal; and the extension pipeline end to end on untrained models.

From the package root:

```
environment/.venv/bin/python -m pytest -q tests
```

Expected: `17 passed` (6.8 s on the office laptop, 2026-12-01).
