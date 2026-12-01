# validate

Checks written apart from the producer code. None of these files imports anything from `src/` or `scripts/`.

- `validate_extension.py`: the separately implemented validator, written from PROTOCOL.md and the raw outputs in `results/extension/eval/` before any producer code was read. It rebuilds the cohort generator from PROTOCOL.md, Data. Run from the package root with `environment/.venv/bin/python validate/validate_extension.py --out <new file>`. The stage-10 record is `results/extension-validation.json`: 23 of 23 checks passed, 11 of 11 planted corruptions rejected, 36.5 s.
- `rerun_extension.py`: the clean rerun into `results/rerun-1/`, using the fresh environment `rerun-env/.venv`, a cleared process environment and no bytecode reads. It stops if `results/rerun-1/` exists, so a later rerun needs another directory (HANDOFF.md gives the commands).
- `compare_rerun.py`: compares a rerun with the run of record by PROTOCOL.md, Rerun tolerance (every cell mean MSE and R within 1e-4 in log10, the same category and mechanism verdict, identical cohort and checkpoint hashes). Arguments `--first extension --rerun <folder under results/> --out <file>`; `--dry` prints without writing.

The validator was written by the same model family as the producer code, in a separate context. It is a separate implementation, not an independent replication.
