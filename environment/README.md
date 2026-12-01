# Environment

One uv project pins everything the study imports: Python 3.11, torch 2.15.0, numpy 2.4.6 and pytest 9.2.0.

## Set up on a fresh machine

Needs Python 3.11 and uv (0.11 or later). From the package root:

```
cd environment
uv sync --frozen --python python3.11
```

`--frozen` installs exactly what `uv.lock` lists and fails instead of re-resolving. To share a wheel cache between projects, set `UV_CACHE_DIR` first.

## Check it

```
environment/.venv/bin/python -c "import torch, numpy; print(torch.__version__, numpy.__version__)"
environment/.venv/bin/python -m pytest -q tests
```

The first command should print `2.15.0 2.4.6`.

## Notes

- The study runs on the CPU. torch picks its own thread count; the runners set it explicitly and record it, because float32 sums can differ in the last bits across thread counts.
- The lockfile is universal, so it also lists the Linux CUDA wheels torch uses on other platforms; on macOS they are never installed.
- Heavy runs on the shared laptop go through `cd ../../toolkit && python3 -m prt heavy -- <command>`.
