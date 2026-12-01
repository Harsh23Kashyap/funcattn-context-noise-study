"""Run guards: a sealed protocol must be intact, and an output directory must be new."""
import os
import sys

import common  # noqa: F401  (adds the toolkit to sys.path)
from prt.integrity import check_seal


def require_seal(pkg=common.PKG, seal="results/freeze.json"):
    if not os.path.exists(os.path.join(pkg, seal)):
        sys.exit(f"no seal at {seal}: run prt seal before the extension")
    changed = check_seal(pkg, seal)
    if changed:
        sys.exit("seal broken, refusing to run: " + "; ".join(changed))


def new_dir(path):
    if os.path.exists(path):
        sys.exit(f"refusing to overwrite existing results in {path}")
    os.makedirs(path)
    return path
