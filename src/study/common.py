"""Paths, upstream imports, seeded episodes and checkpoint loading shared by the study scripts."""
import ast
import math
import os
import sys

PKG = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
UPSTREAM = os.path.join(PKG, "src", "upstream")
TOOLKIT = os.path.abspath(os.path.join(PKG, "..", "..", "toolkit"))
for p in (UPSTREAM, TOOLKIT):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from data import SineCfg, SineTask  # noqa: E402
from models import Attention, FuncAttn, Intention, Transolver  # noqa: E402

METHODS = ("Attention", "Intention", "Transolver", "FuncAttn")
TRAIN_NAME = {"Attention": "attention", "Intention": "intention", "Transolver": "transolver", "FuncAttn": "funcattn"}

# Constructors exactly as in upstream plot_fig2.py (the script behind Figure 2, bottom).
CONSTRUCTORS = {
    "Attention": lambda: Attention(d_model=256, num_heads=4),
    "Intention": lambda: Intention(latent_dim=1000, ridge=1e-4),
    "Transolver": lambda: Transolver(latent_dim=256, num_groups=8, init_param=False),
    "FuncAttn": lambda: FuncAttn(latent_dim=128, num_groups=8, ridge=1e-4, init_param=True),
}


def load_model(method, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = CONSTRUCTORS[method]()
    model.load_state_dict(state, strict=True)
    return model.eval()


def upstream_function(filename, name, namespace):
    """Compile one function from an upstream script without running the script's imports (plot_fig2 imports matplotlib)."""
    path = os.path.join(UPSTREAM, filename)
    with open(path) as f:
        tree = ast.parse(f.read())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), path, "exec"), namespace)
    return namespace[name]


def paper_mse_vs_K():
    return upstream_function("plot_fig2.py", "mse_vs_K", {"torch": torch, "F": F, "SineCfg": SineCfg, "SineTask": SineTask})


def make_episodes(seed, n, K, M=200):
    """n tasks from the paper's family; K context indices drawn from the M scored points; one standard normal draw per context point."""
    g = torch.Generator().manual_seed(seed)
    cfg = SineCfg()
    amp = torch.empty(n, dtype=torch.float64).uniform_(*cfg.amp_range, generator=g)
    phase = torch.empty(n, dtype=torch.float64).uniform_(*cfg.phase_range, generator=g)
    x = torch.empty(n, M, 1).uniform_(*cfg.x_range, generator=g)
    y = (amp[:, None, None] * torch.sin(x.double() - phase[:, None, None])).float()
    idx = torch.stack([torch.randperm(M, generator=g)[:K] for _ in range(n)])
    z = torch.randn(n, K, 1, generator=g)
    return {"seed": seed, "K": K, "M": M, "amp": amp, "phase": phase, "x": x, "y": y, "idx": idx, "z": z}


def context(ep, sigma=0.0):
    gather = ep["idx"].unsqueeze(-1)
    xc = torch.gather(ep["x"], 1, gather)
    yc = torch.gather(ep["y"], 1, gather) + sigma * ep["z"]
    return xc, yc


@torch.no_grad()
def predict(model, xc, yc, xq, batch=100):
    out = [model(xc[i:i + batch], yc[i:i + batch], xq[i:i + batch]) for i in range(0, xc.shape[0], batch)]
    return torch.cat(out)


@torch.no_grad()
def episode_mse(model, ep, sigma=0.0):
    """Per-episode MSE against the noise-free function at all M points (the plot_fig2 scoring set)."""
    xc, yc = context(ep, sigma)
    yhat = predict(model, xc, yc, ep["x"])
    return ((yhat - ep["y"]) ** 2).mean(dim=(1, 2)).double()


def family_ols(xc, yc, xq):
    """Least squares on sin(x) and cos(x): uses knowledge of the task family, so it is a reference floor, not a control."""
    xc, yc, xq = xc.double(), yc.double(), xq.double()
    D = torch.cat([torch.sin(xc), torch.cos(xc)], dim=-1)
    coef = torch.linalg.lstsq(D, yc).solution
    return torch.cat([torch.sin(xq), torch.cos(xq)], dim=-1) @ coef


def ols_episode_mse(ep, sigma=0.0):
    xc, yc = context(ep, sigma)
    yhat = family_ols(xc, yc, ep["x"])
    return ((yhat - ep["y"].double()) ** 2).mean(dim=(1, 2))


def log10(v):
    return math.log10(v) if v > 0 else float("-inf")
