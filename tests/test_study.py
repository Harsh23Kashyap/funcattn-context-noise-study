import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

PKG = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(PKG, "src", "study"))

import analyze_extension as ax  # noqa: E402
import common  # noqa: E402
import eval_extension as ex  # noqa: E402
import guard  # noqa: E402

UPSTREAM_SHA256 = {
    "data.py": "cb21ece43be2c1a4acbaad99db2eb8b728fda9c26798da762c0d2629e1fd29b4",
    "models.py": "1a57104ff7d085ee4b3c3ad52c7ede07e2fa15f846c0d8a0b5c2c6998e216da5",
    "trainer.py": "cbcdc7912c25314e02109dffbb23d62bd32cc40a6d3ee486ab6af10f515b44d0",
    "train.py": "53f619c07e9b47b7d5ce799b6bbea1d86609e4cad5350170ddafb2bbd5eb1764",
    "plot_fig2.py": "8c6b29a8951100ca92b05eccb476a54e10eff00421dea3f0d773f1c6f89bc7f9",
}


def test_upstream_files_are_the_commit_e7daa0f_copies():
    from prt.integrity import sha256_file
    for name, digest in UPSTREAM_SHA256.items():
        assert sha256_file(os.path.join(PKG, "src", "upstream", name)) == digest


def test_episodes_are_deterministic_and_seed_specific():
    a, b, c = common.make_episodes(7, 6, 5), common.make_episodes(7, 6, 5), common.make_episodes(8, 6, 5)
    for key in ("amp", "phase", "x", "y", "idx", "z"):
        assert torch.equal(a[key], b[key])
    assert not torch.equal(a["x"], c["x"])
    assert a["amp"].min() >= 0.1 and a["amp"].max() <= 5.0
    assert a["x"].min() >= -6.0 and a["x"].max() <= 6.0
    assert all(len(set(row.tolist())) == 5 for row in a["idx"])


def test_context_takes_scored_points_and_adds_scaled_noise():
    ep = common.make_episodes(3, 4, 6)
    xc, yc = common.context(ep, 0.0)
    for e in range(4):
        assert torch.equal(xc[e], ep["x"][e, ep["idx"][e]])
        assert torch.equal(yc[e], ep["y"][e, ep["idx"][e]])
    _, noisy = common.context(ep, 0.25)
    assert torch.allclose(noisy - yc, 0.25 * ep["z"])


def test_family_least_squares_is_exact_without_noise():
    ep = common.make_episodes(11, 50, 5)
    assert float(common.ols_episode_mse(ep, 0.0).max()) < 1e-12  # targets are stored in float32
    assert float(common.ols_episode_mse(ep, 0.1).mean()) > 1e-5


@pytest.mark.parametrize("method", ["FuncAttn", "Transolver", "Intention"])
def test_three_models_are_linear_in_context_values(method):
    torch.manual_seed(0)
    model = common.CONSTRUCTORS[method]().eval()
    assert ex.linearity_error(model, common.make_episodes(5, 4, 10), 4) < 1e-3


def test_jacobian_gain_matches_monte_carlo_noise():
    torch.manual_seed(1)
    model = common.CONSTRUCTORS["FuncAttn"]().eval()
    ep = common.make_episodes(9, 1, 8)
    g = ex.jacobian_gain(model, ep, 1)[0]
    xc, _ = common.context(ep)
    gen = torch.Generator().manual_seed(2)
    z = torch.randn(4000, 8, 1, generator=gen)
    with torch.no_grad():
        f = model(xc.expand(4000, 8, 1), z, ep["x"].expand(4000, 200, 1))
    mc = float((f.double() ** 2).sum(dim=(1, 2)).mean() / 200)
    assert abs(mc - g) / g < 0.1


def test_ratio_interval_and_categories():
    rng = np.random.default_rng(0)
    den = rng.lognormal(size=2000)
    assert ax.category(*ax.ratio_ci(3 * den, den, resamples=500)["ci95"]).startswith("denominator better")
    assert ax.category(*ax.ratio_ci(den / 3, den, resamples=500)["ci95"]).startswith("numerator better")
    assert ax.category(*ax.ratio_ci(den, den, resamples=500)["ci95"]).startswith("tie")
    assert ax.category(1.5, 2.5) == "inconclusive"
    num = 5 * den * rng.lognormal(sigma=0.3, size=2000)
    r = ax.ratio_ci(num, den, resamples=2000)
    assert r["ci95"][0] < r["ratio"] < r["ci95"][1]


def test_nonfinite_values_are_counted_and_replaced():
    a, n = ax.clean([1.0, float("nan"), 3.0, float("inf")])
    assert n == 2 and a.tolist() == [1.0, 3.0, 3.0, 3.0]


def test_sign_test_needs_enough_discordant_pairs():
    assert ax.sign_test([1.0] * 50, [1.0] * 50)["status"].startswith("uninformative")
    res = ax.sign_test([2.0] * 300, [1.0] * 300)
    assert res["denominator_wins"] == 300 and res["p_two_sided"] < 1e-50


def test_loglog_slope():
    assert abs(ax.loglog_slope([5, 10, 20, 40], [8.0, 4.0, 2.0, 1.0]) + 1) < 1e-12


def test_new_dir_refuses_to_overwrite(tmp_path):
    target = tmp_path / "run"
    guard.new_dir(str(target))
    with pytest.raises(SystemExit):
        guard.new_dir(str(target))


def test_seal_guard_refuses_missing_or_broken_seal(tmp_path):
    with pytest.raises(SystemExit):
        guard.require_seal(str(tmp_path))
    from prt.integrity import seal
    (tmp_path / "PROTOCOL.md").write_text("sealed text\n")
    seal(str(tmp_path), ["PROTOCOL.md"])
    guard.require_seal(str(tmp_path))
    (tmp_path / "PROTOCOL.md").write_text("edited after the seal\n")
    with pytest.raises(SystemExit):
        guard.require_seal(str(tmp_path))


def test_training_script_refuses_to_overwrite(tmp_path):
    cmd = [sys.executable, os.path.join(PKG, "src", "study", "train_model.py"), "--model", "funcattn", "--iters", "3",
           "--threads", "1", "--out_dir", str(tmp_path)]
    first = subprocess.run(cmd, capture_output=True, text=True)
    assert first.returncode == 0, first.stderr
    assert json.loads(first.stdout.strip().splitlines()[-1])["iters"] == 3
    second = subprocess.run(cmd, capture_output=True, text=True)
    assert second.returncode != 0 and "refusing to overwrite" in second.stderr


def test_extension_pipeline_end_to_end_on_untrained_models(tmp_path, monkeypatch):
    import gzip

    import cohort
    for m in common.METHODS:
        torch.manual_seed(3)
        torch.save(common.CONSTRUCTORS[m]().state_dict(), tmp_path / f"{common.TRAIN_NAME[m]}_k32_seed0.pth")
    monkeypatch.setattr(guard, "require_seal", lambda *a, **k: None)
    monkeypatch.setattr(cohort, "EPISODES", 12)
    monkeypatch.setattr(cohort, "JACOBIAN_EPISODES", 2)
    monkeypatch.setattr(cohort, "LINEARITY_EPISODES", 2)
    monkeypatch.setattr(cohort, "COHORT_BASE_SEED", 77)
    out = tmp_path / "ext"
    monkeypatch.setattr(sys, "argv", ["eval_extension.py", "--ckpt_dir", str(tmp_path), "--out_dir", str(out)])
    ex.main()
    with gzip.open(out / "per-episode.json.gz") as f:
        data = json.loads(f.read())
    assert set(data["mse"]) == {"5", "10", "20", "40"}
    assert set(data["mse"]["20"]) == {"0.0", "0.01", "0.03", "0.1", "0.3"}
    assert len(data["mse"]["20"]["0.1"]["FuncAttn"]) == 12
    res = ax.analyze(data)
    assert res["primary"]["cell"] == "K=20 sigma=0.1"
    assert res["primary"]["outcome"] in {"denominator better (advantage persists)", "numerator better (advantage reversed)",
                                         "tie (within a factor of 2)", "inconclusive"}
    assert res["mechanism"]["verdict"] in {"pooling supported", "amplification supported", "mixed"}
    assert set(res["noise_gain"]["FuncAttn"]) >= {"mean_gain", "loglog_slope", "empirical_gain"}
    with pytest.raises(SystemExit):
        ex.main()


def test_dev_consistency_and_analysis_main(tmp_path, monkeypatch):
    out = {"cells": {"K=20 sigma=0.0": {"mean_mse": {"FuncAttn": 1.0, "FamilyOLS": 1e-15}},
                     "K=20 sigma=0.1": {"mean_mse": {"FuncAttn": 9.0, "FamilyOLS": 1e-3}}}}
    rows = ax.dev_consistency(out, {"20": {"FuncAttn": 0.8, "FamilyOLS": 2e-15}})
    assert set(rows) == {"K=20"} and abs(rows["K=20"]["FuncAttn"]["ratio"] - 1.25) < 1e-12
    assert rows["K=20"]["FuncAttn"]["within_factor_2"] and "FamilyOLS" not in rows["K=20"]

    import gzip
    rng = np.random.default_rng(1)
    mse = {str(K): {repr(s): {"Intention": (rng.lognormal(size=30) * (1 + s)).tolist(), "FuncAttn": rng.lognormal(size=30).tolist(),
                              "FamilyOLS": [1e-3] * 30} for s in (0.0, 0.1)} for K in (5, 10, 20, 40)}
    gains = {str(K): {"Intention": [1.0] * 3, "FuncAttn": [8.0 / K] * 3} for K in (5, 10, 20, 40)}
    meta = {"episodes": 30, "linearity_error": {str(K): {"Intention": 1e-12, "FuncAttn": 1e-12} for K in (5, 10, 20, 40)}}
    inputs = tmp_path / "per-episode.json.gz"
    with gzip.open(inputs, "wb") as f:
        f.write(json.dumps({"meta": meta, "mse": mse, "jacobian_gain": gains}).encode())
    dev = tmp_path / "dev.json"
    dev.write_text(json.dumps({"mean_mse": {"20": {"Intention": 1.0, "FuncAttn": 1.0}}}))
    monkeypatch.setattr(guard, "require_seal", lambda *a, **k: None)
    target = tmp_path / "analysis.json"
    monkeypatch.setattr(sys, "argv", ["analyze_extension.py", "--inputs", str(inputs), "--out", str(target), "--dev", str(dev)])
    ax.main()
    res = json.loads(target.read_text())
    assert res["mechanism"]["verdict"] == "pooling supported"
    assert "K=20" in res["dev_consistency"]
    with pytest.raises(FileExistsError):
        ax.main()
