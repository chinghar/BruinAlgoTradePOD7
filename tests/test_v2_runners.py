"""HOLDOUT one-shot runner on synthetic data only (never real HOLDOUT data), and DSR sanity."""
import json

import numpy as np
import pytest

from netspec import guard, load_params, runner, stats, synthetic as sy


def _setup(tmp_path, hashes=None):
    m = sy.make_market(seed=3, start="1971-01-01", end="1975-12-31")
    sy.write_raw(m, tmp_path / "raw")
    p = load_params()
    p["data"]["raw"], p["data"]["proc"] = str(tmp_path / "raw"), str(tmp_path / "proc")
    fr = tmp_path / "frozen.json"
    fr.write_text(json.dumps({"trial": "SYN", "method": p["method"], "hashes": hashes or runner._hashes(),
                              "git_head": "test"}))
    return p, fr


def test_holdout_runner_synthetic(tmp_path):
    p, fr = _setup(tmp_path)
    g = runner.holdout(fr, lock_dir=tmp_path, p=p, n_null=4, out_md=tmp_path / "h.md", pull=False)
    assert (tmp_path / "holdout.lock").exists()
    assert "Verdict" in (tmp_path / "h.md").read_text()
    assert g["sharpe_0bps"] > 1.0          # the planted signal is found through the whole runner
    assert guard.open_split() == "dev"
    with pytest.raises(FileExistsError):    # one shot only
        runner.holdout(fr, lock_dir=tmp_path, p=p, n_null=4, out_md=tmp_path / "h2.md", pull=False)


def test_holdout_runner_refuses_changed_files(tmp_path):
    h = runner._hashes()
    h[next(iter(h))] = "0" * 64
    p, fr = _setup(tmp_path, h)
    with pytest.raises(RuntimeError):
        runner.holdout(fr, lock_dir=tmp_path, p=p, n_null=2, out_md=tmp_path / "h.md", pull=False)
    assert not (tmp_path / "holdout.lock").exists()


def test_dsr_sanity():
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.01, 780)
    strong = rng.normal(0.004, 0.01, 780)    # annual SR about 2.9
    assert stats.dsr(noise, [0.0] * 5, 10)["dsr"] < 0.95
    assert stats.dsr(strong, [0.0] * 5, 10)["dsr"] > 0.99
    d = stats.dsr(strong, [0.4, -0.3, 0.2], 10)
    assert d["N"] == 10 and d["V"] >= d["V_cross"]
