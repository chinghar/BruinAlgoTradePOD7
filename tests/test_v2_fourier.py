"""E8: the Fourier test finds a planted cycle and flags 3-7% of pure AR(1) series."""
import numpy as np
import pytest

from netspec import fourier, load_params

P = load_params()
M, S = P["method"], P["surrogate"]
W = M["fourier_window_days"]


def test_band_bins():
    assert fourier.band(252, 10, 63) == (4, 25)


def test_finds_planted_cycle():
    rng = np.random.default_rng(1)
    t = np.arange(W)
    found = 0
    for _ in range(50):
        x = 0.6 * np.sin(2 * np.pi * t / 21 + rng.uniform(0, 6.28)) + rng.standard_normal(W)
        pk, k = fourier.test(x[None], M, S)
        found += pk[0] and k[0] == 12
    assert found >= 45


@pytest.mark.parametrize("phi", [-0.1, 0.0, 0.2])
def test_ar1_false_positive_rate(phi):
    rng = np.random.default_rng(int(phi * 100) + 50)
    X = fourier.ar1(phi, 1000, W, rng)
    pk, _ = fourier.test(X, M, S)
    assert 0.03 <= pk.mean() <= 0.07, pk.mean()


def test_sine_forecast_extrapolates():
    t = np.arange(W + 10)
    x = np.sin(2 * np.pi * t / 21)
    f = fourier.sine_forecast(x[None, :W], np.array([12]), np.arange(2, 7))
    assert f[0] == pytest.approx(x[W + 1: W + 6].sum(), abs=1e-6)


def test_not_run_on_levels():
    """A random walk's levels would show a spurious low-frequency peak; increments are what we test."""
    rng = np.random.default_rng(3)
    inc = rng.standard_normal((400, W))
    assert fourier.test(inc, M, S)[0].mean() < 0.08
