"""0.18.0: two-dimensional localization (hamop.localization).

The perturbative scaling function is pinned to its printed series and to
the numbers of the Supplemental Material of the letter "Mg-capped GaN
hole gases sit among neutral Mg at the two-dimensional metal-insulator
crossover" (T. M. Mahim, manuscript, 2026); the Anderson samples to the
exact channel count of a clean strip, to the dense NEGF route, and to
Thouless's weak-disorder localization length in one dimension."""
import math

import numpy as np
import pytest

from hamop import localization as lo
from hamop import transmission, transmission_direct


def test_beta_series_and_the_letter():
    # one loop, orthogonal: beta = -2 / (pi g)
    for g in (0.7, 2.0, 30.0):
        assert lo.weak_localization_beta(g, loops=1) == pytest.approx(
            -2.0 / (math.pi * g), rel=1e-14)
    # the full series against one loop: 1 % at g = 2.5, 5 % at 1.6 and
    # 16 % at 1 (Supplement S3 of the letter; here 1.3, 4.5, 15.8 %)
    for g, off in ((2.5, 1), (1.6, 5), (1.0, 16)):
        r = lo.weak_localization_beta(g) / lo.weak_localization_beta(g,
                                                                     loops=1)
        assert round(100 * (r - 1)) == off
    # the terms as printed, t = 1 / (pi g)
    g = 1.3
    t = 1 / (math.pi * g)
    z3, z4 = 1.2020569031595942, math.pi ** 4 / 90
    assert lo.weak_localization_beta(g) == pytest.approx(
        (-2 * t ** 2 - 12 * z3 * t ** 5 + 13.5 * z4 * t ** 6) / t, rel=1e-14)
    assert lo.weak_localization_beta(g, "unitary") == pytest.approx(
        (-2 * t ** 3 - 6 * t ** 5) / t, rel=1e-14)
    assert lo.weak_localization_beta(g, "symplectic") == pytest.approx(
        (t ** 2 - 0.75 * z3 * t ** 5 - 27 / 64 * z4 * t ** 6) / t,
        rel=1e-14)
    # Evers and Mirlin: beta_Sp(t) = -2 beta_O(-t/2), term by term to t^5
    for tt in (0.05, 0.2):
        bo = -2 * (-tt / 2) ** 2 - 12 * z3 * (-tt / 2) ** 5
        bs = tt ** 2 - 0.75 * z3 * tt ** 5
        assert bs == pytest.approx(-2 * bo, rel=1e-14)
    # antilocalization grows, localization shrinks
    assert lo.weak_localization_beta(5.0, "symplectic") > 0 > \
        lo.weak_localization_beta(5.0)
    with pytest.raises(ValueError):
        lo.weak_localization_beta(1.0, "chiral")
    with pytest.raises(ValueError):
        lo.weak_localization_beta(0.0)


def test_clean_strip_counts_channels():
    # open boundaries: every transverse mode is open at E = 0
    for w in (1, 4, 7):
        g = lo.anderson_conductance(6, w, 0.0, samples=1)
        assert g[0] == pytest.approx(w, abs=1e-6)
    # at E = 2.5 only modes with |E - eps_n| < 2 are open
    w = 9
    eps = -2 * np.cos(np.arange(1, w + 1) * np.pi / (w + 1))
    n_open = int(np.sum(np.abs(2.5 - eps) < 2))
    g = lo.anderson_conductance(6, w, 0.0, samples=1, energy=2.5)
    assert g[0] == pytest.approx(n_open, abs=1e-6)


def test_recursive_and_dense_routes_agree():
    rng = np.random.default_rng(5)
    lay, cp, h00, h01 = lo.anderson_layers(9, 6, 4.0, rng)
    a = transmission([0.3], lay, cp, h00, h01, eta=1e-9)
    b = transmission_direct([0.3], lay, cp, h00, h01, eta=1e-9)
    assert a == pytest.approx(b, rel=1e-9)
    # same seed, same samples
    assert np.array_equal(lo.anderson_conductance(5, 4, 3.0, 4, seed=2),
                          lo.anderson_conductance(5, 4, 3.0, 4, seed=2))


def test_one_dimensional_localization_length():
    # weak disorder, away from the band-center (Kappus-Wegner) anomaly:
    # d<ln T>/dL = -2 gamma, gamma = W^2 / (24 (4 t^2 - E^2)) (Thouless)
    E, W = 0.5, 1.0
    a = np.log(lo.anderson_conductance(200, 1, W, 400, energy=E, seed=11))
    b = np.log(lo.anderson_conductance(400, 1, W, 400, energy=E, seed=12))
    slope = (b.mean() - a.mean()) / 200
    err = math.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size) / 200
    expect = -2 * W ** 2 / (24 * (4 - E ** 2))
    assert abs(slope - expect) < 4 * err                   # err ~ 5 %


def test_flow_in_the_insulating_regime():
    # strong disorder: g falls fast with size, beta < 0, and more so the
    # smaller g (beta ~ ln g deep in the insulator)
    weak = lo.anderson_flow(8, 16, 8.0, samples=60, seed=3)
    strong = lo.anderson_flow(8, 16, 14.0, samples=60, seed=3)
    assert weak["g_large"] < weak["g_small"]
    assert strong["beta"] < weak["beta"] < 0
    assert strong["g_typical"] < weak["g_typical"] < 1
    with pytest.raises(ValueError):
        lo.anderson_flow(8, 8, 5.0)


def test_batched_samples_equal_one_transmission_each():
    # 0.18.1: all samples in one batched recursion; each equals the NEGF
    # transmission of the same sample from anderson_layers (same seed)
    for (L, W, w, E, per) in ((9, 6, 4.0, 0.3, False), (12, 5, 15.0, 0.0,
                                                          False),
                              (7, 7, 2.0, 1.1, True), (1, 4, 3.0, 0.2,
                                                       False)):
        got = lo.anderson_conductance(L, W, w, samples=12, energy=E, seed=4,
                                      periodic=per)
        rng = np.random.default_rng(4)
        ref = np.array([transmission([E], *lo.anderson_layers(
            L, W, w, rng, periodic=per), eta=1e-9)[0] for _ in range(12)])
        assert got == pytest.approx(ref, rel=1e-10)
