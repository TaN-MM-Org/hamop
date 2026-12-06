"""Weak-field Hall effect in the Boltzmann relaxation-time approximation
(`boltzmann_transport(..., hall=True)`, new in 0.19.0)."""
import numpy as np
import pytest
from scipy.optimize import brentq

from hamop import TightBindingModel, boltzmann_transport
from hamop.eigsolve import _eig_chunks
from hamop.model import E_CHARGE, HBAR_EVS, KB

A = 2.5


def _square(t=-1.0, ty=None, tp=0.0):
    m = TightBindingModel(positions=[[0.0, 0.0]], norb=1,
                          cell=[[A, 0.0], [0.0, A]])
    m.add_hop(0, 0, (1, 0), [[t]])
    m.add_hop(0, 0, (0, 1), [[t if ty is None else ty]])
    if tp:
        m.add_hop(0, 0, (1, 1), [[tp]])
        m.add_hop(0, 0, (1, -1), [[tp]])
    return m


def _density(m, mu, T, mesh):
    """Electrons per m^p (spin 2) from the same k-grid."""
    k, w = m.monkhorst_pack(mesh)
    tot = 0.0
    for ww, ee, _, _ in _eig_chunks(m, k, w):
        x = np.clip((ee - mu) / (KB * T), -700, 700)
        tot += float(np.sum(ww[:, None] / (1.0 + np.exp(x))))
    p = m.cell.shape[0]
    return 2.0 * tot / (m.cell_volume * 1e-10 ** p)


def test_electrons_holes_and_particle_hole_symmetry():
    m = _square()
    T, mesh = 100.0, 300
    for mu in (-3.6, 3.6):
        r = boltzmann_transport(m, mu, T, mesh=mesh, hall=True)
        RH = r["hall_coefficient"][1, 0, 2]
        n = _density(m, mu, T, mesh)
        if mu < 0:      # a nearly parabolic band of electrons: -1/(n e)
            want = -1.0 / (n * E_CHARGE)
        else:           # of holes: +1/(p e)
            want = 1.0 / ((2.0 / (m.cell_volume * 1e-20) - n) * E_CHARGE)
        assert abs(RH / want - 1.0) < 3e-3, (mu, RH, want)
        # the tensor is antisymmetric in the first two indices here
        assert abs(r["hall_coefficient"][0, 1, 2] + RH) < 1e-9 * abs(RH)
        assert r["units"]["hall_coefficient"] == "m^2/C"
    r = boltzmann_transport(m, 0.0, T, mesh=mesh, hall=True)
    assert abs(r["hall_coefficient"][1, 0, 2]) < 1e-12
    # an elliptical pocket (unequal hoppings): still -1/(n e), and a
    # constant tau drops out
    m2 = _square(ty=-0.4)
    r = boltzmann_transport(m2, -2.6, T, mesh=mesh, hall=True, tau=3e-14)
    want = -1.0 / (_density(m2, -2.6, T, mesh) * E_CHARGE)
    assert abs(r["hall_coefficient"][1, 0, 2] / want - 1.0) < 3e-3
    r1 = boltzmann_transport(m2, -2.6, T, mesh=mesh, hall=True, tau=1e-14)
    assert np.allclose(r1["hall_coefficient"], r["hall_coefficient"],
                       rtol=1e-10, atol=1e-12)


def _ong(mu, center, t, tp, tau):
    """N. P. Ong's formula for a 2D Fermi line at T = 0: |sigma_xy| per
    tesla = (2 e^2 / h) |A_l| e / h, with A_l the area swept by the mean
    free path l = tau v(k) around the Fermi line (traced here by root
    finding along rays from the pocket's center)."""
    def eps(kx, ky):
        return (2 * t * (np.cos(kx * A) + np.cos(ky * A))
                + 2 * tp * (np.cos((kx + ky) * A) + np.cos((kx - ky) * A)))

    def grad(kx, ky):
        s1, s2 = np.sin((kx + ky) * A), np.sin((kx - ky) * A)
        return (-2 * t * A * np.sin(kx * A) - 2 * tp * A * (s1 + s2),
                -2 * t * A * np.sin(ky * A) - 2 * tp * A * (s1 - s2))
    L = []
    for p in np.linspace(0.0, 2 * np.pi, 4001)[:-1]:
        d = np.array([np.cos(p), np.sin(p)])
        r = brentq(lambda s: eps(*(center + s * d)) - mu, 1e-9,
                   0.999 * np.pi / A)
        L.append(np.array(grad(*(center + r * d))) / HBAR_EVS * tau * 1e-10)
    L = np.array(L)
    Ln = np.roll(L, -1, axis=0)
    area = 0.5 * np.sum(L[:, 0] * Ln[:, 1] - L[:, 1] * Ln[:, 0])
    h = 2 * np.pi * HBAR_EVS * E_CHARGE
    return 2 * E_CHARGE ** 2 / h * abs(area) * E_CHARGE / h


def test_non_circular_fermi_lines_against_ong():
    t, tp, tau = -1.0, 0.35, 1e-14
    m = _square(t=t, tp=tp)
    for mu, center, sign in ((-1.9, np.zeros(2), -1.0),
                             (4.6, np.array([np.pi / A, np.pi / A]), 1.0)):
        r = boltzmann_transport(m, mu, 150.0, mesh=400, tau=tau, hall=True)
        s = r["sigma_hall"][0, 1, 2]
        assert abs(abs(s) / _ong(mu, center, t, tp, tau) - 1.0) < 0.01
        assert np.sign(s) == sign          # electron-like, hole-like
        assert r["sigma_hall"][1, 0, 2] == pytest.approx(-s, rel=1e-10)


def test_three_dimensions():
    a = 3.0
    m = TightBindingModel(positions=[[0.0, 0.0, 0.0]], norb=1,
                          cell=np.eye(3) * a)
    for im in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
        m.add_hop(0, 0, im, [[-1.0]])
    r = boltzmann_transport(m, -5.6, 300.0, mesh=80, hall=True)
    R = r["hall_coefficient"]
    want = -1.0 / (_density(m, -5.6, 300.0, 80) * E_CHARGE)
    for idx in ((1, 0, 2), (2, 1, 0), (0, 2, 1)):
        assert abs(R[idx] / want - 1.0) < 0.01, idx
    assert r["units"]["hall_coefficient"] == "m^3/C"


def test_refusals():
    m = TightBindingModel(positions=[[0.0, 0.0]], norb=1,
                          cell=[[A, 0.0], [0.0, A]])
    m.add_hop(0, 0, (1, 0), [[-1.0]], [[0.1]])
    m.add_hop(0, 0, (0, 1), [[-1.0]], [[0.1]])
    with pytest.raises(ValueError, match="orthogonal"):
        boltzmann_transport(m, -3.0, 300.0, mesh=150, hall=True)
    # an explicitly spin-degenerate model: two copies of every band
    d = TightBindingModel(positions=[[0.0, 0.0]], norb=2,
                          cell=[[A, 0.0], [0.0, A]])
    d.add_hop(0, 0, (1, 0), -np.eye(2))
    d.add_hop(0, 0, (0, 1), -np.eye(2))
    with pytest.raises(ValueError, match="nondegenerate"):
        boltzmann_transport(d, -3.0, 300.0, mesh=150, spin=1, hall=True)
    # without hall=True nothing changes
    r = boltzmann_transport(_square(), -3.0, 300.0, mesh=150)
    assert "hall_coefficient" not in r
