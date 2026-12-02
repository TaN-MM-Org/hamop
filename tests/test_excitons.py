"""Excitons: the thin-layer hydrogen-like equation and the lattice
Bethe-Salpeter equation (0.17.0)."""
import numpy as np
import pytest

import hamop
from hamop import exciton_spectrum, keldysh_potential, wannier_exciton
from hamop.excitons import E2, HBAR2_2ME

RY = 13.605693122994        # Rydberg energy, eV (CODATA 2018)


def test_constants():
    assert E2 == pytest.approx(14.399645, rel=1e-7)
    assert HBAR2_2ME == pytest.approx(3.8099821, rel=1e-7)
    # Ry = e^4 m / (2 hbar^2) = E2^2 / (4 hbar^2/2m)
    assert E2 ** 2 / (4.0 * HBAR2_2ME) == pytest.approx(RY, rel=1e-9)


@pytest.mark.parametrize("mu,eps", [(0.25, 1.0), (1.0, 4.0), (0.5, 2.5)])
def test_2d_hydrogen_series(mu, eps):
    """r0 = 0: E_n = -4 Ry mu / (eps^2 (2n - 1)^2)."""
    w = wannier_exciton(mu, eps, 0.0, n_states=4)
    exact = -4.0 * RY * mu / eps ** 2 / np.array([1.0, 9.0, 25.0, 49.0])
    assert np.allclose(w.energies, exact, rtol=1e-5)
    # rms radius of the 2D 1s state exp(-2r/aB): sqrt(3/8) aB, with the
    # Bohr radius aB = eps hbar^2 / (mu m e^2)
    aB = 2.0 * eps * HBAR2_2ME / (mu * E2)
    assert w.radii[0] == pytest.approx(np.sqrt(3.0 / 8.0) * aB, rel=1e-5)


@pytest.mark.parametrize("mu,r0,eps,published", [
    (0.27, 34.0, 4.4, 0.222),    # MoS2, sample 1
    (0.28, 34.0, 4.5, 0.220),    # MoS2, sample 2
    (0.350, 39.0, 4.4, 0.231),   # MoSe2
    (0.36, 64.0, 4.4, 0.177),    # MoTe2
    (0.175, 34.0, 4.35, 0.180),  # WS2
])
def test_goryca_binding_energies(mu, r0, eps, published):
    """1s binding energies of TMD monolayers in hBN from the measured
    exciton series, M. Goryca et al., Nat. Commun. 10, 4172 (2019): the
    parameters are given there to two or three digits, so the agreement
    is to the 1.5 meV that this rounding allows."""
    assert wannier_exciton(mu, eps, r0).binding_energy == pytest.approx(
        published, abs=1.5e-3)


def test_values_of_the_mos2_vacancy_study():
    """Reduced mass 0.271 (relaxed PBE bands at K): 0.22 eV in hBN
    (eps 4.45, r0 34 A) and 0.57 eV free standing (eps 1,
    r0 = 2 pi 6.6 A), as stated in Supplementary Section S6."""
    hbn = wannier_exciton(0.271, 4.45, 34.0).binding_energy
    free = wannier_exciton(0.271, 1.0, 2 * np.pi * 6.6).binding_energy
    assert round(hbn, 2) == 0.22
    assert round(free, 2) == 0.57


def test_basis_is_converged():
    a = wannier_exciton(0.3, 3.0, 40.0, n_states=3)
    b = wannier_exciton(0.3, 3.0, 40.0, n_states=3, n_basis=100)
    assert np.allclose(a.energies, b.energies, rtol=1e-6)


def test_keldysh_potential_limits():
    from scipy.integrate import quad
    eps, r0 = 4.45, 34.0
    # far away it is -e^2 / (eps r)
    r = 5000.0
    assert keldysh_potential(r, eps, r0) == pytest.approx(
        -E2 / (eps * r), rel=2e-3)
    assert np.allclose(keldysh_potential([1.0, 2.0], 2.0, 0.0),
                       -E2 / (2.0 * np.array([1.0, 2.0])))
    # it is the 2D Fourier transform of -2 pi e^2 / (q (eps + r0 q)):
    # compare its average over a Gaussian exp(-a r^2) with the same
    # average taken in q-space, -(pi e^2 / a) int exp(-q^2/4a) / (eps +
    # r0 q) dq
    for a in (0.003, 0.05):
        real = quad(lambda r: 2 * np.pi * r * keldysh_potential(r, eps, r0)
                    * np.exp(-a * r * r), 0, np.inf, limit=200)[0]
        recip = -(np.pi * E2 / a) * quad(
            lambda q: np.exp(-q * q / (4 * a)) / (eps + r0 * q), 0, np.inf)[0]
        assert real == pytest.approx(recip, rel=1e-7)


def test_wannier_input_checks():
    with pytest.raises(ValueError, match="reduced_mass"):
        wannier_exciton(0.0, 1.0, 1.0)
    with pytest.raises(ValueError, match="eps"):
        wannier_exciton(0.2, -1.0, 1.0)
    with pytest.raises(ValueError, match="r0"):
        wannier_exciton(0.2, 1.0, -1.0)
    with pytest.raises(ValueError, match="r must be"):
        keldysh_potential(0.0, 1.0, 1.0)


# --------------------------------------------------------------------------
# lattice Bethe-Salpeter equation
# --------------------------------------------------------------------------
def _gapped_graphene(delta=1.0, t=-2.7, a=2.5):
    """Graphene with on-site energies +-delta/2 (an hBN-like layer with
    a direct gap delta at K and bright excitons)."""
    g = hamop.graphene(t=t, a=a)
    m = hamop.TightBindingModel(g.positions, 1, g.cell)
    m.add_hop(0, 0, (0, 0), [[-0.5 * delta]])
    m.add_hop(1, 1, (0, 0), [[0.5 * delta]])
    for im in [(0, 0), (-1, 0), (0, -1)]:
        m.add_hop(0, 1, im, [[t]])
    return m


def _square_two_band(a=3.0, mu=0.25, gap=2.0):
    """Two orbitals on one site of a square lattice: a valence band with
    its top and a conduction band with its bottom at Gamma, reduced mass
    ``mu`` near Gamma. No interband coupling, so exchange vanishes and
    the lowest exciton is that of the hydrogen-like equation."""
    tsum = HBAR2_2ME / mu / a ** 2
    tv, tc = 0.5 * tsum, -0.5 * tsum
    m = hamop.TightBindingModel([[0.0, 0.0]], 2, [[a, 0.0], [0.0, a]])
    m.add_hop(0, 0, (0, 0), np.diag([-0.5 * gap - 4 * tv,
                                     0.5 * gap - 4 * tc]))
    for im in [(1, 0), (0, 1)]:
        m.add_hop(0, 0, im, np.diag([tv, tc]))
    return m


def test_without_interaction_it_is_the_kubo_result():
    m = _gapped_graphene()
    w = np.linspace(0.6, 3.0, 25)
    r = exciton_spectrum(m, w, mu=0.0, mesh=18, eps=4.45, r0=34.0,
                         interaction=False, eta=0.08)
    ref = 0.5 * sum(hamop.sigma_optical(m, w, mu=0.0, mesh=18, T=0.0,
                                        eta=0.08, direction=d)
                    for d in (0, 1))
    assert np.allclose(r.sigma, ref, rtol=1e-10, atol=1e-12)


def test_without_interaction_overlap_basis():
    m = hamop.TightBindingModel(_gapped_graphene().positions, 1,
                                _gapped_graphene().cell)
    m.add_hop(0, 0, (0, 0), [[-0.5]])
    m.add_hop(1, 1, (0, 0), [[0.5]])
    for im in [(0, 0), (-1, 0), (0, -1)]:
        m.add_hop(0, 1, im, [[-2.7]], [[0.1]])
    w = np.linspace(0.6, 3.0, 13)
    r = exciton_spectrum(m, w, mu=0.0, mesh=12, eps=1.0, r0=40.0,
                         interaction=False, directions=(0,), eta=0.1)
    ref = hamop.sigma_optical(m, w, mu=0.0, mesh=12, T=0.0, eta=0.1)
    assert np.allclose(r.sigma, ref, rtol=1e-10, atol=1e-12)


def test_lattice_exciton_near_the_hydrogen_like_one():
    """Parabolic bands: the lattice result is within 5 % of
    wannier_exciton and steady between meshes (the Gaussian atom
    charges and the lattice itself make the small difference)."""
    m = _square_two_band()
    ref = wannier_exciton(0.25, 4.45, 34.0).binding_energy
    eb = []
    for n in (24, 36):
        r = exciton_spectrum(m, [1.0], mu=0.0, mesh=n, eps=4.45, r0=34.0,
                             exchange=False)
        assert r.lowest_transition == pytest.approx(2.0, abs=1e-12)
        eb.append(r.lowest_transition - r.energies[0])
    assert eb[0] == pytest.approx(ref, rel=0.05)
    assert eb[1] == pytest.approx(eb[0], rel=0.01)


def _relabel_site_one(m, shift):
    """The same crystal with site 1 moved by the lattice vector `shift`
    (integer image) and every hop rewritten for it."""
    shift = np.asarray(shift)
    pos = m.positions.copy()
    pos[1] = pos[1] + shift @ m.cell
    new = hamop.TightBindingModel(pos, m.norb, m.cell)
    for i, j, im, Hb, Sb in m._hops:
        im = np.asarray(im)
        if i == 1:
            im = im + shift
        if j == 1:
            im = im - shift
        new.add_hop(i, j, tuple(int(x) for x in im), Hb, Sb)
    return new


def test_independent_of_where_atoms_sit():
    m = _gapped_graphene()
    w = np.linspace(0.5, 2.5, 21)
    kw = dict(mu=0.0, mesh=9, eps=2.0, r0=20.0, eta=0.05)
    ref = exciton_spectrum(m, w, **kw)
    moved = exciton_spectrum(_relabel_site_one(m, (1, -2)), w, **kw)
    m2 = hamop.TightBindingModel(m.positions + [0.37, -1.1], 1, m.cell)
    for i, j, im, Hb, Sb in m._hops:
        m2.add_hop(i, j, im, Hb, Sb)
    shifted = exciton_spectrum(m2, w, **kw)
    for other in (moved, shifted):
        assert np.allclose(other.energies, ref.energies, atol=1e-10)
        assert np.allclose(other.sigma, ref.sigma, atol=1e-9)


def test_attraction_binds_and_exchange_raises_the_singlets():
    m = _gapped_graphene()
    kw = dict(mu=0.0, mesh=15, eps=2.0, r0=20.0)
    free = exciton_spectrum(m, [1.0], interaction=False, **kw)
    attr = exciton_spectrum(m, [1.0], exchange=False, **kw)
    full = exciton_spectrum(m, [1.0], **kw)
    assert free.binding_energy() == pytest.approx(0.0, abs=1e-12)
    assert attr.binding_energy() > 0.3
    # the exchange term is repulsive (a positive semidefinite matrix), so
    # no singlet level moves down; at K itself electron and hole sit on
    # different atoms and it vanishes, elsewhere it does not
    assert np.all(full.energies >= attr.energies - 1e-12)
    assert np.max(full.energies - attr.energies) > 1e-3
    # stronger screening binds less
    weak = exciton_spectrum(m, [1.0], exchange=False, mu=0.0, mesh=15,
                            eps=6.0, r0=20.0)
    assert 0.0 < weak.binding_energy() < attr.binding_energy()


def test_absorption_moves_to_lower_energy():
    m = _gapped_graphene()
    kw = dict(mu=0.0, mesh=15, eps=2.0, r0=20.0, keep_amplitudes=True)
    free = exciton_spectrum(m, [1.0], interaction=False, **kw)
    attr = exciton_spectrum(m, [1.0], exchange=False, **kw)
    mean = lambda r: np.sum(r.strengths * r.energies) / np.sum(r.strengths)
    assert mean(attr) < mean(free) - 0.05
    A = attr.amplitudes
    assert np.allclose(A.conj().T @ A, np.eye(A.shape[1]), atol=1e-10)
    assert attr.transitions.shape == (A.shape[0], 3)


def test_scissor_shifts_rigidly_without_interaction():
    m = _gapped_graphene()
    a = exciton_spectrum(m, [1.0], mu=0.0, mesh=9, eps=1, r0=10,
                         interaction=False)
    b = exciton_spectrum(m, [1.0], mu=0.0, mesh=9, eps=1, r0=10,
                         interaction=False, scissor=0.3)
    assert np.allclose(b.energies, a.energies + 0.3)
    assert np.allclose(b.strengths / b.energies, a.strengths / a.energies)


def test_spectrum_input_checks():
    m = _gapped_graphene()
    with pytest.raises(ValueError, match="gap"):
        exciton_spectrum(m, [1.0], mu=5.0, mesh=6, eps=1, r0=10)
    with pytest.raises(ValueError, match="exceed"):
        exciton_spectrum(m, [1.0], mu=0.0, mesh=6, eps=1, r0=10,
                         n_valence=2)
    with pytest.raises(ValueError, match="two\\s+directions"):
        exciton_spectrum(hamop.linear_chain(), [1.0], mu=0.0, mesh=6,
                         eps=1, r0=10)
    with pytest.raises(ValueError, match="scissor"):
        exciton_spectrum(m, [1.0], mu=0.0, mesh=6, eps=1, r0=10,
                         scissor=-5.0)
    with pytest.raises(ValueError, match="omega"):
        exciton_spectrum(m, [0.0], mu=0.0, mesh=6, eps=1, r0=10)
    g = hamop.TightBindingModel([[0.0, 0.0]], 2, [[3.0, 0], [0, 3.0]])
    g.add_hop(0, 0, (0, 0), np.diag([-1.0, 1.0]))
    g.add_hop(0, 0, (1, 0), np.diag([0.1, -0.1]))
    with pytest.raises(ValueError, match="degenerate"):
        m3 = hamop.TightBindingModel([[0.0, 0.0]], 3, [[3.0, 0],
                                                      [0, 3.0]])
        m3.add_hop(0, 0, (0, 0), np.diag([-1.0, -1.0, 1.0]))
        exciton_spectrum(m3, [1.0], mu=0.0, mesh=4, eps=1, r0=10)


def test_spinful_model_gives_singlets_and_triplets():
    """The same layer made spinful (spin = 1) has the singlets of the
    spinless calculation (exchange 2 Kx) and three triplets per state
    (no exchange), and the same absorption."""
    m = _gapped_graphene()
    w = np.linspace(0.3, 2.5, 23)
    kw = dict(mu=0.0, mesh=6, eps=2.0, r0=20.0, eta=0.05)
    singlet = exciton_spectrum(m, w, **kw)
    triplet = exciton_spectrum(m, w, exchange=False, **kw)
    spinful = exciton_spectrum(hamop.with_spin(m), w, spin=1, n_valence=2,
                               n_conduction=2, **kw)
    want = np.sort(np.concatenate([singlet.energies] + 3 * [
        triplet.energies]))
    assert np.allclose(spinful.energies, want, atol=1e-9)
    assert np.allclose(spinful.sigma, singlet.sigma, rtol=1e-8, atol=1e-10)
