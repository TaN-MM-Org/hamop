"""KSpaceModel: optics from Bloch matrices given at any k (0.17.0)."""
import numpy as np
import pytest

import hamop
from hamop import KSpaceModel, to_atomic_gauge
from hamop.berry import _bloch_periodic


def _random_model(seed=1):
    """Nonorthogonal model with two atoms (2 + 1 orbitals) and hops up to
    the second neighbor cell, complex blocks."""
    m = hamop.TightBindingModel([[0.0, 0.0], [1.1, 0.7]], [2, 1],
                                [[3.0, 0.0], [1.2, 2.8]])
    rng = np.random.default_rng(seed)
    for i, j, im in [(0, 0, (0, 0)), (1, 1, (0, 0)), (0, 1, (0, 0)),
                     (0, 1, (-1, 0)), (0, 0, (1, 0)), (1, 1, (0, 1)),
                     (0, 1, (1, 1)), (0, 0, (2, -1))]:
        ni, nj = m.norb[i], m.norb[j]
        H = rng.normal(size=(ni, nj)) + 0.3j * rng.normal(size=(ni, nj))
        S = 0.05 * rng.normal(size=(ni, nj))
        if i == j and im == (0, 0):
            H, S = H + H.conj().T, np.eye(ni)
        m.add_hop(i, j, im, H, S)
    return m


def _as_kspace(m, gauge="periodic", **kw):
    f = (lambda k: _bloch_periodic(m, k)) if gauge == "periodic" \
        else (lambda k: m.bloch(k))
    return KSpaceModel(f, m.positions, m.norb, m.cell, gauge=gauge, **kw)


K0 = np.array([0.31, -0.47])


@pytest.mark.parametrize("gauge", ["periodic", "atomic"])
def test_same_matrices_as_the_blocks(gauge):
    m = _random_model()
    km = _as_kspace(m, gauge)
    for k in (K0, np.zeros(2), np.array([1.3, 0.2])):
        H0, S0 = m.bloch(k)
        H1, S1 = km.bloch(k)
        assert np.abs(H0 - H1).max() < 1e-13
        assert np.abs(S0 - S1).max() < 1e-13
    assert km.has_overlap()


@pytest.mark.parametrize("gauge", ["periodic", "atomic"])
@pytest.mark.parametrize("order,tol", [(2, 1e-5), (4, 1e-10)])
def test_derivatives_match_the_exact_ones(gauge, order, tol):
    m = _random_model()
    km = _as_kspace(m, gauge, order=order)
    for d in (0, 1):
        dH0, dS0 = m.bloch_derivative(K0, d)
        dH1, dS1 = km.bloch_derivative(K0, d)
        assert np.abs(dH1 - dH0).max() < tol * np.abs(dH0).max()
        assert np.abs(dS1 - dS0).max() < tol * np.abs(dS0).max()


@pytest.mark.parametrize("order,ratio", [(2, 4.0), (4, 16.0)])
def test_error_falls_with_the_step_as_expected(order, ratio):
    m = _random_model()
    dH0, _ = m.bloch_derivative(K0, 0)
    err = []
    for delta in (2e-2, 1e-2):
        km = _as_kspace(m, order=order, delta=delta)
        err.append(np.abs(km.bloch_derivative(K0, 0)[0] - dH0).max())
    assert err[0] / err[1] == pytest.approx(ratio, rel=0.05)


def test_many_k_points_at_once_match_one_at_a_time():
    km = _as_kspace(_random_model())
    K = np.array([K0, [0.0, 0.0], [0.9, -0.1]])
    H, S = km._bloch_many(K)
    dH, dS = km._bloch_many(K, 1)
    for i, k in enumerate(K):
        assert np.array_equal(H[i], km.bloch(k)[0])
        assert np.array_equal(S[i], km.bloch(k)[1])
        assert np.array_equal(dH[i], km.bloch_derivative(k, 1)[0])
        assert np.array_equal(dS[i], km.bloch_derivative(k, 1)[1])


@pytest.mark.parametrize("order,tol", [(2, 1e-5), (4, 1e-10)])
def test_optical_conductivity_matches(order, tol):
    m = _random_model()
    km = _as_kspace(m, order=order)
    w = np.linspace(0.5, 6.0, 7)
    for direction in (0, 1):
        s0 = hamop.sigma_optical(m, w, mu=0.0, mesh=10, eta=0.1,
                                 direction=direction)
        s1 = hamop.sigma_optical(km, w, mu=0.0, mesh=10, eta=0.1,
                                 direction=direction)
        assert np.abs(s1 - s0).max() < tol * np.abs(s0).max()


def test_bands_and_berry_tools_work():
    h = hamop.haldane()
    km = _as_kspace(h)
    path = [np.zeros(2), np.array([0.4, 0.1]), np.array([1.0, -0.3])]
    assert np.allclose(hamop.bands(km, path), hamop.bands(h, path),
                       atol=1e-12)
    assert hamop.chern_number(km, mesh=12) == pytest.approx(
        hamop.chern_number(h, mesh=12), abs=1e-9)


def test_orthogonal_basis_without_overlap():
    g = hamop.graphene()
    km = KSpaceModel(lambda k: _bloch_periodic(g, k)[0], g.positions,
                     g.norb, g.cell)
    assert not km.has_overlap()
    w = np.array([1.0, 2.0, 3.0])
    s0 = hamop.sigma_optical(g, w, mu=0.0, mesh=30, eta=0.1)
    s1 = hamop.sigma_optical(km, w, mu=0.0, mesh=30, eta=0.1)
    assert np.allclose(s1, s0, rtol=1e-5)


def test_time_reversal_fold_only_when_promised():
    g = hamop.graphene()
    f = lambda k: _bloch_periodic(g, k)[0]
    with pytest.raises(ValueError, match="time_reversal"):
        KSpaceModel(f, g.positions, g.norb, g.cell).monkhorst_pack(
            6, time_reversal=True)
    km = KSpaceModel(f, g.positions, g.norb, g.cell,
                     time_reversal_symmetric=True)
    k, w = km.monkhorst_pack(6, time_reversal=True)
    assert w.sum() == pytest.approx(1.0)


def test_wrong_gauge_gives_wrong_optics():
    """Feeding lattice-gauge matrices but saying 'atomic' is a real
    mistake with real consequences: the eigenvalues stay right but the
    optical matrix elements change. The test documents that the gauge
    choice matters, so the default must match the code you use."""
    m = _random_model()
    right = _as_kspace(m, "periodic")
    wrong = KSpaceModel(lambda k: _bloch_periodic(m, k), m.positions,
                        m.norb, m.cell, gauge="atomic")
    k = K0
    e1 = hamop.gen_eigh(*right.bloch(k))
    e2 = hamop.gen_eigh(*wrong.bloch(k))
    assert np.allclose(e1, e2, atol=1e-12)
    w = np.linspace(0.5, 6.0, 7)
    s1 = hamop.sigma_optical(right, w, mu=0.0, mesh=8, eta=0.1)
    s2 = hamop.sigma_optical(wrong, w, mu=0.0, mesh=8, eta=0.1)
    assert np.abs(s2 - s1).max() > 0.05 * np.abs(s1).max()


def test_rebuilding_blocks_from_a_coarse_mesh_is_the_trap():
    """The case the module exists for. A supercell whose hops reach
    farther than half the cell: blocks rebuilt from H(k) on a coarse mesh
    get the right energies at the mesh points but wrong optics, while
    the KSpaceModel built from the same H(k) gets them right."""
    a = 1.4
    n = 4                                   # four atoms per cell
    m = hamop.TightBindingModel([[i * a, 0.3 * (i % 2)] for i in range(n)],
                                1, [[n * a, 0.0], [0.0, 30.0]])
    for i in range(n):
        m.add_hop(i, i, (0, 0), [[0.4 * (-1) ** i]])
    for i in range(n):                      # first, second, third neighbors
        for s, t in ((1, -2.0), (2, 0.5), (3, -0.25)):
            j = (i + s) % n
            img = ((i + s) // n, 0)
            m.add_hop(i, j, img, [[t]])
    f = lambda k: _bloch_periodic(m, k)
    km = KSpaceModel(f, m.positions, m.norb, m.cell)
    # rebuild blocks from a 2 x 1 mesh (H(R) folded into one image)
    interp = hamop.fourier_interpolation(m, (2, 1))
    rb = hamop.TightBindingModel(m.positions, 1, m.cell)
    for R, HR in zip(interp._R, interp._H):
        img = tuple(int(round(x)) for x in
                    np.linalg.solve(m.cell.T, R))
        for i in range(n):
            for j in range(n):
                if abs(HR[i, j]) > 1e-12 and (img != (0, 0) or i <= j):
                    if img == (0, 0) and i == j:
                        rb.add_hop(i, i, img, [[HR[i, i].real]])
                    elif img == (0, 0):
                        rb.add_hop(i, j, img, [[HR[i, j]]])
                    else:
                        rb.add_hop(i, j, img, [[0.5 * HR[i, j]]])
    kmesh = np.array([[0.0, 0.0], [np.pi / (n * a), 0.0]])
    for k in kmesh:                         # the mesh energies agree
        assert np.allclose(hamop.gen_eigh(*rb.bloch(k)),
                           hamop.gen_eigh(*m.bloch(k)), atol=1e-12)
    w = np.linspace(0.3, 6.0, 12)
    exact = hamop.sigma_optical(m, w, mu=0.0, mesh=(40, 1), eta=0.15)
    good = hamop.sigma_optical(km, w, mu=0.0, mesh=(40, 1), eta=0.15)
    bad = hamop.sigma_optical(rb, w, mu=0.0, mesh=(40, 1), eta=0.15)
    assert np.abs(good - exact).max() < 1e-5 * np.abs(exact).max()
    assert np.abs(bad - exact).max() > 0.2 * np.abs(exact).max()


def test_to_atomic_gauge_one_and_many():
    rng = np.random.default_rng(3)
    M = rng.normal(size=(4, 3, 3)) + 1j * rng.normal(size=(4, 3, 3))
    tau = rng.normal(size=(3, 2))
    K = rng.normal(size=(4, 2))
    many = to_atomic_gauge(M, K, tau)
    for i in range(4):
        assert np.allclose(many[i], to_atomic_gauge(M[i], K[i], tau))
    back = to_atomic_gauge(many[0], -K[0], tau)
    assert np.allclose(back, M[0])


def test_input_checks():
    g = hamop.graphene()
    f = lambda k: _bloch_periodic(g, k)[0]
    with pytest.raises(ValueError, match="shape"):
        KSpaceModel(f, g.positions, 2, g.cell)
    with pytest.raises(ValueError, match="Hermitian"):
        KSpaceModel(lambda k: np.array([[0, 1], [0, 0]]), g.positions, 1,
                    g.cell)
    with pytest.raises(ValueError, match="NaN"):
        KSpaceModel(lambda k: np.full((2, 2), np.nan), g.positions, 1,
                    g.cell)
    with pytest.raises(ValueError, match="gauge"):
        KSpaceModel(f, g.positions, 1, g.cell, gauge="lattice")
    with pytest.raises(ValueError, match="order"):
        KSpaceModel(f, g.positions, 1, g.cell, order=3)
    with pytest.raises(ValueError, match="delta"):
        KSpaceModel(f, g.positions, 1, g.cell, delta=0.0)
    with pytest.raises(ValueError, match="cell"):
        KSpaceModel(f, g.positions, 1, None)
    km = KSpaceModel(f, g.positions, 1, g.cell)
    with pytest.raises(TypeError, match="Bloch function"):
        km.add_hop(0, 1, (0, 0), [[1.0]])
    with pytest.raises(TypeError, match="real-space hopping blocks"):
        hamop.with_spin(km)
    with pytest.raises(ValueError, match="direction"):
        km.bloch_derivative(K0, 2)
