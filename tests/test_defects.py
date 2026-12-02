"""Supercells, vacancies, defect bands, transition classes and mirror
labels (0.17.0)."""
import numpy as np
import pytest

import hamop
from hamop import (absorption_per_defect, defect_bands,
                   integrated_absorption, mirror_operator, remove_sites,
                   sigma_by_transition, site_weights, supercell,
                   symmetry_labels)


def _layer(delta=2.0, t=-1.5, a=2.5, t2=-0.3):
    """Gapped honeycomb layer (gap 2 eV between -0.1 and 1.9 eV) with
    second-neighbor hops. A missing atom leaves one level inside the
    gap, at 1.414 eV."""
    g = hamop.graphene(t=t, a=a)
    m = hamop.TightBindingModel(g.positions, 1, g.cell)
    m.add_hop(0, 0, (0, 0), [[-0.5 * delta]])
    m.add_hop(1, 1, (0, 0), [[0.5 * delta]])
    for im in [(0, 0), (-1, 0), (0, -1)]:
        m.add_hop(0, 1, im, [[t]])
    for s in (0, 1):
        for im in [(1, 0), (0, 1), (1, -1)]:
            m.add_hop(s, s, im, [[t2]])
    return m


def _neighbors(model, point, cutoff):
    imgs = [np.array(n) @ model.cell for n in
            [(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1)]]
    return [i for i, p in enumerate(model.positions)
            if min(np.linalg.norm(p - point - R) for R in imgs) < cutoff]


def _vacancy(n):
    sc = supercell(_layer(), n)
    v = remove_sites(sc, [0])
    return v, _neighbors(v, sc.positions[0], 1.6)


def test_supercell_equals_primitive_cell():
    m = _layer()
    sc = supercell(m, (3, 2))
    assert len(sc.norb) == 12
    assert sc.cell_volume == pytest.approx(6 * m.cell_volume)
    w = np.linspace(0.5, 6.0, 12)
    for d in (0, 1):
        a = hamop.sigma_optical(m, w, mu=0.9, mesh=(12, 12), direction=d,
                                eta=0.1)
        b = hamop.sigma_optical(sc, w, mu=0.9, mesh=(4, 6), direction=d,
                                eta=0.1)
        assert np.allclose(a, b, rtol=1e-10, atol=1e-12)
    # the folded bands at Gamma of the supercell
    K, _ = m.monkhorst_pack((3, 2))
    folded = np.sort(np.concatenate([hamop.gen_eigh(*m.bloch(k))
                                     for k in K]))
    assert np.allclose(np.sort(hamop.gen_eigh(*sc.bloch())), folded)


def test_supercell_keeps_overlap_and_dipoles_in_3d():
    m = hamop.TightBindingModel([[0.0, 0.0, 0.3], [1.2, 0.5, -0.4]], [2, 1],
                                [[2.9, 0.0, 0.0], [0.8, 2.7, 0.0]])
    rng = np.random.default_rng(4)
    for i, j, im in [(0, 0, (0, 0)), (1, 1, (0, 0)), (0, 1, (0, 0)),
                     (0, 1, (-1, 0)), (0, 0, (1, 0)), (1, 1, (1, -1))]:
        ni, nj = m.norb[i], m.norb[j]
        H = rng.normal(size=(ni, nj))
        S = 0.05 * rng.normal(size=(ni, nj))
        if i == j and im == (0, 0):
            H, S = H + H.T, np.eye(ni)
        m.add_hop(i, j, im, H, S)
    X = np.zeros((2, 2, 3))
    X[0, 1, 0] = X[1, 0, 0] = 0.3
    m.set_dipole(0, X)
    sc = supercell(m, 2)
    w = np.linspace(0.5, 5.0, 8)
    a = hamop.sigma_optical(m, w, mu=0.0, mesh=8, eta=0.2)
    b = hamop.sigma_optical(sc, w, mu=0.0, mesh=4, eta=0.2)
    assert np.allclose(a, b, rtol=1e-9, atol=1e-12)


def test_remove_sites():
    m = supercell(_layer(), 2)
    v = remove_sites(m, [0, 5])
    assert len(v.norb) == 6
    assert np.allclose(v.positions, np.delete(m.positions, [0, 5], axis=0))
    for i, j, _, _, _ in v._hops:
        assert 0 <= i < 6 and 0 <= j < 6
    with pytest.raises(ValueError):
        remove_sites(m, range(8))


def test_vacancy_level_and_its_band_width():
    """The in-gap level stays at 1.414 eV while its band narrows as the
    copies move apart (the meshes are equivalent: 24 x 24 per primitive
    cell)."""
    widths = []
    for n, mesh in [(3, 8), (4, 6), (6, 4), (8, 3)]:
        v, nb = _vacancy(n)
        bands = defect_bands(v, nb, mesh=mesh, window=(-0.1, 1.9))
        assert len(bands) == 1
        assert bands[0].energy == pytest.approx(1.4137, abs=3e-3)
        assert bands[0].weight > 0.5
        widths.append(bands[0].width)
    assert widths[0] > 0.3 and widths[-1] < 2e-3
    assert widths[1] < widths[0] and widths[3] < widths[2]


def test_absorption_per_defect_settles_with_cell_size():
    w = np.linspace(0.05, 2.2, 216)
    kappa = []
    for n, mesh in [(3, 8), (6, 4), (8, 3)]:
        v, nb = _vacancy(n)
        sig = 0.5 * sum(hamop.sigma_optical(v, w, mu=1.6, mesh=mesh,
                                            eta=0.05, T=0.0, direction=d)
                        for d in (0, 1))
        kappa.append(absorption_per_defect(w, sig, v.cell_volume, 1,
                                           0.15, 1.8))
    assert kappa[2] == pytest.approx(kappa[1], rel=0.005)
    assert abs(kappa[0] - kappa[2]) > 0.1 * kappa[2]


def test_transition_classes_add_up_to_the_total():
    v, nb = _vacancy(4)
    w = np.linspace(0.1, 4.0, 40)
    for T in (0.0, 300.0):
        parts = sigma_by_transition(v, w, 1.6, nb, mesh=3, eta=0.05, T=T,
                                    direction=1, window=(-0.1, 1.9))
        ref = hamop.sigma_optical(v, w, mu=1.6, mesh=3, eta=0.05, T=T,
                                  direction=1)
        assert np.allclose(parts["total"], ref, rtol=1e-10, atol=1e-12)
        assert np.allclose(sum(p for k, p in parts.items()
                               if k != "total"), ref, rtol=1e-10,
                           atol=1e-12)
    # below the gap only the filled defect level absorbs (at T = 0)
    parts = sigma_by_transition(v, w, 1.6, nb, mesh=3, eta=0.05, T=0.0,
                                direction=1, window=(-0.1, 1.9))
    sub = w < 1.8
    assert np.allclose(parts["defect->conduction"][sub],
                       parts["total"][sub], rtol=1e-3, atol=1e-6)
    assert "valence->conduction" in parts


def test_site_weights_add_to_one():
    v, nb = _vacancy(3)
    E, W = site_weights(v, range(len(v.norb)), mesh=2)
    assert np.allclose(W, 1.0)
    E2, W2 = site_weights(v, nb, mesh=2)
    assert np.allclose(E, E2)
    assert np.all((W2 > -1e-12) & (W2 < 1 + 1e-12))


def test_integrated_absorption():
    x = np.linspace(0.0, 2.0, 201)
    assert integrated_absorption(x, 3.0 * np.ones_like(x), 0.15, 1.38) == \
        pytest.approx(3.0 * 1.23, rel=1e-12)
    assert integrated_absorption(x, x, 0.0, 2.0) == pytest.approx(2.0)
    assert absorption_per_defect(x, np.ones_like(x), 50.0, 2, 0.5, 1.5) \
        == pytest.approx(25.0)
    with pytest.raises(ValueError):
        integrated_absorption(x, x, 1.0, 3.0)
    with pytest.raises(ValueError):
        absorption_per_defect(x, x, 50.0, 0, 0.5, 1.5)


def _three_atom_layer(shift_bottom=(0, 0)):
    """A metal atom in the plane z = 0 between two chalcogen-like atoms
    at z = +-1.6 A; the bottom one may sit one lattice vector away."""
    a = 3.2
    cell = np.array([[a, 0.0, 0.0], [0.5 * a, 0.5 * np.sqrt(3) * a, 0.0]])
    off = np.asarray(shift_bottom) @ cell
    xy = (cell[0] + cell[1]) / 3.0
    pos = [[0.0, 0.0, 0.0], xy + [0, 0, 1.6], xy + off + [0, 0, -1.6]]
    m = hamop.TightBindingModel(pos, [2, 1, 1], cell)   # s, pz on the metal
    m.add_hop(0, 0, (0, 0), np.diag([0.5, 1.5]))
    m.add_hop(1, 1, (0, 0), [[-1.0]])
    m.add_hop(2, 2, (0, 0), [[-1.0]])
    sb = tuple(-int(x) for x in shift_bottom)
    for im in [(0, 0), (-1, 0), (0, -1)]:
        # metal s couples to both evenly, pz with opposite signs
        m.add_hop(0, 1, im, [[-0.8], [-0.6]])
        m.add_hop(0, 2, tuple(np.add(im, sb)), [[-0.8], [0.6]])
    m.add_hop(1, 2, sb, [[-0.3]])
    for s in (1, 2):
        for im in [(1, 0), (0, 1), (1, -1)]:
            m.add_hop(s, s, im, [[0.1]])
    return m


@pytest.mark.parametrize("shift", [(0, 0), (1, -1)])
def test_mirror_labels_and_selection_rule(shift):
    m = _three_atom_layer(shift)
    parity = [1, -1, 1, 1]             # metal s, metal pz, top, bottom
    for k in (np.zeros(3), np.array([0.3, -0.7, 0.0])):
        U = mirror_operator(m, parity, k)
        e, lab = symmetry_labels(m, U, k)
        assert np.allclose(np.abs(lab), 1.0)
        assert np.allclose(lab.imag if np.iscomplexobj(lab) else 0, 0)
        lab = np.real(lab)
        assert sorted(np.rint(lab)) == [-1, -1, 1, 1]
        # in-plane matrix elements between opposite parities vanish
        H, S = m.bloch(k)
        e2, c = hamop.gen_eigh(H, S, eigvals_only=False)
        for d in (0, 1):
            dH, dS = m.bloch_derivative(k, d)
            M = c.conj().T @ (dH - 0.5 * (e2[:, None] + e2[None]) * dS) @ c
            odd = np.rint(lab)[:, None] != np.rint(lab)[None]
            assert np.max(np.abs(M[odd])) < 1e-12


def test_mirror_checks():
    m = _three_atom_layer()
    with pytest.raises(ValueError, match="orbital_parity"):
        mirror_operator(m, [1, 1, 1])
    with pytest.raises(ValueError, match="mirror plane"):
        mirror_operator(m, [1, -1, 1, 1], k=[0, 0, 0.2])
    with pytest.raises(ValueError, match="mirror image"):
        mirror_operator(m, [1, -1, 1, 1], plane=0.3)
    with pytest.raises(ValueError, match="commute"):
        symmetry_labels(m, mirror_operator(m, [1, 1, 1, 1]))


def test_kspace_model_is_refused_by_block_tools():
    g = hamop.graphene()
    from hamop.berry import _bloch_periodic
    km = hamop.KSpaceModel(lambda k: _bloch_periodic(g, k)[0],
                           g.positions, 1, g.cell)
    with pytest.raises(TypeError, match="hopping blocks"):
        supercell(km, 2)
    # the state tools work on it
    E, W = site_weights(km, [0], mesh=3)
    assert np.allclose(W, 0.5)
