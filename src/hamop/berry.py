"""Band topology: Berry phases, Berry curvature and Chern numbers.

Discretized Wilson-loop formulas, in the gauge-invariant lattice
formulation of Fukui, Hatsugai and Suzuki, J. Phys. Soc. Jpn. 74, 1674
(2005): link variables are determinants of occupied-band overlap
matrices, plaquette fluxes are their arguments, and the total flux over
the Brillouin zone is the Chern number.  The formulation is exactly
gauge invariant, so the computed Chern number is an *exact integer* for
any grid dense enough to keep every plaquette flux inside (-pi, pi] --
which is precisely what the test suite asserts, to 1e-12, across the
known phase diagram of the Haldane model (Haldane, Phys. Rev. Lett. 61,
2015 (1988)).

Internally the Hamiltonian is rebuilt in the *periodic* gauge (Bloch
phases carry only the lattice vector, not the intra-cell positions), so
that H(k + G) = H(k) exactly and the Brillouin-zone torus closes without
boundary matching.  This choice affects Berry phases in the usual
convention-dependent way; the Zak phase of an inversion-symmetric chain
is quantized to 0 or pi (Zak, Phys. Rev. Lett. 62, 2747 (1989)), but
which of the two a given cell realizes depends on the choice of unit
cell origin.  The test suite therefore asserts the convention-free
statements: quantization itself, and the pi difference between the two
dimerizations of the SSH chain.

Nonorthogonal (LCAO-style) bases are supported through the smooth
Loewdin frame: with c the S-normalized eigenvectors (c^dag S c = 1),
the vectors d = S(k)^{1/2} c are orthonormal, and S(k)^{1/2} in the
periodic gauge is a smooth, periodic, invertible map on the Brillouin
zone -- a bundle isomorphism, under which the Chern number of the
occupied bands is invariant.  Wilson-loop links are therefore taken
between the d vectors.  (Berry *phase* values inherit this frame
convention on top of the usual origin convention; the quantized
statements -- integer Chern numbers, Zak phases of 0 or pi under
inversion, the pi difference between SSH dimerizations -- do not.)
For an orthogonal model S = 1 and d = c, so nothing changes there.

Two frames are available.  frame="lowdin" (default) is the periodic
gauge with the Loewdin map described above.  frame="atomic" instead
takes everything from the same atomic-gauge assembly as the rest of
the package (``model.bloch``), with inter-k links
c(k1)^dag S((k1+k2)/2) c(k2) -- the discrete inner product implied by
the site-diagonal position operator, i.e. exactly the approximation
the velocity operator already uses.  Berry-phase *values* differ
between frames by the usual convention shifts; the topological
statements -- integer Chern numbers, and which integer -- must agree,
and the tests assert that they do.  In the atomic gauge H(k+G) is not
H(k), so a loop that spans the zone must say so via ``closure``.

Large unit cells with few occupied bands can use solver="sparse"
(orthogonal models, Lanczos for the occupied states); it must return
the same integers as the dense path, and the tests assert that too.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Sequence

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import eigh

from .eigsolve import gen_eigh

if TYPE_CHECKING:
    from .model import TightBindingModel

__all__ = ["berry_phase", "chern_number", "berry_curvature",
           "chern_marker"]


def _bloch_periodic(model, k):
    """H(k), S(k) in the periodic gauge: phase exp(i k . R) with R the
    lattice vector only, so H(k + G) = H(k) exactly."""
    if hasattr(model, "bloch_periodic"):          # a KSpaceModel
        return model.bloch_periodic(k)
    k = model._kvec(k)
    n = model.nao
    H = np.zeros((n, n), dtype=complex)
    S = np.zeros((n, n), dtype=complex)
    overlap = model.has_overlap()
    for i, j, image, Hb, Sb in model._hops:
        oi, oj = model.offsets[i], model.offsets[j]
        R = np.asarray(image, dtype=float) @ model.cell
        ph = np.exp(1j * float(k @ R))
        ni, nj = Hb.shape
        onsite = (i == j) and not any(image)
        if Sb is None:
            Sb = np.zeros_like(Hb)
        H[oi:oi + ni, oj:oj + nj] += ph * Hb
        S[oi:oi + ni, oj:oj + nj] += ph * Sb
        if not onsite:
            H[oj:oj + nj, oi:oi + ni] += np.conj(ph) * Hb.conj().T
            S[oj:oj + nj, oi:oi + ni] += np.conj(ph) * Sb.conj().T
    if overlap:
        given = model._onsite_S_given()
        for i in range(len(model.norb)):
            if i not in given:
                oi = model.offsets[i]
                S[oi:oi + model.norb[i], oi:oi + model.norb[i]] += \
                    np.eye(model.norb[i], dtype=complex)
        S = 0.5 * (S + S.conj().T)
    else:
        S = np.eye(n, dtype=complex)
    return 0.5 * (H + H.conj().T), S


def _lowest_dense(H, n_occ, gaps=None):
    e, c = eigh(H)
    if gaps is not None:
        gaps.append(e[n_occ] - e[n_occ - 1] if n_occ < e.size else np.inf)
    return c[:, :n_occ]


def _lowest_sparse(H, n_occ, gaps=None):
    """Lowest n_occ eigenvectors by Lanczos; with a list ``gaps`` (new
    in 0.16.0) one more eigenvalue is computed and the direct gap above
    the occupied bands is appended to it."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import eigsh
    n = H.shape[0]
    if not n_occ < n - 1:
        raise ValueError(
            "solver='sparse' (Lanczos) needs n_occ < nao - 1; use the "
            "dense solver for this small a matrix")
    if gaps is None:
        _, c = eigsh(csr_matrix(H), k=n_occ, which="SA")
        return c
    if n_occ + 1 < n - 1:
        e, c = eigsh(csr_matrix(H), k=n_occ + 1, which="SA")
    else:                         # too small for Lanczos with one more
        e, c = eigh(np.asarray(H))
    order = np.argsort(e)
    gaps.append(float(e[order[n_occ]] - e[order[n_occ - 1]]))
    return c[:, order[:n_occ]]


def _occ_states(model, k, n_occ, solver="dense", gaps=None):
    """Loewdin-orthonormal frame of the lowest n_occ bands at k
    (periodic gauge)."""
    H, S = _bloch_periodic(model, k)
    if not model.has_overlap():
        if solver == "sparse":
            return _lowest_sparse(H, n_occ, gaps)
        return _lowest_dense(H, n_occ, gaps)
    if solver == "sparse":
        raise ValueError("solver='sparse' supports orthogonal models "
                         "only (the Loewdin map is dense)")
    w, V = eigh(S)
    if w.min() <= 1e-10:
        raise ValueError(
            "berry: S(k) is not positive definite at this k "
            f"(min overlap eigenvalue {w.min():.3e}); the Loewdin frame "
            "is undefined for an (over)complete basis here")
    e, c = gen_eigh(H, S, eigvals_only=False)
    if gaps is not None:
        gaps.append(e[n_occ] - e[n_occ - 1] if n_occ < e.size else np.inf)
    d = (V * np.sqrt(w)) @ (V.conj().T @ c[:, :n_occ])
    return d


def _occ_states_atomic(model, k, n_occ, solver="dense", gaps=None):
    """Occupied eigenvectors at k in the atomic gauge, S-normalized --
    the same assembly every other observable uses."""
    H, S = model.bloch(k)
    if not model.has_overlap():
        if solver == "sparse":
            return _lowest_sparse(H, n_occ, gaps)
        return _lowest_dense(H, n_occ, gaps)
    if solver == "sparse":
        raise ValueError("solver='sparse' supports orthogonal models "
                         "only")
    e, c = gen_eigh(H, S, eigvals_only=False)
    if gaps is not None:
        gaps.append(e[n_occ] - e[n_occ - 1] if n_occ < e.size else np.inf)
    return c[:, :n_occ]


def _get_states(model, k, n_occ, frame, solver, gaps=None):
    if not 1 <= int(n_occ) <= model.nao:
        raise ValueError(f"n_occ must lie in [1, {model.nao}] (the number "
                         "of bands of this model)")
    if frame == "lowdin":
        return _occ_states(model, k, n_occ, solver, gaps)
    if frame == "atomic":
        return _occ_states_atomic(model, k, n_occ, solver, gaps)
    raise ValueError("frame must be 'lowdin' or 'atomic'")


def _link(model, frame, k_from, s_from, k_to, s_to):
    """Normalized determinant link between occupied frames.  In the
    atomic frame with overlap, the inner product carries S at the bond
    midpoint -- the discrete metric implied by the site-diagonal
    position operator."""
    if frame == "atomic" and model.has_overlap():
        km = 0.5 * (np.asarray(k_from, dtype=float)
                    + np.asarray(k_to, dtype=float))
        _, Smid = model.bloch(km)
        d = np.linalg.det(s_from.conj().T @ Smid @ s_to)
    else:
        d = np.linalg.det(s_from.conj().T @ s_to)
    if abs(d) < 1e-12:
        raise ValueError("vanishing link overlap; refine the grid")
    return d / abs(d)


def _orbital_positions(model):
    """Cartesian position of every orbital (its site's), (nao, dim)."""
    return np.repeat(model.positions, model.norb, axis=0)


def _check_reciprocal(model, G):
    """Refuse a closure that is not a reciprocal lattice vector: the
    loop would then not be closed and its phase would mean nothing."""
    if model.cell is None:
        raise ValueError("closure needs a periodic model")
    G = model._kvec(G)
    m = model.cell @ G / (2.0 * np.pi)       # G = sum_i m_i b_i
    resid = G - np.rint(m) @ model.reciprocal_vectors
    scale = max(1.0, float(np.abs(m).max()))
    if np.abs(m - np.rint(m)).max() > 1e-8 * scale or \
            np.abs(resid).max() > 1e-8 * max(1.0, float(np.abs(G).max())):
        raise ValueError(
            "closure must be a reciprocal lattice vector (an integer "
            "combination of model.reciprocal_vectors); got "
            f"{np.round(m, 6).tolist()} in units of the reciprocal "
            "vectors")
    return G


def _closing_states(model, s0, G, frame):
    """The occupied frame at k0 + G, built from the one at k0 instead of
    being solved for again (since 0.15.0).  In the periodic (Loewdin)
    frame H(k + G) = H(k), so the frame is the same; in the atomic gauge
    H(k + G) = D^dag H(k) D with D = diag(exp(i G . tau)) (tau the
    orbital positions), so the frame is D^dag s0.  An eigenvector solved
    for again at k0 + G carries a phase of the solver's choosing, which
    entered the loop's phase: before 0.15.0 the same loop started at a
    different point could come out shifted by pi."""
    if frame == "lowdin":
        return s0
    ph = np.exp(-1j * (_orbital_positions(model) @ G))
    return ph[:, None] * s0


def berry_phase(model: TightBindingModel, kpts: Sequence[ArrayLike],
                n_occ: int = 1, frame: str = "lowdin",
                closure: Optional[ArrayLike] = None,
                solver: str = "dense") -> float:
    """Berry (Wilson-loop) phase of the lowest ``n_occ`` bands along a
    closed loop of k-points.

    kpts: sequence of Cartesian k-points tracing the loop *without*
    repeating the start point.  closure: the reciprocal vector by which
    the loop wraps the zone (e.g. b1 for a Zak loop); None means the
    loop is literally closed.  In the periodic Loewdin frame a wrap by
    a reciprocal vector is the identity, so closure may be omitted
    there; in the atomic frame it must be given, because
    H(k + G) != H(k).  Returns the phase in (-pi, pi].  For a
    one-dimensional model, a loop of evenly spaced points spanning one
    reciprocal period gives the Zak phase (origin- and
    frame-convention dependent; see the module docstring).

    Sign convention: the result is arg prod_i det <u_i|u_{i+1}>, the
    phase of the product of the link determinants along the loop.  In
    the continuum limit this is MINUS Berry's phase
    gamma = integral of i <u|d_k u> . dk (M. V. Berry, Proc. R. Soc.
    Lond. A 392, 45 (1984)), and it is the convention of the plaquette
    fluxes of :func:`berry_curvature` (Fukui, Hatsugai and Suzuki),
    whose sum is 2 pi times the Chern number.  For the lower state of
    H(k) = -n(k) . sigma, with the unit vector n at polar angle theta
    turning once counterclockwise about z as k runs along the loop, it
    is +pi (1 - cos theta), where Berry's gamma is -pi (1 - cos theta)
    (a test pins this).  Quantized values (0 or pi) do not depend on
    the sign.

    closure must be a reciprocal lattice vector (since 0.15.0; anything
    else does not close the loop and is refused).  The occupied states
    at the end point k0 + closure are built from those at k0 (see
    `_closing_states`); before 0.15.0 they were solved for again, and
    the solver's arbitrary phase made the result depend on where the
    loop started (by pi for the Haldane model in the regression test).
    """
    kpts = [np.atleast_1d(np.asarray(k, dtype=float)) for k in kpts]
    states = [_get_states(model, k, n_occ, frame, solver) for k in kpts]
    if closure is None:
        k_end = kpts[0]
        states.append(states[0])
    else:
        G = _check_reciprocal(model, closure)
        k_end = kpts[0] + G
        states.append(_closing_states(model, states[0], G, frame))
    klist = kpts + [k_end]
    prod = 1.0 + 0.0j
    for i in range(len(states) - 1):
        prod *= _link(model, frame, klist[i], states[i],
                      klist[i + 1], states[i + 1])
    return float(np.angle(prod))


def berry_curvature(model: TightBindingModel, mesh: int, n_occ: int = 1,
                    frame: str = "lowdin", solver: str = "dense",
                    gap_min: Optional[float] = None) -> np.ndarray:
    """Lattice Berry curvature (plaquette fluxes) of the lowest
    ``n_occ`` bands on a mesh x mesh grid of the 2D Brillouin zone.

    Returns an (mesh, mesh) array of fluxes in [-pi, pi]; their sum is
    2 pi times the Chern number.  Entry (i, j) belongs to the plaquette
    with corners (i/N) b1 + (j/N) b2 and (i+1)/N, (j+1)/N.  frame and
    solver as in :func:`berry_phase`; in the atomic frame the wrapped
    boundary points are evaluated explicitly rather than identified
    modulo the zone.

    Orientation (since 0.15.0): each flux is the phase of the link
    product taken counterclockwise in the Cartesian (k_x, k_y) plane,
    whatever the order of the lattice vectors.  Before, the loop always
    ran b1 first and then b2, which is clockwise when the lattice
    vectors are left-handed (a1 x a2 < 0), so the fluxes, the Chern
    number, `band_curvatures` and `berry_dipole` changed sign when the
    two lattice vectors of the same crystal were listed in the other
    order (the Haldane model gave C = -1 while sigma_xy = +e^2/h).

    gap_min (new in 0.16.0): when given, the direct gap between band
    ``n_occ`` and band ``n_occ + 1`` must be at least ``gap_min`` (eV)
    at every grid point, or the call is refused (see
    :func:`chern_number`).  None (the default here) skips the check;
    it is never applied when ``n_occ`` is the number of bands.

    Since 0.14.0 the dense solver assembles and diagonalizes all grid
    points at once and takes the link determinants as array operations
    (the same links as before; the fluxes agree with the former
    point-by-point loop to rounding, 1e-12 in the tests).
    """
    if model.cell is None or model.cell.shape != (2, 2):
        raise ValueError("berry_curvature needs a 2D periodic model")
    N = int(mesh)
    if N < 1:
        raise ValueError("mesh must be a positive number of points")
    if frame not in ("lowdin", "atomic"):
        raise ValueError("frame must be 'lowdin' or 'atomic'")
    if not 1 <= int(n_occ) <= model.nao:
        raise ValueError(f"n_occ must lie in [1, {model.nao}] (the number "
                         "of bands of this model)")
    if gap_min is not None and not (np.isfinite(gap_min) and gap_min >= 0):
        raise ValueError("gap_min (eV) must be a finite number >= 0")
    check = gap_min is not None and int(n_occ) < model.nao
    if solver != "dense":
        gaps = [] if check else None
        F = _berry_curvature_loop(model, N, n_occ, frame, solver, gaps)
        if check:
            _refuse_small_gap(np.asarray(gaps), gap_min, n_occ)
        return _counterclockwise(model, F)
    recip = 2.0 * np.pi * np.linalg.inv(model.cell).T
    b1, b2 = recip[0], recip[1]
    n_pts = N if frame == "lowdin" else N + 1
    ii, jj = np.meshgrid(np.arange(n_pts), np.arange(n_pts), indexing="ij")
    K = ((ii / N)[..., None] * b1 + (jj / N)[..., None] * b2).reshape(-1, 2)
    st = _states_many(model, K, int(n_occ), frame, gaps=check)
    if check:
        st, gap = st
        _refuse_small_gap(gap, gap_min, n_occ, K)
    st = st.reshape(n_pts, n_pts, model.nao, int(n_occ))
    Kg = K.reshape(n_pts, n_pts, 2)
    if frame == "lowdin":
        def at(di, dj):                  # periodic: index modulo N
            return np.roll(st, (-di, -dj), axis=(0, 1))

        def kat(di, dj):
            return np.roll(Kg, (-di, -dj), axis=(0, 1))
    else:
        def at(di, dj):
            return st[di:di + N, dj:dj + N]

        def kat(di, dj):
            return Kg[di:di + N, dj:dj + N]
    corners = [(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)]
    prod = None
    for (a0, a1), (c0, c1) in zip(corners[:-1], corners[1:]):
        u = _links_many(model, frame, kat(a0, a1), at(a0, a1),
                        kat(c0, c1), at(c0, c1))
        prod = u if prod is None else prod * u
    return _counterclockwise(model, np.angle(prod).astype(float))


def _refuse_small_gap(gap, gap_min, n_occ, K=None):
    """Refuse a grid on which the occupied bands touch the empty ones
    (new in 0.16.0): the Chern number of the lowest n_occ bands is not
    defined there, and the lattice sum would still return an integer."""
    bad = int(np.argmin(gap))
    if not gap[bad] >= gap_min:
        where = "" if K is None else f" at k = {np.round(K[bad], 6).tolist()}"
        raise ValueError(
            f"the direct gap above the {int(n_occ)} occupied bands is "
            f"{gap[bad]:.3g} (< gap_min = {gap_min:g}){where}: the occupied "
            "bands touch the empty ones there, so their Chern number is "
            "not defined; check n_occ (a degenerate pair must be counted "
            "together) or the model, or lower gap_min")


def _counterclockwise(model, F):
    """Plaquette fluxes oriented counterclockwise in Cartesian k-space.
    The links run b1, then b2, which is counterclockwise only when
    b1 x b2 > 0, i.e. det(cell) > 0; for a left-handed cell the loop is
    reversed, which negates every flux (the phase of the reversed loop
    is the complex conjugate).  New in 0.15.0; before, a left-handed
    cell gave the opposite sign."""
    if np.linalg.det(model.cell) < 0.0:
        return -F
    return F


def _bloch_periodic_many(model, K):
    """`_bloch_periodic` for every row of K: (nk, n, n) H and S, the
    same blocks and Hermitization, assembled with one array operation
    per block (new in 0.14.0)."""
    if hasattr(model, "bloch_periodic"):          # a KSpaceModel
        HS = [model.bloch_periodic(k) for k in K]
        H = np.array([h for h, _ in HS])
        S = np.array([s for _, s in HS]) if model.has_overlap() else None
        return H, S
    nk, n = K.shape[0], model.nao
    H = np.zeros((nk, n, n), dtype=complex)
    S = np.zeros((nk, n, n), dtype=complex)
    overlap = model.has_overlap()
    for i, j, image, Hb, Sb in model._hops:
        oi, oj = model.offsets[i], model.offsets[j]
        R = np.asarray(image, dtype=float) @ model.cell
        ph = np.exp(1j * (K @ R))[:, None, None]
        ni, nj = Hb.shape
        onsite = (i == j) and not any(image)
        if Sb is None:
            Sb = np.zeros_like(Hb)
        H[:, oi:oi + ni, oj:oj + nj] += ph * Hb
        S[:, oi:oi + ni, oj:oj + nj] += ph * Sb
        if not onsite:
            H[:, oj:oj + nj, oi:oi + ni] += np.conj(ph) * Hb.conj().T
            S[:, oj:oj + nj, oi:oi + ni] += np.conj(ph) * Sb.conj().T
    if overlap:
        given = model._onsite_S_given()
        for i in range(len(model.norb)):
            if i not in given:
                oi = model.offsets[i]
                S[:, oi:oi + model.norb[i], oi:oi + model.norb[i]] += \
                    np.eye(model.norb[i], dtype=complex)
        S = 0.5 * (S + np.conj(np.swapaxes(S, 1, 2)))
    else:
        S = None
    return 0.5 * (H + np.conj(np.swapaxes(H, 1, 2))), S


def _states_many(model, K, n_occ, frame, gaps=False):
    """The occupied frames of `_get_states` (dense solver) at every row
    of K, shape (nk, nao, n_occ), in blocks of k-points that keep the
    stacked matrices near 16 MB.  With ``gaps`` (new in 0.15.0) also the
    direct gap e_{n_occ} - e_{n_occ - 1} above the occupied bands at
    every k, shape (nk,)."""
    size = max(1, (1 << 20) // max(1, model.nao * model.nao))
    if K.shape[0] <= size:
        return _states_block(model, K, n_occ, frame, gaps)
    parts = [_states_block(model, K[s:s + size], n_occ, frame, gaps)
             for s in range(0, K.shape[0], size)]
    if not gaps:
        return np.concatenate(parts)
    return (np.concatenate([p[0] for p in parts]),
            np.concatenate([p[1] for p in parts]))


def _gap_above(e, n_occ):
    """Direct gap above the lowest n_occ eigenvalues of each row; 0 where
    no empty band is left."""
    if n_occ < e.shape[1]:
        return e[:, n_occ] - e[:, n_occ - 1]
    return np.zeros(e.shape[0])


def _states_block(model, K, n_occ, frame, gaps=False):
    if frame == "lowdin":
        H, S = _bloch_periodic_many(model, K)
    else:
        H, S = model._bloch_many(K)
    if S is None:
        e, v = np.linalg.eigh(H)
        c = v[:, :, :n_occ]
        return (c, _gap_above(e, n_occ)) if gaps else c
    w, V = np.linalg.eigh(S)
    if frame == "lowdin" and w.min() <= 1e-10:
        raise ValueError(
            "berry: S(k) is not positive definite at some k "
            f"(min overlap eigenvalue {w.min():.3e}); the Loewdin frame "
            "is undefined for an (over)complete basis here")
    if w.min() > 1e-10:                  # canonical orthogonalization
        X = V / np.sqrt(w)[:, None, :]   # keeps every direction
        Hp = np.conj(np.swapaxes(X, 1, 2)) @ H @ X
        e, v = np.linalg.eigh(Hp)
        c = (X @ v)[:, :, :n_occ]
        gap = _gap_above(e, n_occ)
    else:                                # atomic frame, dropped states
        sol = [gen_eigh(H[i], S[i], eigvals_only=False)
               for i in range(K.shape[0])]
        c = np.array([cv[:, :n_occ] for _, cv in sol])
        gap = np.array([_gap_above(ev[None], n_occ)[0] for ev, _ in sol])
    if frame == "atomic":
        return (c, gap) if gaps else c
    # Loewdin map d = S^(1/2) c
    d = (V * np.sqrt(w)[:, None, :]) @ (np.conj(np.swapaxes(V, 1, 2)) @ c)
    return (d, gap) if gaps else d


def _links_many(model, frame, k_from, s_from, k_to, s_to):
    """`_link` for arrays of k-point pairs (leading axes broadcast)."""
    sh = np.conj(np.swapaxes(s_from, -1, -2))
    if frame == "atomic" and model.has_overlap():
        km = 0.5 * (k_from + k_to)
        d = np.empty(km.shape[:-1], dtype=complex)
        for i in range(km.shape[0]):           # one grid row at a time
            _, Smid = model._bloch_many(km[i])
            d[i] = np.linalg.det(sh[i] @ Smid @ s_to[i])
    else:
        d = np.linalg.det(sh @ s_to)
    if np.any(np.abs(d) < 1e-12):
        raise ValueError("vanishing link overlap; refine the grid")
    return d / np.abs(d)


def _berry_curvature_loop(model, N, n_occ, frame, solver, gaps=None):
    """One k-point at a time (the form used for every solver before
    0.14.0; kept for solver="sparse")."""
    recip = 2.0 * np.pi * np.linalg.inv(model.cell).T
    b1, b2 = recip[0], recip[1]
    if frame == "lowdin":
        # periodic gauge: u(k + b) is identified with u(k); index mod N
        kg = [[(i / N) * b1 + (j / N) * b2 for j in range(N)]
              for i in range(N)]
        st = [[_get_states(model, kg[i][j], n_occ, frame, solver, gaps)
               for j in range(N)] for i in range(N)]

        def K(i, j):
            return kg[i % N][j % N]

        def S(i, j):
            return st[i % N][j % N]
    else:
        kg = [[(i / N) * b1 + (j / N) * b2 for j in range(N + 1)]
              for i in range(N + 1)]
        st = [[_get_states(model, kg[i][j], n_occ, frame, solver, gaps)
               for j in range(N + 1)] for i in range(N + 1)]

        def K(i, j):
            return kg[i][j]

        def S(i, j):
            return st[i][j]

    F = np.empty((N, N))
    for i in range(N):
        for j in range(N):
            u1 = _link(model, frame, K(i, j), S(i, j),
                       K(i + 1, j), S(i + 1, j))
            u2 = _link(model, frame, K(i + 1, j), S(i + 1, j),
                       K(i + 1, j + 1), S(i + 1, j + 1))
            u3 = _link(model, frame, K(i + 1, j + 1), S(i + 1, j + 1),
                       K(i, j + 1), S(i, j + 1))
            u4 = _link(model, frame, K(i, j + 1), S(i, j + 1),
                       K(i, j), S(i, j))
            F[i, j] = float(np.angle(u1 * u2 * u3 * u4))
    return F


def chern_number(model: TightBindingModel, mesh: int = 24, n_occ: int = 1,
                 frame: str = "lowdin", solver: str = "dense",
                 gap_min: Optional[float] = 1e-6) -> float:
    """Chern number of the lowest ``n_occ`` bands (exact integer of the
    lattice field strength; float returned is integer to numerical
    rounding, which the tests pin to 1e-12).  The tests also assert
    that the two frames and the two solvers return the same integer.

    gap_min (new in 0.16.0): the lattice sum returns an integer on any
    grid, even when the occupied bands touch the empty ones and the
    Chern number is not defined.  The direct gap between band ``n_occ``
    and band ``n_occ + 1`` is therefore checked at every grid point, and
    a gap below ``gap_min`` (eV) is refused.  Before 0.16.0 it was not
    checked: gapless graphene (its Dirac points on a mesh of 24) gave
    0, and the lowest band of the Kane-Mele model, which is degenerate
    with the second one, was refused with "vanishing link overlap;
    refine the grid", advice that does not help.  The check sees only the grid
    points; a gap that closes between them is not seen.  gap_min=None
    turns it off.  With ``n_occ`` equal to the number of bands there is
    no gap to check (the Chern number of all bands is 0)."""
    F = berry_curvature(model, mesh, n_occ, frame=frame, solver=solver,
                        gap_min=gap_min)
    return float(F.sum() / (2.0 * np.pi))


def chern_marker(model: TightBindingModel, mu: float,
                 thresh: float = 1e-10) -> np.ndarray:
    """Local (real-space) Chern marker of a *finite* 2D model: the
    per-orbital array m_i = 4 pi Im [P x Q y P]_ii (Angstrom^2; one
    entry per orbital, in the model's orbital order, so a site's value
    is the sum over its orbitals), following
    R. Bianco and R. Resta, Phys. Rev. B 84, 241106(R) (2011), with P
    the projector on states below mu, Q = 1 - P, and x, y the
    site-diagonal position operators.

    Summed over a bulk region and divided by that region's area, the
    marker estimates the Chern number of the underlying periodic
    system; summed over the *whole* finite system it vanishes exactly
    (Im Tr[P x Q y] = 0 identically -- the same identity that makes a
    bounded system's DC Hall response zero), the bulk value being
    compensated at the edges.  Both statements are asserted in the
    tests against the package's chern_number on the periodic Haldane
    model, and the sign convention here is fixed by that agreement
    (which in turn is pinned to sigma_xy = C e^2/h by the TKNN test).

    Orthogonal bases only (the projector construction assumes an
    orthonormal site basis); overlap models are refused.
    """
    if model.cell is not None:
        raise ValueError("chern_marker works on finite models; use "
                         "chern_number for periodic ones")
    if model.has_overlap():
        raise ValueError("chern_marker supports orthogonal bases only")
    if model.positions.shape[1] < 2:
        raise ValueError("chern_marker needs two dimensions")
    H, _ = model.bloch(None)
    e, c = eigh(H)
    occ = c[:, e < mu]
    P = occ @ occ.conj().T
    Q = np.eye(len(H), dtype=complex) - P
    # orbital positions (site position repeated per orbital)
    xpos = np.repeat(model.positions[:, 0], model.norb)
    ypos = np.repeat(model.positions[:, 1], model.norb)
    M = P @ (xpos[:, None] * (Q @ (ypos[:, None] * P)))
    return 4.0 * np.pi * np.imag(np.diag(M))
