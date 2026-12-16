"""Point defects in supercells: build them, find their levels, and see
which transitions make their absorption (new in 0.17.0).

A defect such as a missing atom adds states inside the band gap, and
those states absorb light below the gap. To compute that absorption
one repeats the defect in a supercell; the defect then interacts with
its periodic copies, its levels spread into bands, and the result
depends on the cell size until the copies are far enough apart. These
tools follow the procedure of the MoS2 vacancy study cited below.

`supercell` repeats a model, `remove_sites` takes atoms out (a
vacancy), and `site_weights` measures how much of each state lies on
chosen atoms. `defect_bands` finds the in-gap bands with their mean
energy and width (the width shows how strongly the copies still
interact). `sigma_by_transition` splits the optical conductivity of
`sigma_optical` by the kind of the two states of each transition:
defect -> defect, valence -> defect, defect -> conduction or
valence -> conduction. A state counts as a defect state when more than
a quarter of it (Mulliken weight) lies on the chosen atoms and, if a
window is given, its energy is inside it; the parts add up to the
total. `integrated_absorption` and `absorption_per_defect` give the
area under the sub-gap conductivity and that area per defect,

    A_sub = int sigma d(hbar omega),   kappa = A_sub A_cell / n_defects,

which stops depending on the cell size once the defects no longer
interact, so it is the number to compare between cells.
`mirror_operator` and `symmetry_labels` tell even from odd states under
the mirror plane of a layer; light polarized in the plane only connects
states of the same parity.

Source of the procedure: T. M. Mahim, M. M. Rahman and A. S. M. Mohsin,
"Sub-gap optical absorption of sulfur vacancies in monolayer MoS2:
supercell size effects, vacancy arrangement, and a machine-learning
Hamiltonian model", Materials Today Communications, 116944 (2026),
doi:10.1016/j.mtcomm.2026.116944, Sections 2.2 and 3.1 to
3.3 and Supplementary Section S3.

What the tests hold these tools to: a pristine supercell gives the same
bands and the same optical conductivity as the primitive cell on the
equivalent k-mesh, to rounding; the transition classes add up to the
total of `sigma_optical`; a vacancy in a gapped layer gives an in-gap
band whose width shrinks quickly with the cell size while the absorption
per defect settles; and in a three-atom layer every state is even or
odd under the mirror and in-plane matrix elements between opposite
parities vanish.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from numpy.typing import ArrayLike

from .eigsolve import _eig_chunks, gen_eigh
from .kubo import _check_T, _velocity
from .model import TightBindingModel, check_kgrid, fermi_dirac

__all__ = ["supercell", "remove_sites", "site_weights", "DefectBand",
           "defect_bands", "sigma_by_transition", "integrated_absorption",
           "absorption_per_defect", "mirror_operator", "symmetry_labels"]


def _plain(model, name):
    """Stop early for a model without hopping blocks (a KSpaceModel says
    so itself when its blocks are asked for)."""
    model._hops


# ---------------------------------------------------------------------------
# building defects
# ---------------------------------------------------------------------------
def supercell(model: TightBindingModel, size: Union[int, Sequence[int]]
              ) -> TightBindingModel:
    """The model repeated size[0] x size[1] x ... times along its lattice
    vectors.

    The sites of copy n = (n1, n2, ...) come in the order of the
    original sites, copy after copy (n1 slowest); site i of copy n has
    the index (copy number) * nsite + i. Dipole blocks are copied too.
    """
    _plain(model, "supercell")
    if model.cell is None:
        raise ValueError("a finite model has no lattice to repeat")
    p = model.cell.shape[0]
    size = (int(size),) * p if np.isscalar(size) else tuple(
        int(s) for s in size)
    if len(size) != p or min(size) < 1:
        raise ValueError(f"size must give {p} positive repeat counts")
    ns = len(model.norb)
    copies = list(product(*[range(s) for s in size]))
    number = {n: c for c, n in enumerate(copies)}
    pos = np.concatenate([model.positions + np.asarray(n) @ model.cell
                          for n in copies])
    cell = np.asarray(size)[:, None] * model.cell
    big = TightBindingModel(pos, np.tile(model.norb, len(copies)), cell)
    sz = np.asarray(size)
    for i, j, image, Hb, Sb in model._hops:
        im = np.asarray(image, dtype=int)
        for n in copies:
            m = np.asarray(n) + im
            new_image = tuple(int(x) for x in np.floor_divide(m, sz))
            target = number[tuple(int(x) for x in np.mod(m, sz))]
            big.add_hop(number[n] * ns + i, target * ns + j, new_image,
                        Hb, Sb)
    for i, X in model._dipoles.items():
        for c in range(len(copies)):
            big.set_dipole(c * ns + i, X)
    return big


def remove_sites(model: TightBindingModel, sites: Sequence[int]
                 ) -> TightBindingModel:
    """The model without the given sites (a vacancy, or several), with
    every block that touches them removed. The other sites keep their
    order."""
    _plain(model, "remove_sites")
    ns = len(model.norb)
    drop = {model._site_index(s) for s in np.atleast_1d(sites)}
    if len(drop) == ns:
        raise ValueError("cannot remove every site")
    keep = [i for i in range(ns) if i not in drop]
    new_index = {old: new for new, old in enumerate(keep)}
    out = TightBindingModel(model.positions[keep], model.norb[keep],
                            model.cell)
    for i, j, image, Hb, Sb in model._hops:
        if i in new_index and j in new_index:
            out.add_hop(new_index[i], new_index[j], image, Hb, Sb)
    for i, X in model._dipoles.items():
        if i in new_index:
            out.set_dipole(new_index[i], X)
    return out


# ---------------------------------------------------------------------------
# where the states are
# ---------------------------------------------------------------------------
def _orbital_mask(model, sites):
    sites = [model._site_index(s) for s in np.atleast_1d(sites)]
    mask = np.zeros(model.nao, dtype=bool)
    for s in sites:
        mask[model.offsets[s]:model.offsets[s + 1]] = True
    return mask


def _mulliken(c, S, mask):
    """Mulliken weight of each state (columns of c) on the orbitals in
    mask: Re sum_{mu in mask} c_mu* (S c)_mu."""
    Sc = c if S is None else S @ c
    return np.real(np.sum(np.conj(c[..., mask, :]) * Sc[..., mask, :],
                          axis=-2))


def _states(model, kpts, weights, thresh, directions=()):
    """Like `_eig_chunks`, but also yields S for the same k-points."""
    K = model._karray(kpts)
    w = np.asarray(weights, dtype=float).ravel()
    size = max(1, (1 << 20) // max(1, model.nao ** 2))
    for start in range(0, K.shape[0], size):
        Kc, wc = K[start:start + size], w[start:start + size]
        _, S = model._bloch_many(Kc)
        p = 0
        for wb, e, c, der in _eig_chunks(model, Kc, wc, thresh=thresh,
                                         vectors=True,
                                         directions=directions):
            m = len(wb)
            yield wb, e, c, der, (None if S is None else S[p:p + m])
            p += m


def _grid(model, mesh, kpts, weights):
    if mesh is not None:
        return model.monkhorst_pack(mesh)
    if kpts is not None:
        return check_kgrid(kpts, weights)
    if model.cell is not None:
        raise ValueError("periodic model: give mesh or kpts")
    return [None], np.array([1.0])


def site_weights(model: TightBindingModel, sites: Sequence[int],
                 mesh=None, kpts=None, weights=None, thresh: float = 1e-10
                 ) -> Tuple[np.ndarray, np.ndarray]:
    """Energies and Mulliken weights on the given sites of every state.

    Returns (energies, weights), both of shape (nk, nbands); a weight is
    the part of the state that lies on the orbitals of ``sites`` (1 when
    it lies there completely)."""
    mask = _orbital_mask(model, sites)
    kpts, weights = _grid(model, mesh, kpts, weights)
    E, W = [], []
    for _, e, c, _, S in _states(model, kpts, weights, thresh):
        E.append(e)
        W.append(_mulliken(c, S, mask))
    return np.concatenate(E), np.concatenate(W)


@dataclass
class DefectBand:
    """One band of defect states: its index (counted from the lowest
    band), its mean energy and its width over the k-points (eV), and its
    mean weight on the defect atoms."""
    index: int
    energy: float
    width: float
    weight: float


def defect_bands(model: TightBindingModel, sites: Sequence[int],
                 mesh=None, kpts=None, weights=None,
                 window: Optional[Tuple[float, float]] = None,
                 min_weight: float = 0.25, thresh: float = 1e-10
                 ) -> List[DefectBand]:
    """The bands whose states lie mostly on the given sites.

    A band counts when its weight on ``sites``, averaged over the
    k-points, exceeds ``min_weight`` and (with a window) its mean energy
    lies inside ``window = (lowest, highest)``. For a vacancy pass the
    atoms around it. The widths show how strongly the defect still
    interacts with its periodic copies: they shrink as the cell grows.
    """
    kpts, w = _grid(model, mesh, kpts, weights)
    E, W = site_weights(model, sites, kpts=kpts, weights=w, thresh=thresh)
    w = np.asarray(w) / np.sum(w)
    out = []
    for n in range(E.shape[1]):
        mean_w = float(w @ W[:, n])
        mean_e = float(w @ E[:, n])
        if mean_w <= min_weight:
            continue
        if window is not None and not window[0] <= mean_e <= window[1]:
            continue
        out.append(DefectBand(n, mean_e, float(np.ptp(E[:, n])), mean_w))
    return out


# ---------------------------------------------------------------------------
# which transitions absorb
# ---------------------------------------------------------------------------
def sigma_by_transition(model: TightBindingModel, omega: ArrayLike,
                        mu: float, sites: Sequence[int], mesh=None,
                        kpts=None, weights=None, T: float = 300.0,
                        eta: float = 0.05, direction: int = 0,
                        spin: float = 2,
                        window: Optional[Tuple[float, float]] = None,
                        min_weight: float = 0.25, thresh: float = 1e-10,
                        lineshape: str = "gaussian"
                        ) -> Dict[str, np.ndarray]:
    """The optical conductivity of :func:`hamop.sigma_optical`, split by
    the kind of the two states of each transition.

    sites : the atoms that define the defect (for a vacancy, its
        neighbors).
    window : optional (lowest, highest) energy range for defect states;
        a state outside it never counts as a defect state.
    min_weight : the Mulliken weight on ``sites`` above which a state
        is a defect state (0.25, as in the study cited in the module).

    Other states are "valence" below mu and "conduction" above it. The
    result maps "from->to" (for example "valence->defect") to the part
    of sigma in units of e^2/(4 hbar), and "total" to the sum, which
    equals sigma_optical with the same arguments.
    """
    omega = np.atleast_1d(np.asarray(omega, dtype=float))
    if not np.all(omega > 0) or not np.all(np.isfinite(omega)):
        raise ValueError("omega must be positive, finite photon energies")
    if not eta > 0:
        raise ValueError("eta (the line width, eV) must be > 0")
    if lineshape not in ("gaussian", "lorentzian"):
        raise ValueError("lineshape must be gaussian or lorentzian")
    _check_T(T)
    if not 0.0 <= min_weight < 1.0:
        raise ValueError("min_weight must be in [0, 1)")
    mask = _orbital_mask(model, sites)
    kpts, weights = _grid(model, mesh, kpts, weights)
    area = 1.0 if model.cell is None else model.cell_volume
    names = np.array(["valence", "conduction", "defect"])
    parts: Dict[str, np.ndarray] = {}
    for w, e, c, der, S in _states(model, kpts, weights, thresh,
                                   directions=(direction,)):
        M = _velocity(model, e, c, der[direction], direction)
        f = fermi_dirac(e, mu, T)
        kind = np.where(e < mu, 0, 1)
        is_defect = _mulliken(c, S, mask) > min_weight
        if window is not None:
            is_defect &= (e >= window[0]) & (e <= window[1])
        kind = np.where(is_defect, 2, kind)
        dE = e[:, None, :] - e[:, :, None]          # E_m - E_n
        df = f[:, :, None] - f[:, None, :]          # f_n - f_m
        mask_t = (dE > 1e-3) & (df != 0.0)
        frm = np.broadcast_to(kind[:, :, None], dE.shape)[mask_t]
        to = np.broadcast_to(kind[:, None, :], dE.shape)[mask_t]
        dEm = dE[mask_t]
        Wt = (np.broadcast_to(w[:, None, None], dE.shape)[mask_t]
              * df[mask_t] * np.abs(M[mask_t]) ** 2 / dEm)
        if lineshape == "gaussian":
            g = np.exp(-0.5 * ((dEm[None] - omega[:, None]) / eta) ** 2) \
                / (eta * np.sqrt(2.0 * np.pi))
        else:
            g = (eta / np.pi) / ((dEm[None] - omega[:, None]) ** 2
                                 + eta ** 2)
        for a in range(3):
            for b in range(3):
                sel = (frm == a) & (to == b)
                if not np.any(sel):
                    continue
                key = f"{names[a]}->{names[b]}"
                val = g[:, sel] @ Wt[sel]
                parts[key] = parts.get(key, 0.0) + val
    scale = spin * 4.0 * np.pi / area
    out = {k: np.asarray(v) * scale for k, v in sorted(parts.items())}
    out["total"] = sum(out.values()) if out else np.zeros_like(omega)
    return out


def integrated_absorption(omega: ArrayLike, sigma: ArrayLike,
                          lower: float, upper: float) -> float:
    """The area under sigma between photon energies ``lower`` and
    ``upper`` (trapezoid rule on the given points, with the ends
    interpolated): units of sigma times eV, sigma0 eV for sigma in
    e^2/(4 hbar). For the sub-gap absorption of a defect, integrate from
    just above zero to a little below the gap (the study cited in the
    module used 0.15 eV to Eg - 0.2 eV)."""
    x = np.asarray(omega, dtype=float)
    y = np.asarray(sigma, dtype=float)
    if x.ndim != 1 or x.shape != y.shape or x.size < 2:
        raise ValueError("omega and sigma must be 1-D of the same length")
    if np.any(np.diff(x) <= 0):
        raise ValueError("omega must increase")
    lo, hi = float(lower), float(upper)
    if not (x[0] <= lo < hi <= x[-1]):
        raise ValueError("the window must lie inside the omega range")
    inside = (x > lo) & (x < hi)
    xs = np.concatenate([[lo], x[inside], [hi]])
    ys = np.concatenate([[np.interp(lo, x, y)], y[inside],
                         [np.interp(hi, x, y)]])
    return float(np.sum(0.5 * (ys[1:] + ys[:-1]) * np.diff(xs)))


def absorption_per_defect(omega: ArrayLike, sigma: ArrayLike,
                          cell_area: float, n_defects: int, lower: float,
                          upper: float) -> float:
    """kappa = A_sub A_cell / n_defects: the integrated sub-gap
    absorption per defect (sigma0 eV Angstrom^2 for sigma in e^2/(4 hbar)
    and the area in Angstrom^2). Unlike A_sub it does not depend on the
    cell size once the defects no longer interact. Multiplied by pi alpha
    and a defect density (1/Angstrom^2) it gives the integrated
    absorbance of a free-standing sheet (eV) in the weak-absorption
    limit; :func:`hamop.sheet_optics` gives the full expressions."""
    if not (np.isfinite(cell_area) and cell_area > 0):
        raise ValueError("cell_area must be > 0")
    if int(n_defects) < 1:
        raise ValueError("n_defects must be >= 1")
    return integrated_absorption(omega, sigma, lower, upper) * \
        float(cell_area) / int(n_defects)


# ---------------------------------------------------------------------------
# mirror symmetry of a layer
# ---------------------------------------------------------------------------
def mirror_operator(model: TightBindingModel, orbital_parity: ArrayLike,
                    k: Optional[ArrayLike] = None, axis: int = 2,
                    plane: float = 0.0, tol: float = 1e-6) -> np.ndarray:
    """The reflection x_axis -> 2 plane - x_axis as a matrix on the
    orbitals, for Bloch states at a wave vector k in the mirror plane
    (in the atom-centered gauge of the model it does not depend on k).

    orbital_parity : +1 or -1 for every orbital (length nao, in the
        model's order): how each orbital changes under the reflection
        about its own atom (for z -> -z: s, p_x, p_y, d_xy, d_x2-y2 and
        d_z2 are +1; p_z, d_xz and d_yz are -1).
    axis : the Cartesian axis normal to the mirror plane (2 for the
        horizontal mirror of a layer in the x-y plane).

    Every atom must have an image of the same kind (same orbital count)
    at the reflected position, up to a lattice vector; otherwise the
    model has no such mirror and a ValueError says which atom fails. The
    wave vector must lie in the mirror plane.
    """
    par = np.asarray(orbital_parity, dtype=float).ravel()
    if par.shape != (model.nao,) or not np.all(np.abs(par) == 1):
        raise ValueError("orbital_parity needs +1 or -1 for each of the "
                         f"{model.nao} orbitals")
    pos = model.positions
    dim = pos.shape[1]
    if not 0 <= axis < dim:
        raise ValueError(f"axis must be in [0, {dim})")
    k = model._kvec(k)
    if abs(k[axis]) > 1e-12:
        raise ValueError("k must lie in the mirror plane")
    ref = pos.copy()
    ref[:, axis] = 2.0 * plane - ref[:, axis]
    U = np.zeros((model.nao, model.nao), dtype=complex)
    cell = model.cell
    for i in range(len(model.norb)):
        found = None
        for j in range(len(model.norb)):
            d = pos[j] - ref[i]
            if cell is not None:
                frac = np.linalg.lstsq(cell.T, d, rcond=None)[0]
                R = np.rint(frac) @ cell
            else:
                R = np.zeros(dim)
            if np.linalg.norm(d - R) < tol:
                found = (j, R)
                break
        if found is None or model.norb[found[0]] != model.norb[i]:
            raise ValueError(f"site {i} has no mirror image of the same "
                             "kind")
        j = found[0]
        oi, oj, n = model.offsets[i], model.offsets[j], model.norb[i]
        # In the atom-centered gauge the Bloch phase of an orbital is
        # exp(i k . (its position)), which the reflection leaves alone
        # for k in the mirror plane: M |i, k> = parity |j, k>, with no
        # phase even when the image atom sits in another cell.
        U[oj:oj + n, oi:oi + n] = np.diag(par[oi:oi + n])
    return U


def symmetry_labels(model: TightBindingModel, U: ArrayLike,
                    k: Optional[ArrayLike] = None, degenerate: float = 1e-8,
                    thresh: float = 1e-10, check: float = 1e-8
                    ) -> Tuple[np.ndarray, np.ndarray]:
    """Energies of the states at k and the eigenvalue of the symmetry
    operator U (an orbital matrix such as :func:`mirror_operator`) for
    each: +1 (even) or -1 (odd) for a mirror. Degenerate states are
    combined into states of definite symmetry first. U must commute with
    H(k) and S(k); it is checked, and a ValueError is raised if not."""
    H, S = model.bloch(k)
    U = np.asarray(U, dtype=complex)
    scale = max(1.0, float(np.max(np.abs(H))))
    if (np.max(np.abs(U @ H - H @ U)) > check * scale
            or np.max(np.abs(U @ S - S @ U)) > check):
        raise ValueError("U does not commute with H(k) and S(k): it is "
                         "not a symmetry of the model at this k")
    e, c = gen_eigh(H, S, thresh=thresh, eigvals_only=False)
    lab = np.empty(len(e), dtype=complex)
    start = 0
    while start < len(e):
        stop = start + 1
        while stop < len(e) and e[stop] - e[stop - 1] < degenerate:
            stop += 1
        cg = c[:, start:stop]
        lab[start:stop] = np.linalg.eigvals(cg.conj().T @ S @ U @ cg)
        start = stop
    if np.allclose(lab.imag, 0.0, atol=1e-8):
        lab = lab.real
    return e, lab
