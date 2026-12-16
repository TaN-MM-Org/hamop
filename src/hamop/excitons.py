"""Excitons in a thin layer: the bound electron-hole pairs that shape
the absorption of 2D semiconductors (new in 0.17.0).

The Kubo formula of :func:`hamop.sigma_optical` treats the excited
electron and the hole it leaves behind as independent. In a monolayer
they attract each other strongly, because the field lines between them
run mostly through the vacuum or a weak substrate, and they form
excitons bound by a few hundred meV. Two tools are here.

`wannier_exciton` solves the hydrogen-like equation of one electron-hole
pair with parabolic bands and the interaction of a thin layer,

    W(q) = 2 pi e^2 / [q (eps + r0 q)],

the Rytova-Keldysh form: eps is the average dielectric constant of the
media on the two sides, and r0 the screening length of the layer
itself (r0 = 2 pi chi_2D). For r0 = 0 it is the 2D hydrogen atom, whose
levels E_n = -4 Ry mu / (eps^2 (2n - 1)^2) the tests reproduce. It gives
the s-states (the bright ones) from a large set of Gaussians, so the
energies converge from above to a few parts in a million.

`exciton_spectrum` solves the Bethe-Salpeter equation on the bands of
any hamop model, in the Tamm-Dancoff form. The exciton states mix
transitions t = (v -> c, k) between occupied and empty bands, with
energies Omega from

    (Ec + scissor - Ev) A_t + sum_t' (2 Kx_tt' - Kd_tt') A_t' = Omega A_t.

The attraction Kd uses W(q) between the charges that the electron and
hole states place on each atom (Loewdin charges, each spread as a
Gaussian of width `smearing`), and the exchange Kx uses the bare
Coulomb interaction between the atom charges of the transition
densities psi_c* psi_v; it is repulsive for the bright (spin-singlet)
excitons and large when electron and hole share the same atoms. The
term with q + G = 0 of the attraction, which diverges like 1/q, is
replaced by its average over the k-point cell around q = 0. The
absorption is

    sigma / sigma0 = (8 pi / (A Nk)) sum_S Omega_S |sum_t A_t* r_t|^2
                     g(hbar omega - Omega_S),

with r_t = M_t / (Ec - Ev) the position matrix elements from the
velocity matrix elements of `sigma_optical`. Without the interaction
this is exactly the Kubo result, which the tests check.

Source of the method: T. M. Mahim, M. M. Rahman and A. S. M. Mohsin,
"Sub-gap optical absorption of sulfur vacancies in monolayer MoS2:
supercell size effects, vacancy arrangement, and a machine-learning
Hamiltonian model", Materials Today Communications, 116944 (2026),
doi:10.1016/j.mtcomm.2026.116944, Section 2.3 and
Supplementary Section S6. The thin-layer interaction is from
N. S. Rytova, Moscow Univ. Phys. Bull. 3, 30 (1967) and L. V. Keldysh,
JETP Lett. 29, 658 (1979).

What the tests hold these tools to: the 2D hydrogen series to 1e-5;
the 1s binding energies published for this model by M. Goryca et al.,
Nat. Commun. 10, 4172 (2019) for MoS2, MoSe2, MoTe2 and WS2 in hBN;
the values of the study above (0.22 eV in hBN and 0.57 eV free
standing for a reduced mass of 0.271); `exciton_spectrum` without the
interaction equals `sigma_optical` to rounding (also with overlap);
the lattice exciton of a two-band model with parabolic bands lies within
5 % of the `wannier_exciton` binding energy and changes by less than 1 %
between 24 x 24 and 36 x 36 meshes (the lattice and the smeared atom
charges make the difference); exchange never lowers a level; and the
results do not change when the crystal is shifted or an atom is moved
by a lattice vector.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Union

import numpy as np
from numpy.typing import ArrayLike

from .eigsolve import _eig_chunks, gen_eigh
from .kubo import _velocity
from .model import E_CHARGE, H_PLANCK

__all__ = ["keldysh_potential", "WannierExciton", "wannier_exciton",
           "ExcitonSpectrum", "exciton_spectrum", "E2", "HBAR2_2ME"]

# e^2 / (4 pi eps0) in eV Angstrom and hbar^2 / (2 m_e) in eV Angstrom^2,
# from CODATA 2018 (electron mass and vacuum permittivity measured; e and h
# exact).
_ME = 9.1093837015e-31
_EPS0 = 8.8541878128e-12
E2 = E_CHARGE / (4.0 * np.pi * _EPS0) * 1e10
HBAR2_2ME = (H_PLANCK / (2.0 * np.pi)) ** 2 / (2.0 * _ME) / E_CHARGE * 1e20


def _check_screening(eps, r0):
    eps, r0 = float(eps), float(r0)
    if not (np.isfinite(eps) and eps > 0):
        raise ValueError("eps (the dielectric constant around the layer) "
                         "must be > 0")
    if not (np.isfinite(r0) and r0 >= 0):
        raise ValueError("r0 (the screening length, Angstrom) must be >= 0")
    return eps, r0


def keldysh_potential(r: ArrayLike, eps: float = 1.0, r0: float = 0.0
                      ) -> np.ndarray:
    """Electron-hole attraction in a thin layer at distance r (Angstrom),
    in eV:

        V(r) = -(pi e^2 / (2 r0)) [H0(eps r / r0) - Y0(eps r / r0)],

    with H0 the Struve and Y0 the Bessel function of the second kind;
    -e^2 / (eps r) for r0 = 0. It is -e^2/(eps r) far away and only
    logarithmic below r0."""
    from scipy.special import struve, y0
    eps, r0 = _check_screening(eps, r0)
    r = np.asarray(r, dtype=float)
    if np.any(r <= 0):
        raise ValueError("r must be > 0")
    if r0 == 0.0:
        return -E2 / (eps * r)
    x = eps * r / r0
    return -(np.pi * E2 / (2.0 * r0)) * (struve(0, x) - y0(x))


# ---------------------------------------------------------------------------
# the hydrogen-like (Wannier) exciton
# ---------------------------------------------------------------------------
_GL_X, _GL_W = np.polynomial.legendre.leggauss(160)


def _gauss_potential(a, eps, r0):
    """Integral of V(r) exp(-a r^2) over the plane, for each a (1/A^2):
    -(2 pi e^2 / sqrt(a)) int_0^inf exp(-t^2) / (eps + 2 r0 sqrt(a) t) dt.
    The integral is taken in s = ln(1 + t / beta), beta = eps / c, which
    removes the near-pole at t = -beta when r0 sqrt(a) >> eps."""
    a = np.asarray(a, dtype=float)
    out = np.empty_like(a)
    if r0 == 0.0:
        return -np.pi ** 1.5 * E2 / (eps * np.sqrt(a))
    c = 2.0 * r0 * np.sqrt(a)
    beta = eps / c
    smax = np.log1p(9.0 / beta)                 # exp(-81) beyond
    s = 0.5 * smax[..., None] * (_GL_X + 1.0)
    t = beta[..., None] * np.expm1(s)
    J = 0.5 * smax * np.sum(_GL_W * np.exp(-t * t), axis=-1) / c
    out[...] = -2.0 * np.pi * E2 / np.sqrt(a) * J
    return out


@dataclass
class WannierExciton:
    """Result of :func:`wannier_exciton`.

    energies : levels of the 1s, 2s, 3s, ... states below the band gap
        (eV, negative).
    radii : root-mean-square electron-hole distance of each state (A).
    """
    energies: np.ndarray
    radii: np.ndarray

    @property
    def binding_energy(self) -> float:
        """Binding energy of the 1s exciton (eV, positive)."""
        return float(-self.energies[0])


def wannier_exciton(reduced_mass: float, eps: float = 1.0, r0: float = 0.0,
                    n_states: int = 3, n_basis: int = 60
                    ) -> WannierExciton:
    """s-states of one electron-hole pair in a thin layer.

    reduced_mass : m_e m_h / (m_e + m_h) in units of the electron mass.
    eps : average dielectric constant of the media on the two sides,
        (eps_top + eps_bottom) / 2.
    r0 : screening length of the layer in Angstrom (r0 = 2 pi chi_2D).
        Use 0 for a bare 1/(eps r) attraction.
    n_states : how many s-states to return.
    n_basis : number of Gaussians exp(-a r^2); the exponents are spread
        evenly in log scale over a range set by the 2D Bohr radius.

    For example, MoS2 in hBN (reduced mass 0.27, eps 4.4, r0 34 A) has a
    1s binding energy of about 0.22 eV.
    """
    mu = float(reduced_mass)
    if not (np.isfinite(mu) and mu > 0):
        raise ValueError("reduced_mass must be > 0 (electron masses)")
    eps, r0 = _check_screening(eps, r0)
    n_states, n_basis = int(n_states), int(n_basis)
    if n_states < 1 or n_basis < 2 * n_states + 10:
        raise ValueError("need n_states >= 1 and n_basis >= 2 n_states "
                         "+ 10")
    # length scales: the Bohr radius eps hbar^2 / (mu m e^2), and r0
    aB = 2.0 * eps * HBAR2_2ME / (mu * E2)      # Angstrom
    big = max(aB, r0 / eps) * (2.0 * n_states) ** 2 * 4.0
    small = min(aB, 1.0) * 1e-3
    alpha = np.geomspace(1.0 / big ** 2, 1.0 / small ** 2, n_basis)
    A = alpha[:, None] + alpha[None, :]
    S = np.pi / A
    T = (HBAR2_2ME / mu) * 4.0 * np.pi * np.outer(alpha, alpha) / A ** 2
    V = _gauss_potential(A, eps, r0)
    e, c = gen_eigh(T + V, S, thresh=1e-11 * float(np.max(S)),
                    eigvals_only=False)
    e, c = e[:n_states], c[:, :n_states]
    # <r^2> = sum c_i c_j pi / A^2
    r2 = np.einsum("in,ij,jn->n", c, np.pi / A ** 2, c)
    if np.any(e >= 0):
        raise ValueError("fewer bound s-states than n_states; lower "
                         "n_states")
    return WannierExciton(energies=e, radii=np.sqrt(r2))


# ---------------------------------------------------------------------------
# Bethe-Salpeter equation on a lattice model
# ---------------------------------------------------------------------------
@dataclass
class ExcitonSpectrum:
    """Result of :func:`exciton_spectrum`.

    omega, sigma : photon energies (eV) and the absorption with the
        electron-hole interaction, sigma / sigma0 with sigma0 = e^2/4hbar.
    energies : exciton energies Omega_S, lowest first (eV).
    strengths : Omega_S |sum_t A_t* r_t|^2 of each state, averaged over
        the requested directions (eV A^2); the brightness of the state.
    lowest_transition : the smallest transition energy Ec + scissor - Ev
        in the active space (eV), the gap without the interaction.
    amplitudes : the exciton wave functions A_t (columns), when asked
        for; rows follow `transitions`.
    transitions : (k index, valence band, conduction band) of each row.
    """
    omega: np.ndarray
    sigma: np.ndarray
    energies: np.ndarray
    strengths: np.ndarray
    lowest_transition: float
    transitions: np.ndarray
    amplitudes: Optional[np.ndarray] = None

    def binding_energy(self, bright: float = 1e-3) -> float:
        """lowest_transition minus the energy of the lowest exciton whose
        strength is at least ``bright`` times the largest one (eV)."""
        s = self.strengths
        i = int(np.argmax(s >= bright * float(np.max(s))))
        return float(self.lowest_transition - self.energies[i])


def _site_sum(X, offsets, axis):
    """Sum over the orbitals of each site along ``axis``."""
    return np.add.reduceat(X, offsets[:-1], axis=axis)


def _lattice_g(recip, gmax):
    """Reciprocal lattice vectors with |G| <= gmax (2D cell)."""
    b1, b2 = recip
    # the shortest distance between rows of the lattice bounds n1, n2
    area = np.linalg.norm(np.cross(np.pad(b1, (0, 3 - b1.size)),
                                   np.pad(b2, (0, 3 - b2.size))))
    n1 = int(np.ceil(gmax * np.linalg.norm(b2) / area)) + 1
    n2 = int(np.ceil(gmax * np.linalg.norm(b1) / area)) + 1
    i, j = np.meshgrid(np.arange(-n1, n1 + 1), np.arange(-n2, n2 + 1),
                       indexing="ij")
    G = i.reshape(-1, 1) * b1 + j.reshape(-1, 1) * b2
    return G[np.linalg.norm(G, axis=1) <= gmax]


def exciton_spectrum(model, omega: ArrayLike, mu: float,
                     mesh: Union[int, Sequence[int]], eps: float,
                     r0: float, n_valence: int = 1, n_conduction: int = 1,
                     scissor: float = 0.0, exchange: bool = True,
                     interaction: bool = True, smearing: float = 0.8,
                     eta: float = 0.04, directions: Sequence[int] = (0, 1),
                     spin: float = 2, lineshape: str = "gaussian",
                     thresh: float = 1e-10, keep_amplitudes: bool = False
                     ) -> ExcitonSpectrum:
    """Absorption of a 2D semiconductor with the electron-hole
    interaction, from the Bethe-Salpeter equation on the model's bands.

    model : a hamop model periodic in two directions (positions may be
        2D or 3D; the layer is the plane of the two lattice vectors).
    omega : photon energies (eV). mu : an energy inside the band gap.
    mesh : the uniform k-mesh (points per lattice vector). The exciton
        must fit into the matching supercell: for a binding energy of a
        few hundred meV in MoS2 that means meshes of about 24 x 24 on
        the primitive cell or more.
    eps, r0 : the screening of the layer as in :func:`wannier_exciton`
        (hBN-encapsulated MoS2: eps = 4.45, r0 = 34 A).
    n_valence, n_conduction : how many bands below and above the gap
        enter. The active space has Nk n_valence n_conduction transitions,
        and the cost grows as its cube.
    scissor : rigid shift of the empty bands (eV), to correct the gap.
    exchange : include the exchange term (spin-singlet excitons).
        False gives the attraction alone.
    interaction : False switches off both terms; the result then equals
        sigma_optical (useful as a check).
    smearing : width of the Gaussian charge on each atom (A).
    eta : width of the Gaussian (or Lorentzian) line (eV).
    directions : in-plane Cartesian axes the strengths are averaged
        over; (0, 1) is unpolarized light at normal incidence.
    spin : 2 for a spinless model whose bands stand for both spins
        (the exchange term is then 2 Kx, that of the bright singlets),
        1 for a model made spinful with `with_spin`.
    keep_amplitudes : keep the exciton wave functions in the result.

    Returns an :class:`ExcitonSpectrum`.
    """
    omega = np.atleast_1d(np.asarray(omega, dtype=float))
    if not np.all(np.isfinite(omega)) or not np.all(omega > 0):
        raise ValueError("omega must be positive, finite photon energies")
    eps, r0 = _check_screening(eps, r0)
    if model.cell is None or model.cell.shape[0] != 2:
        raise ValueError("exciton_spectrum needs a model periodic in two "
                         "directions (a layer)")
    if not (np.isfinite(smearing) and smearing > 0):
        raise ValueError("smearing must be > 0 (Angstrom)")
    if not eta > 0:
        raise ValueError("eta (the line width, eV) must be > 0")
    if lineshape not in ("gaussian", "lorentzian"):
        raise ValueError("lineshape must be gaussian or lorentzian")
    nv, nc = int(n_valence), int(n_conduction)
    if nv < 1 or nc < 1:
        raise ValueError("n_valence and n_conduction must be >= 1")
    directions = tuple(int(d) for d in np.atleast_1d(directions))
    dim = model.positions.shape[1]
    if not directions or any(not 0 <= d < dim for d in directions):
        raise ValueError(f"directions must be axes in [0, {dim})")

    K, w = model.monkhorst_pack(mesh)
    nk = K.shape[0]
    area = model.cell_volume

    # --- bands, eigenvectors and velocity matrix elements on the mesh ---
    E, C, M = [], [], {d: [] for d in directions}
    for _, e, c, der in _eig_chunks(model, K, w, thresh=thresh,
                                    vectors=True, directions=directions):
        E.append(e)
        C.append(c)
        for d in directions:
            M[d].append(_velocity(model, e, c, der[d], d))
    E = np.concatenate(E)
    C = np.concatenate(C)
    M = {d: np.concatenate(M[d]) for d in directions}
    nocc = np.sum(E < mu, axis=1)
    if np.any(nocc != nocc[0]):
        raise ValueError("mu is not inside a gap on the whole mesh (the "
                         "number of occupied bands changes with k)")
    nocc = int(nocc[0])
    nb = E.shape[1]
    if nocc < nv or nocc + nc > nb:
        raise ValueError(f"the model has {nocc} bands below mu and "
                         f"{nb - nocc} above; n_valence, n_conduction "
                         "exceed them")
    iv = np.arange(nocc - nv, nocc)
    ic = np.arange(nocc, nocc + nc)
    # a degenerate group cut in two would make the result depend on how
    # the eigensolver picked vectors inside it
    for lo, hi in ((nocc - nv - 1, nocc - nv), (nocc + nc - 1, nocc + nc)):
        if 0 <= lo and hi < nb and np.min(E[:, hi] - E[:, lo]) < 1e-6:
            raise ValueError("the active space cuts through a degenerate "
                             "group of bands; change n_valence or "
                             "n_conduction")
    Ev, Ec = E[:, iv], E[:, ic]
    dE = Ec[:, None, :] - Ev[:, :, None]            # (nk, nv, nc)
    if np.min(dE) <= 0:
        raise ValueError("a conduction band lies below a valence band")
    # position matrix elements r_t = M_cv / (Ec - Ev), per direction
    R = {d: M[d][:, ic[None, :], iv[:, None]] / dE for d in directions}

    nt = nk * nv * nc
    trans = np.array([(k, v, c) for k in range(nk) for v in range(nv)
                      for c in range(nc)], dtype=int)
    diag = (dE + scissor).reshape(nt)
    if np.min(diag) <= 0:
        raise ValueError("the scissor closes the gap")
    H = np.diag(diag).astype(complex)

    if interaction:
        H -= _direct_term(model, K, _mesh_tuple(model, mesh), C, iv, ic,
                          eps, r0, smearing, area)
        if exchange:
            # 2 Kx for the singlets of a spin-degenerate model (spin = 2);
            # a spinful model (spin = 1) carries the spin in its states
            H += float(spin) * _exchange_term(model, K, C, iv, ic,
                                              smearing, area)
    H = 0.5 * (H + H.conj().T)
    Om, A = np.linalg.eigh(H)

    strengths = np.zeros(nt)
    for d in directions:
        amp = A.conj().T @ R[d].reshape(nt)         # sum_t A_t* r_t
        strengths += np.abs(amp) ** 2
    strengths *= Om / len(directions)

    sig = np.zeros_like(omega)
    for i, hw in enumerate(omega):
        if lineshape == "gaussian":
            g = np.exp(-0.5 * ((hw - Om) / eta) ** 2) / (eta * np.sqrt(
                2.0 * np.pi))
        else:
            g = (eta / np.pi) / ((hw - Om) ** 2 + eta ** 2)
        sig[i] = float(strengths @ g)
    sig *= 4.0 * np.pi * spin / (area * nk)
    return ExcitonSpectrum(omega=omega, sigma=sig, energies=Om,
                           strengths=strengths,
                           lowest_transition=float(np.min(diag)),
                           transitions=trans,
                           amplitudes=A if keep_amplitudes else None)


def _mesh_tuple(model, mesh):
    m = (int(mesh),) * 2 if np.isscalar(mesh) else tuple(int(n) for n in mesh)
    return np.array(m)


def _loewdin_coefficients(model, K, C):
    """S(k)^(1/2) c: coefficients whose squares are the Loewdin weights
    of each orbital, so atom charges add up to one."""
    if not model.has_overlap():
        return C
    _, S = model._bloch_many(K)
    s, U = np.linalg.eigh(S)
    half = (U * np.sqrt(np.clip(s, 0.0, None))[:, None, :]) @ np.conj(
        np.swapaxes(U, 1, 2))
    return half @ C


def _direct_term(model, K, mesh, C, iv, ic, eps, r0, sigma, area):
    """(1/Nk) sum_ab P^cc'_a(k,k') W_ab(k - k') P^vv'_b(k,k')*, as a dense
    (nt, nt) matrix with rows ordered (k, v, c)."""
    nk = K.shape[0]
    nv, nc = len(iv), len(ic)
    L = _loewdin_coefficients(model, K, C)
    Lv, Lc = L[:, :, iv], L[:, :, ic]               # (nk, nao, n)
    tau = model.positions                           # site positions
    off = model.offsets
    recip = model.reciprocal_vectors
    # W_ab(q) depends on k - k' only, which on a uniform mesh takes
    # (2 N1 - 1)(2 N2 - 1) values: compute each once
    idx = np.rint(K @ model.cell.T / (2.0 * np.pi) * mesh).astype(int)
    span = 2 * mesh - 1
    diffs = np.indices(span).reshape(2, -1).T - (mesh - 1)   # (nd, 2)
    Qd = (diffs / mesh) @ recip                     # their q vectors
    gmax = np.sqrt(40.0) / sigma + float(np.max(np.linalg.norm(Qd, axis=1)))
    G = _lattice_g(recip, gmax)                     # exp(-40) beyond
    ph = np.exp(1j * (G @ tau.T))                   # (nG, nsite)
    # the q + G = 0 term: average of W(q) exp(-sigma^2 q^2) over a disc
    # of the area of one k-point cell
    qc = np.sqrt((2.0 * np.pi) ** 2 / area / (np.pi * nk))
    x = 0.5 * qc * (_GL_X + 1.0)
    w0 = (2.0 / qc ** 2) * 2.0 * np.pi * E2 * 0.5 * qc * np.sum(
        _GL_W * np.exp(-(sigma * x) ** 2) / (eps + r0 * x))
    Wd = np.empty((len(Qd), len(off) - 1, len(off) - 1), dtype=complex)
    step = max(1, 4096 // max(1, len(G)))
    for s in range(0, len(Qd), step):
        QG = np.linalg.norm(Qd[s:s + step, None, :] + G[None], axis=-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            f = 2.0 * np.pi * E2 / (QG * (eps + r0 * QG)) * np.exp(
                -(sigma * QG) ** 2)
        f[QG < 1e-12] = w0
        Wd[s:s + step] = ((f[:, :, None] * ph[None]).transpose(0, 2, 1)
                          @ np.conj(ph)) / area
    Kd = np.zeros((nk, nv, nc, nk, nv, nc), dtype=complex)
    for k in range(nk):
        D = idx[k] - idx + (mesh - 1)               # k - k', shifted
        Wab = Wd[np.ravel_multi_index(D.T, span)]   # (nk, nsite, nsite)
        Pc = _site_sum(np.conj(Lc[k])[None, :, :, None]
                       * Lc[:, :, None, :], off, 1)  # (nk, ns, c, c')
        Pv = _site_sum(np.conj(Lv[k])[None, :, :, None]
                       * Lv[:, :, None, :], off, 1)  # (nk, ns, v, v')
        Kd[k] = np.einsum("pacd,pab,pbvw->vcpwd", Pc, Wab,
                          np.conj(Pv)) / nk
    return Kd.reshape(nk * nv * nc, nk * nv * nc)


def _exchange_term(model, K, C, iv, ic, sigma, area):
    """(1/Nk) sum_ab rho^t_a V_ab rho^t'_b*, with rho^t_a the atom-a charge
    of psi_ck* psi_vk and V the bare Coulomb lattice sum without G = 0."""
    nk = K.shape[0]
    L = _loewdin_coefficients(model, K, C)
    Lv, Lc = L[:, :, iv], L[:, :, ic]
    rho = _site_sum(np.conj(Lc)[:, :, None, :] * Lv[:, :, :, None],
                    model.offsets, 1)               # (nk, ns, v, c)
    ns = rho.shape[1]
    rho = rho.transpose(0, 2, 3, 1).reshape(-1, ns)  # rows (k, v, c)
    gmax = np.sqrt(40.0) / sigma
    G = _lattice_g(model.reciprocal_vectors, gmax)
    g = np.linalg.norm(G, axis=1)
    G, g = G[g > 1e-12], g[g > 1e-12]
    v = 2.0 * np.pi * E2 / g * np.exp(-(sigma * g) ** 2)
    ph = np.exp(1j * (G @ model.positions.T))       # (nG, nsite)
    V = (ph.T * v) @ np.conj(ph) / area             # (nsite, nsite)
    return rho @ V @ rho.conj().T / nk
