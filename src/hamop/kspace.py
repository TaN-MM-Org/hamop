"""Models given by their Bloch matrices at any k, as density-functional
codes return them (new in 0.17.0).

Many codes can give H(k) and S(k) in a basis of atomic orbitals at any
wave vector, but not the real-space blocks that `TightBindingModel`
is built from. Rebuilding those blocks from H(k) on a coarse k-mesh is
tempting and wrong when the cell is small: blocks of atom pairs more
than half a cell apart cannot be told from their periodic images, so
blocks of different images are added together and assigned one
displacement. The energies at the mesh points still come out right,
but the k-derivatives, and with them every optical matrix element, do
not. (In the MoS2 vacancy study cited below, this overestimated the
sub-gap absorption of distorted supercells by factors of 66 to 290.)

`KSpaceModel` avoids the rebuild. It asks your code for H(k) and S(k)
at k and at k +- delta along each direction and takes the derivative
by central differences, after moving the matrices to the atom-centered
gauge, in which the position operator is diagonal at the atomic sites:

    H_a(k)[mu, nu] = exp(-i k . tau_mu) H(k)[mu, nu] exp(i k . tau_nu),

with tau_mu the position of the atom that carries orbital mu. This is
the gauge `TightBindingModel` uses, so the velocity matrix elements
dH/dk - (e_n + e_m)/2 dS/dk, the optics, and every other function of
the package work on a `KSpaceModel` exactly as on a model built from
blocks. Codes that return H(k) = sum_R exp(i k . R) H(R) (the lattice
or "periodic" gauge; GPAW and Wannier90 do) need `gauge="periodic"`
(the default); codes that already include the phase of the atomic
positions need `gauge="atomic"`.

Central differences have an error of order delta^2 (`order=2`, three
calls of your function per direction and k-point); `order=4` uses four
neighbors and has an error of order delta^4. The default delta =
1e-3 / Angstrom is the step of the study below, where 1e-4 and 3e-3
changed the integrated absorption by less than 0.1 %.

Source of the method: T. M. Mahim, M. M. Rahman and A. S. M. Mohsin,
"Sub-gap optical absorption of sulfur vacancies in monolayer MoS2:
supercell size effects, vacancy arrangement, and a machine-learning
Hamiltonian model", Materials Today Communications, 116944 (2026),
doi:10.1016/j.mtcomm.2026.116944, Section 2.2 and
Supplementary Section S2.

What the tests hold this module to: a model built from blocks and the
same model given as a function of k (in either gauge) have the same
matrices to rounding; the finite-difference derivatives agree with the
exact ones of the blocks to a few parts in a million (order 2) or about
1e-11 (order 4); the optical conductivity agrees as well; halving delta
cuts the error by 4 (order 2) or 16 (order 4); bands and Chern numbers
come out the same; and in a four-atom cell with hops beyond half the
cell, blocks rebuilt from a 2-point mesh reproduce the energies at the
mesh points but miss the optical conductivity by up to 28 times its
size, while the KSpaceModel of the same H(k) agrees to 1e-6.
"""
from __future__ import annotations

from typing import Callable, Optional, Union

import numpy as np
from numpy.typing import ArrayLike

from .model import TightBindingModel

__all__ = ["KSpaceModel", "to_atomic_gauge"]


def to_atomic_gauge(M: ArrayLike, k: ArrayLike, orbital_positions: ArrayLike
                    ) -> np.ndarray:
    """exp(-i k . tau_mu) M[mu, nu] exp(i k . tau_nu): a Bloch matrix of
    the lattice gauge moved to the atom-centered gauge. M may be one
    matrix (n, n) or a stack (m, n, n) with k of shape (m, dim)."""
    M = np.asarray(M, dtype=complex)
    tau = np.asarray(orbital_positions, dtype=float)
    k = np.asarray(k, dtype=float)
    if M.ndim == 2:
        ph = np.exp(1j * (tau @ k))
        return np.conj(ph)[:, None] * M * ph[None, :]
    ph = np.exp(1j * (k @ tau.T))                     # (m, n)
    return np.conj(ph)[:, :, None] * M * ph[:, None, :]


class KSpaceModel(TightBindingModel):
    """A model defined by a function that returns its Bloch matrices.

    bloch_function : callable k -> H(k) or (H(k), S(k)), with k the
        Cartesian wave vector in 1/Angstrom (a 1-D array) and H, S
        complex (n, n) arrays in eV. Return S for an overlapping
        (nonorthogonal) basis; return H alone for an orthogonal one.
    positions : (nsite, dim) positions of the atoms (Angstrom).
    norb : orbitals per atom (int or one per atom), in the order of the
        rows of H.
    cell : lattice vectors as rows (Angstrom).
    gauge : "periodic" (H(k) = sum_R exp(i k . R) H(R), as GPAW and
        Wannier90 return it) or "atomic" (the phases of the atomic
        positions already included).
    delta : the finite-difference step in 1/Angstrom.
    order : 2 or 4, the accuracy order of the differences.
    time_reversal_symmetric : say True only if H(-k) = conj(H(k)) and
        S(-k) = conj(S(k)) hold for your matrices; it allows the halved
        k-grids of ``monkhorst_pack(..., time_reversal=True)``.

    Your function is called with the k-points one at a time. Its
    matrices are checked for shape, finiteness and Hermiticity.
    """

    def __init__(self, bloch_function: Callable, positions: ArrayLike,
                 norb: Union[int, ArrayLike], cell: ArrayLike,
                 gauge: str = "periodic", delta: float = 1e-3,
                 order: int = 2,
                 time_reversal_symmetric: bool = False) -> None:
        if cell is None:
            raise ValueError("a KSpaceModel needs lattice vectors (cell)")
        super().__init__(positions, norb, cell)
        if not callable(bloch_function):
            raise TypeError("bloch_function must be callable")
        if gauge not in ("periodic", "atomic"):
            raise ValueError("gauge must be 'periodic' or 'atomic'")
        d = float(delta)
        if not (np.isfinite(d) and d > 0):
            raise ValueError("delta must be positive (1/Angstrom)")
        if int(order) not in (2, 4):
            raise ValueError("order must be 2 or 4")
        self._fn = bloch_function
        self.gauge = gauge
        self.delta = d
        self.order = int(order)
        self._tr = bool(time_reversal_symmetric)
        self._tau = np.repeat(self.positions, self.norb, axis=0)
        H, S = self._call(np.zeros(self.positions.shape[1]))
        self._overlap = S is not None

    # -- the user's matrices -------------------------------------------
    def _call(self, k):
        out = self._fn(np.array(k, dtype=float))
        if isinstance(out, tuple):
            if len(out) != 2:
                raise ValueError("bloch_function must return H or (H, S)")
            H, S = out
        else:
            H, S = out, None
        H = np.asarray(H, dtype=complex)
        n = self.nao
        if H.shape != (n, n):
            raise ValueError(f"H(k) has shape {H.shape}, expected ({n}, {n})"
                             " from the orbital counts")
        if not np.all(np.isfinite(H)):
            raise ValueError("H(k) holds a NaN or infinite value")
        scale = max(1.0, float(np.max(np.abs(H))))
        if np.max(np.abs(H - H.conj().T)) > 1e-8 * scale:
            raise ValueError("H(k) is not Hermitian")
        if S is not None:
            S = np.asarray(S, dtype=complex)
            if S.shape != (n, n) or not np.all(np.isfinite(S)):
                raise ValueError("S(k) must be a finite (n, n) array")
            if np.max(np.abs(S - S.conj().T)) > 1e-8 * max(
                    1.0, float(np.max(np.abs(S)))):
                raise ValueError("S(k) is not Hermitian")
        if self.gauge == "periodic":
            H = to_atomic_gauge(H, k, self._tau)
            if S is not None:
                S = to_atomic_gauge(S, k, self._tau)
        H = 0.5 * (H + H.conj().T)
        if S is not None:
            S = 0.5 * (S + S.conj().T)
        return H, S

    # -- what the rest of the package uses -------------------------------
    # A few tools (the sparse and Peierls modules, spin doubling) work on
    # the real-space blocks themselves. They do not exist here, so asking
    # for them stops with a clear message instead of an empty model.
    @property
    def _hops(self):
        raise TypeError("this tool needs the real-space hopping blocks, "
                        "which a KSpaceModel does not have; build a "
                        "TightBindingModel for it")

    @_hops.setter
    def _hops(self, value):
        pass

    def _terms(self):
        return self._hops

    def bloch_periodic(self, k: Optional[ArrayLike] = None):
        """H(k), S(k) in the lattice gauge (phases exp(i k . R) only), as
        the Berry-phase tools use them."""
        k = self._kvec(k)
        H, S = self.bloch(k)
        tau = self._tau
        back = lambda M: to_atomic_gauge(M, -k, tau)
        return back(H), back(S)

    def add_hop(self, *a, **k):
        raise TypeError("a KSpaceModel is defined by its Bloch function; "
                        "it has no hopping blocks to add")

    def set_dipole(self, *a, **k):
        raise TypeError("intra-atomic dipoles are not supported on a "
                        "KSpaceModel")

    def has_overlap(self) -> bool:
        return self._overlap

    def all_blocks_real(self) -> bool:
        return self._tr

    def bloch(self, k: Optional[ArrayLike] = None):
        k = self._kvec(k)
        H, S = self._call(k)
        if S is None:
            S = np.eye(self.nao, dtype=complex)
        return H, S

    def _stencil(self):
        if self.order == 2:
            return ((1.0, 0.5), (-1.0, -0.5))
        return ((2.0, -1.0 / 12.0), (1.0, 8.0 / 12.0),
                (-1.0, -8.0 / 12.0), (-2.0, 1.0 / 12.0))

    def bloch_derivative(self, k: Optional[ArrayLike] = None,
                         direction: int = 0):
        k = self._kvec(k)
        dim = k.size
        if not 0 <= int(direction) < dim:
            raise ValueError(f"direction must be in [0, {dim})")
        e = np.zeros(dim)
        e[int(direction)] = self.delta
        dH = np.zeros((self.nao, self.nao), dtype=complex)
        dS = np.zeros((self.nao, self.nao), dtype=complex)
        for m, w in self._stencil():
            H, S = self._call(k + m * e)
            dH += w * H
            if S is not None:
                dS += w * S
        dH /= self.delta
        dS /= self.delta
        return 0.5 * (dH + dH.conj().T), 0.5 * (dS + dS.conj().T)

    def _bloch_many(self, K: np.ndarray, direction: Optional[int] = None):
        nk, n = K.shape[0], self.nao
        H = np.empty((nk, n, n), dtype=complex)
        S = np.empty((nk, n, n), dtype=complex) if self._overlap else None
        for i in range(nk):
            if direction is None:
                Hi, Si = self.bloch(K[i])
            else:
                Hi, Si = self.bloch_derivative(K[i], direction)
            H[i] = Hi
            if S is not None:
                S[i] = Si
        return H, S
