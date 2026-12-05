"""Anderson localization in two dimensions: the disordered square lattice
and the scaling of its conductance (new in 0.18.0).

A two-dimensional metal with random disorder never stays metallic at zero
temperature: interference makes its conductance g fall as the sample
grows, slowly while g is large and exponentially once g is below about
one. How fast is the scaling function beta(g) = d ln g / d ln L.

* `weak_localization_beta(g, symmetry)`: beta(g) from the perturbative
  expansion of the nonlinear sigma model in two dimensions, written in
  the coupling t = 1 / (pi g) with g in units of e^2 / h summed over
  spin, beta(t) = -dt / d ln L and beta(g) = beta(t) / t (Y. Ueoka and
  K. Slevin, arXiv:1708.00152, Eqs. (4), (5), (9), (11) to (13)):

      orthogonal:  beta(t) = -2 t^2 - 12 zeta(3) t^5 + (27/2) zeta(4) t^6
      unitary:     beta(t) = -2 t^3 - 6 t^5
      symplectic:  beta(t) = t^2 - (3/4) zeta(3) t^5 - (27/64) zeta(4) t^6

  (the terms up to t^5 also in F. Evers and A. D. Mirlin, Rev. Mod.
  Phys. 80, 1355 (2008), Eqs. (2.18), (2.22), (2.25)). `loops` keeps
  fewer terms. The series is asymptotic: trust it for g above about 1.
* `anderson_layers`: the Anderson model on an L x W strip of the square
  lattice (hopping t, on-site energies uniform in [-W_d/2, W_d/2]),
  between clean leads of the same width, as the blocks that the NEGF
  functions of this package take.
* `anderson_conductance`: the two-terminal conductance (Landauer, one
  spin, units of e^2/h) of many disorder samples, from the recursive
  Green function (`transmission`).
* `anderson_flow`: the slope of the typical conductance,
  d <ln g> / d ln L, between square samples of two sizes, with its
  error from the spread of the samples: a numerical beta(g) to set
  beside the perturbative one.

Used in the Supplemental Material of the letter "Mg-capped GaN hole
gases sit among neutral Mg at the two-dimensional metal-insulator
crossover" (T. M. Mahim, manuscript, 2026), where the flow of the
insulating gases is compared with the two-dimensional Anderson model and
the perturbative beta function sets how far the first-order rate can be
trusted near g = 1 (off by 1 % at g = 2.5, 5 % at 1.6 and 16 % at 1).
"""
from __future__ import annotations

import math

import numpy as np

from .negf import transmission

__all__ = ["weak_localization_beta", "anderson_layers",
           "anderson_conductance", "anderson_flow"]

_ZETA3 = 1.2020569031595942
_ZETA4 = math.pi ** 4 / 90.0

# coefficients c_n of beta(t) = sum c_n t^n, and the loop of each term
_SERIES = {
    "orthogonal": [(2, -2.0, 1), (5, -12.0 * _ZETA3, 4),
                   (6, 13.5 * _ZETA4, 5)],
    "unitary": [(3, -2.0, 2), (5, -6.0, 4)],
    "symplectic": [(2, 1.0, 1), (5, -0.75 * _ZETA3, 4),
                   (6, -27.0 / 64.0 * _ZETA4, 5)],
}


def weak_localization_beta(g, symmetry="orthogonal", loops=None):
    """The scaling function beta(g) = d ln g / d ln L in two dimensions
    from the perturbative series (see the module docstring).

    g : conductance in units of e^2 / h, summed over spin (scalar or
        array, > 0).
    symmetry : "orthogonal" (time reversal and spin rotation kept: the
        usual weak localization), "unitary" (time reversal broken) or
        "symplectic" (strong spin-orbit coupling: antilocalization).
    loops : keep only the terms up to this many loops (all by default).

    To one loop, orthogonal, beta = -2 / (pi g), so g falls by
    (2/pi) ln(L2/L1) between two lengths (the familiar (1/pi)
    ln(tau_phi / tau) in time, since L grows as the square root of
    time).
    """
    if symmetry not in _SERIES:
        raise ValueError("symmetry must be 'orthogonal', 'unitary' or "
                         "'symplectic'")
    gv = np.asarray(g, dtype=float)
    if np.any(gv <= 0) or not np.all(np.isfinite(gv)):
        raise ValueError("g must be positive")
    t = 1.0 / (math.pi * gv)
    bt = np.zeros_like(t)
    for power, coeff, loop in _SERIES[symmetry]:
        if loops is None or loop <= int(loops):
            bt = bt + coeff * t ** power
    out = bt / t
    return float(out) if out.ndim == 0 else out


def anderson_layers(length, width, disorder, rng, hopping=1.0,
                    periodic=False):
    """The blocks of one Anderson sample for the NEGF functions:
    (layers_H, coup_H, lead_H00, lead_H01). The sample has `length`
    columns of `width` sites; each column is a chain with hopping
    -`hopping` (closed into a ring if periodic); on-site energies are
    uniform in [-disorder/2, disorder/2]; the leads are clean columns."""
    L = int(length)
    Wd = int(width)
    if L < 1 or Wd < 1 or L != length or Wd != width:
        raise ValueError("length and width must be whole numbers >= 1")
    w = float(disorder)
    if not (np.isfinite(w) and w >= 0):
        raise ValueError("disorder must be >= 0")
    t = float(hopping)
    chain = np.zeros((Wd, Wd))
    for i in range(Wd - 1):
        chain[i, i + 1] = chain[i + 1, i] = -t
    if periodic and Wd > 2:
        chain[0, -1] = chain[-1, 0] = -t
    layers = [chain + np.diag(rng.uniform(-w / 2, w / 2, Wd))
              for _ in range(L)]
    coup = [-t * np.eye(Wd) for _ in range(L - 1)]
    return layers, coup, chain.copy(), -t * np.eye(Wd)


def anderson_conductance(length, width, disorder, samples=100, energy=0.0,
                         seed=0, hopping=1.0, periodic=False, eta=1e-9):
    """Two-terminal conductances g (one spin, e^2/h) of `samples`
    independent Anderson samples of `length` x `width` sites between
    clean leads, at the given energy (in units of the hopping), from the
    recursive Green function. Returns an array; with no disorder every
    sample gives the number of open channels."""
    n = int(samples)
    if n < 1 or n != samples:
        raise ValueError("samples must be a whole number >= 1")
    rng = np.random.default_rng(seed)
    out = np.empty(n)
    for i in range(n):
        lay, cp, h00, h01 = anderson_layers(length, width, disorder, rng,
                                            hopping, periodic)
        out[i] = transmission([float(energy)], lay, cp, h00, h01,
                              eta=eta)[0]
    return out


def anderson_flow(size_small, size_large, disorder, samples=100,
                  energy=0.0, seed=0, hopping=1.0, periodic=False):
    """The numerical scaling slope between square samples of two sizes:
    beta = (<ln g>_large - <ln g>_small) / ln(L_large / L_small), at the
    typical conductance g_typ = exp <ln g> of the geometric mean size.

    Returns a dict with beta, its standard error (from the spread of
    ln g over the samples), the typical g at each size and at the mean
    size (exp of the mean of the two <ln g>), and the samples. Note that
    the two-terminal g includes the contact resistance of the leads,
    which matters when g is large compared with the number of channels.
    """
    a, b = int(size_small), int(size_large)
    if not 2 <= a < b:
        raise ValueError("need 2 <= size_small < size_large")
    ga = anderson_conductance(a, a, disorder, samples, energy, seed, hopping,
                              periodic)
    gb = anderson_conductance(b, b, disorder, samples, energy, seed + 1,
                              hopping, periodic)
    if np.any(ga <= 0) or np.any(gb <= 0):
        raise ValueError("a sample conducts nothing; use smaller sizes")
    la, lb = np.log(ga), np.log(gb)
    d = math.log(b / a)
    beta = (lb.mean() - la.mean()) / d
    err = math.sqrt(la.var(ddof=1) / la.size + lb.var(ddof=1) / lb.size) / d
    return {"beta": float(beta), "beta_error": float(err),
            "g_typical": float(math.exp(0.5 * (la.mean() + lb.mean()))),
            "g_small": float(math.exp(la.mean())),
            "g_large": float(math.exp(lb.mean())),
            "samples_small": ga, "samples_large": gb}
