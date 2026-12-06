# Examples

Each example below runs as written, and the output shown is what it
printed with hamop 0.18.0 (examples 1 to 23 print the same as with
0.17.0, and example 24 the same with 0.18.1; example 25 is new in
0.19.0). The model parameters are illustrative
values, not fitted to any material, unless the text says otherwise.

## 1. Graphene: bands and the absorption plateau

```python
import numpy as np
from hamop import graphene, bands, sigma_optical

g = graphene(t=-2.7, a=2.46)      # hopping t in eV, lattice constant a in Angstrom

b = 2 * np.pi * np.linalg.inv(g.cell).T   # reciprocal lattice vectors (rows)
K = (2 * b[0] + b[1]) / 3                 # a corner of the Brillouin zone
e_gamma = bands(g, [np.zeros(2)])[0]
e_K = bands(g, [K])[0]
print(f"band energies at the zone center: {e_gamma[0]:+.4f} {e_gamma[1]:+.4f} eV")
print("gap at the zone corner K below 1e-9 eV:", abs(e_K[1] - e_K[0]) < 1e-9)

omega = np.array([1.0, 1.3])              # photon energies, eV
sigma = sigma_optical(g, omega, mu=0.0, mesh=120, eta=0.12, T=10.0)
for w, s in zip(omega, sigma):
    print(f"photon {w:.1f} eV: sigma = {s:.3f} x e^2/(4 hbar)")
```

```
band energies at the zone center: -8.1000 +8.1000 eV
gap at the zone corner K below 1e-9 eV: True
photon 1.0 eV: sigma = 1.020 x e^2/(4 hbar)
photon 1.3 eV: sigma = 1.032 x e^2/(4 hbar)
```

The two bands sit at `-/+ 3|t|` at the zone center and touch at the
corner K (the "Dirac point"). The absorption is close to 1 in units of
`e^2/(4 hbar)`, the universal optical conductivity of graphene
(Kuzmenko et al., Phys. Rev. Lett. 100, 117401 (2008)). The test suite
checks these two photon energies to within 5 %. The script
`examples/graphene_universal_conductivity.py` prints the same quantity
from 0.6 to 1.8 eV.

## 2. Build your own model: a dimerized chain

```python
import numpy as np
from hamop import TightBindingModel, band_edges, berry_phase

def ssh_chain(t1, t2, a=2.0):
    """Two sites per cell, at 0 and a/2; hopping t1 inside the cell,
    t2 to the next cell."""
    m = TightBindingModel(positions=[[0.0], [0.5 * a]], norb=1, cell=[[a]])
    m.add_hop(0, 1, (0,), [[t1]])        # site 0 -> site 1, same cell
    m.add_hop(1, 0, (1,), [[t2]])        # site 1 -> site 0, next cell
    return m

for t1, t2 in [(-1.0, -0.6), (-0.6, -1.0)]:
    m = ssh_chain(t1, t2)
    vbm, cbm, gap = band_edges(m, mu=0.0, mesh=2001)
    b = 2 * np.pi / 2.0                              # reciprocal period
    loop = [[b * i / 60] for i in range(60)]         # one pass through k
    zak = berry_phase(m, loop, n_occ=1)
    print(f"t1={t1:+.1f} t2={t2:+.1f}: gap {gap:.4f} eV, "
          f"Zak phase {zak / np.pi:+.4f} pi")
```

```
t1=-1.0 t2=-0.6: gap 0.8000 eV, Zak phase +0.0000 pi
t1=-0.6 t2=-1.0: gap 0.8000 eV, Zak phase -1.0000 pi
```

This is the Su-Schrieffer-Heeger (SSH) chain. Both orderings of the
bonds have the same gap, `2 | |t1| - |t2| |`. They differ in the Berry
phase of the filled band (here called the Zak phase): the two values
differ by pi. Which of the two is 0 depends on where the unit cell
starts; the difference of pi does not.

## 3. Topology: Chern number and the quantized Hall conductivity

```python
import numpy as np
from hamop import haldane, chern_number, sigma_tensor

for mass in (0.0, 0.9):
    h = haldane(t1=-1.0, t2=0.1, phi=np.pi / 2, m_ab=mass)
    C = chern_number(h, mesh=18)
    sxy = sigma_tensor(h, [0.0], mu=0.0, directions=(0, 1), mesh=48,
                       T=10.0, eta=1e-4, spin=1)[0]
    hall = sxy.real * np.pi / 2       # e^2/h is 2/pi in the unit e^2/(4 hbar)
    print(f"mass {mass}: Chern number {round(C, 6) + 0.0:+.6f}, "
          f"sigma_xy(0) = {round(hall, 6) + 0.0:+.6f} e^2/h")
```

```
mass 0.0: Chern number +1.000000, sigma_xy(0) = +1.000000 e^2/h
mass 0.9: Chern number +0.000000, sigma_xy(0) = +0.000000 e^2/h
```

The Haldane model (Haldane, Phys. Rev. Lett. 61, 2015 (1988)) has a
topological phase (Chern number 1) and, when the sublattice energy
difference `m_ab` is large enough, an ordinary one (Chern number 0).
Two separate calculations agree: the Chern number from the band
states, and the Hall conductivity at zero frequency from the Kubo
formula. Their agreement is the TKNN relation (Thouless, Kohmoto,
Nightingale and den Nijs, Phys. Rev. Lett. 49, 405 (1982)).

## 4. Transport: one impurity in a chain

```python
import numpy as np
from hamop import chain_lead_blocks, transmission

t, eps = -1.0, 0.8                     # hopping and impurity energy, eV
H00, H01 = chain_lead_blocks(t=t)      # one lead layer and its coupling
layers = [H00, H00 + eps, H00]         # three device layers, impurity in the middle
coup = [H01, H01]                      # couplings between device layers

E = np.array([-1.2, 0.3, 1.5, 2.5])
T = transmission(E, layers, coup, H00, H01, eta=1e-8)
exact = np.where(np.abs(E) < 2, (4 - E**2) / ((4 - E**2) + eps**2), 0.0)
for e, a, b in zip(E, T, exact):
    print(f"E = {e:+.1f} eV: T = {a:.6f}   closed form {b:.6f}")
```

```
E = -1.2 eV: T = 0.800000   closed form 0.800000
E = +0.3 eV: T = 0.859341   closed form 0.859341
E = +1.5 eV: T = 0.732218   closed form 0.732218
E = +2.5 eV: T = 0.000000   closed form 0.000000
```

A clean chain passes one channel (T = 1) at energies inside its band,
between -2|t| and +2|t|, and none outside. A single impurity of energy
`eps` reflects part of the wave; the closed form for this chain is
`T = (4t^2 - E^2) / ((4t^2 - E^2) + eps^2)`. At 2.5 eV the energy is
outside the band, so nothing passes.

## 5. Overlapping orbitals: moving the energy zero changes nothing

```python
from hamop import linear_chain, drude_weight

# A chain whose neighboring orbitals overlap (s = 0.2), half filled.
m1 = linear_chain(t=-1.0, e0=0.0, s=0.2)
D1 = drude_weight(m1, mu=0.0, mesh=800, T=100.0)

# The same chain with the energy zero moved by c = 5 eV.  With overlap
# that shift is H -> H + c S, so the hopping changes by c * s as well.
c = 5.0
m2 = linear_chain(t=-1.0 + c * 0.2, e0=c, s=0.2)
D2 = drude_weight(m2, mu=c, mesh=800, T=100.0)
print(f"Drude weight, original zero: {D1:.8f}")
print(f"Drude weight, shifted zero:  {D2:.8f}")
print("difference below 1e-10:", abs(D1 - D2) < 1e-10)
```

```
Drude weight, original zero: 16.01338983
Drude weight, shifted zero:  16.01338983
difference below 1e-10: True
```

Where you put the zero of energy is a free choice, so no physical
result may depend on it. With overlapping orbitals, that only holds if
the velocity includes the overlap term
`v = dH/dk - (E_n + E_m)/2 dS/dk`, which the package uses for the Drude
weight, the optical conductivity and the conductivity tensor.

## 6. Fit a model to measured bands, and plan the measurement first

```python
import numpy as np
from hamop import linear_chain, band_information, fit_bands

def build(theta):                      # theta = (t, e0), both in eV
    return linear_chain(t=theta[0], e0=theta[1])

k = np.linspace(0.1, 3.0, 12)[:, None] # 12 measured k-points (1/Angstrom)
sigma = 0.03                           # measurement error, eV

plan = band_information(build, [-1.0, 0.2], k, sigmas=sigma)
print("identifiable:", plan["identifiable"])
print("predicted error bars (eV):", np.round(plan["sigma"], 5))

# Illustrative "measured" data: the chain with t = -1.0, e0 = 0.2,
# plus seeded random noise of size sigma.
rng = np.random.default_rng(13)
measured = 0.2 + 2 * (-1.0) * np.cos(k[:, 0]) + sigma * rng.standard_normal(12)
fit = fit_bands(build, [-1.3, 0.5], k, measured, sigmas=sigma)
print("fitted (t, e0):", np.round(fit.theta, 4))
print("error bars:", np.round(fit.sigma, 5))
print(f"chi-squared {fit.chi2:.2f} for {fit.chi2_dof} degrees of freedom")
```

```
identifiable: True
predicted error bars (eV): [0.0061  0.00866]
fitted (t, e0): [-1.0002  0.2087]
error bars: [0.0061  0.00866]
chi-squared 18.87 for 10 degrees of freedom
```

`build` is your own parameterization: any function that turns a list
of numbers into a model. Before measuring, `band_information` says
whether the planned k-points can tell the parameters apart and how
large the error bars will be; `design_kpoints` picks the most useful
k-points from a candidate list. `fit_bands` then fits the measured
energies and reports error bars from the standard least-squares
covariance.

## 7. Quantum geometry of the occupied band

```python
import numpy as np
from hamop import haldane, quantum_geometric_tensor, quantum_weight

m = haldane(t1=-1.0, t2=0.1)                 # lattice constant 1 Angstrom
b = 2 * np.pi * np.linalg.inv(m.cell).T
K = (2 * b[0] + b[1]) / 3
Q = quantum_geometric_tensor(m, K)           # at the zone corner
g = Q.real                                   # quantum metric, Angstrom^2
omega = 2 * Q[0, 1].imag                     # Berry curvature, Angstrom^2
print(f"tr g = {np.trace(g):.4f}, 2 sqrt(det g) = "
      f"{2 * np.sqrt(np.linalg.det(g)):.4f}, |Omega| = {abs(omega):.4f}")

out = quantum_weight(m, mesh=18)             # integrated over the zone
print(f"tr K = {out['tr_K']:.4f}, Chern number from the same data = {out['chern']:.4f}")
```

```
tr g = 1.3889, 2 sqrt(det g) = 1.3889, |Omega| = 1.3889
tr K = 1.1827, Chern number from the same data = 1.0000
```

At every `k`, `tr g >= 2 sqrt(det g) >= |Omega|` must hold; at this
point all three are equal to four decimals. Integrated over the zone
the same chain gives `tr K >= |C|` (Onishi and Fu, PRX 14, 011052
(2024)): here 1.1827 against a Chern number of 1.

## 8. Reading a Wannier90 file

```python
import os, tempfile
import numpy as np
import hamop

# Write graphene's real-space Hamiltonian in the Wannier90 hr.dat format,
# read it back, and compare with the built-in graphene model.
t, a = -2.7, 2.46
H_R = {(0, 0): [[0, t], [t, 0]],
       (1, 0): [[0, 0], [t, 0]], (-1, 0): [[0, t], [0, 0]],
       (0, 1): [[0, 0], [t, 0]], (0, -1): [[0, t], [0, 0]]}
path = os.path.join(tempfile.mkdtemp(), "graphene_hr.dat")
hamop.save_wannier90_hr(path, H_R)

cell = a * np.array([[1.0, 0.0], [0.5, np.sqrt(3) / 2]])
centers = np.array([[0.0, 0.0], (cell[0] + cell[1]) / 3])
m = hamop.from_wannier90(path, cell, centers=centers)

k = np.random.default_rng(0).uniform(-2, 2, (20, 2))
diff = np.abs(hamop.bands(m, k) - hamop.bands(hamop.graphene(t, a), k)).max()
print("bands agree to 1e-12 eV at 20 random k-points:", diff < 1e-12)
```

```
bands agree to 1e-12 eV at 20 random k-points: True
```

A `seedname_hr.dat` file (Mostofi et al., Comput. Phys. Commun. 185,
2309 (2014)) holds the real-space Hamiltonian but not the lattice
vectors or the orbital centers. You supply the lattice vectors
(`cell`). The centers are optional: band energies do not depend on
them, but optical matrix elements do, so give the true centers when
you need optics.

## 9. Transport at a finite temperature: conductance, current, thermovoltage

```python
import numpy as np
from hamop import (chain_lead_blocks, transmission, landauer_conductance,
                   landauer_current, thermoelectric)

t, eps = -1.0, 0.8                     # the impurity chain of example 4
H00, H01 = chain_lead_blocks(t=t)
layers, coup = [H00, H00 + eps, H00], [H01, H01]
E = np.arange(-1.0, 1.6, 0.002)        # energy grid, eV
T_E = transmission(E, layers, coup, H00, H01, eta=1e-8)

mu = 0.3
exact = 2 * (4 - mu**2) / ((4 - mu**2) + eps**2)   # 2 T(mu), spin 2
for temp in (30.0, 300.0):
    G = landauer_conductance(E, T_E, mu, T=temp)
    print(f"T = {temp:5.1f} K: G = {G:.6f} e^2/h   (2 T(mu) = {exact:.6f})")

r = thermoelectric(E, T_E, mu, T=300.0)
print(f"Seebeck coefficient: {r['S'] * 1e6:+.4f} microvolt/K")
print(f"Lorenz ratio: {r['lorenz']:.4e} V^2/K^2")

I = landauer_current(E, T_E, mu_L=mu + 0.05, mu_R=mu - 0.05, T=300.0)
print(f"current at 0.1 V bias: {I:.6f} x e^2/h x 1 V")
```

```
T =  30.0 K: G = 1.718680 e^2/h   (2 T(mu) = 1.718681)
T = 300.0 K: G = 1.718534 e^2/h   (2 T(mu) = 1.718681)
Seebeck coefficient: +0.1589 microvolt/K
Lorenz ratio: 2.4423e-08 V^2/K^2
current at 0.1 V bias: 0.171848 x e^2/h x 1 V
```

`transmission` gives `T(E)` at the energies you choose; the three
functions used here turn it into what an experiment at temperature
`T` reports. At 30 K the conductance agrees with `2 T(mu)` of the
closed form to about 1e-6; at 300 K the thermal average over the curved
`T(E)` lowers it slightly. `T(E)` falls with energy at `mu = 0.3` eV,
so the Seebeck coefficient is positive (hole-like); the rough
low-temperature estimate `-(pi^2/3)(k^2 T/e) d ln T/dE` (the Mott
formula) gives +0.158 microvolt/K here. The energy grid must reach 30
`kT` beyond the chemical potentials and resolve `kT`; otherwise the
functions refuse and say how to fix the grid.

## 10. Reading a Wannier90 `tb.dat` file (cell and centers included)

```python
import os, tempfile
import numpy as np
import hamop

# A seedname_tb.dat in the Wannier90 layout: date line, lattice vectors
# (Angstrom), num_wann, nrpts, degeneracies, then H(R) and r(R) blocks.
# Here: one orbital centered at x = 0.4 Angstrom in a chain of period 2.0,
# on-site energy 0.1 eV and hopping -1.0 eV to both neighbors.
text = """ written by hand
  2.0 0.0 0.0
  0.0 10.0 0.0
  0.0 0.0 10.0
 1
 3
    1    1    1

   -1    0    0
    1    1   -0.10000000E+01  0.00000000E+00
    0    0    0
    1    1    0.10000000E+00  0.00000000E+00
    1    0    0
    1    1   -0.10000000E+01  0.00000000E+00

   -1    0    0
    1    1    0.00000000E+00  0.0  0.0  0.0  0.0  0.0
    0    0    0
    1    1    0.40000000E+00  0.0  0.0  0.0  0.0  0.0
    1    0    0
    1    1    0.00000000E+00  0.0  0.0  0.0  0.0  0.0
"""
path = os.path.join(tempfile.mkdtemp(), "chain_tb.dat")
with open(path, "w") as fh:
    fh.write(text)

m = hamop.from_wannier90_tb(path)       # cell and center come from the file
print("periodic directions:", m.cell.shape[0], " cell:", m.cell.ravel(),
      " center:", m.positions.ravel())
k = np.linspace(-1.5, 1.5, 7)[:, None]
ref = hamop.linear_chain(t=-1.0, e0=0.1, a=2.0)
diff = np.abs(hamop.bands(m, k) - hamop.bands(ref, k)).max()
print("bands agree with linear_chain to 1e-12 eV:", diff < 1e-12)
```

```
periodic directions: 1  cell: [2.]  center: [0.4]
bands agree with linear_chain to 1e-12 eV: True
```

`seedname_tb.dat` (written by Wannier90 with `write_tb = true`) holds
the lattice vectors, the Hamiltonian `H(R)` and the position matrix
elements `<m0|r|nR>` in one file, so `from_wannier90_tb` needs no
cell and no centers from you. The orbital positions are taken from
the diagonal elements `<m0|r|m0>`; the off-diagonal ones are read by
`load_wannier90_tb` but not used (see Limits). Directions in which no
hopping occurs are dropped, so this chain imports as a 1D model.

## 11. Error bars for what you did not measure, and a check of the model

```python
import numpy as np
from hamop import linear_chain, bands, fit_bands, propagate_uncertainty

def build(theta):                      # theta = (t, e0), both in eV
    return linear_chain(t=theta[0], e0=theta[1])

k = np.linspace(0.1, 3.0, 12)[:, None] # the measurement of example 6
sigma = 0.03
rng = np.random.default_rng(13)
measured = 0.2 + 2 * (-1.0) * np.cos(k[:, 0]) + sigma * rng.standard_normal(12)
fit = fit_bands(build, [-1.3, 0.5], k, measured, sigmas=sigma)
print(f"p-value: {fit.p_value:.3f}")

# Error bars of quantities that were not measured directly.
width = propagate_uncertainty(fit, lambda th: 4 * abs(th[0]))
top = propagate_uncertainty(fit, lambda th: bands(build(th), [[np.pi]])[0, 0])
print(f"band width 4|t|: {width['value']:.4f} +/- {width['sigma']:.4f} eV")
print(f"band top at k = pi: {top['value']:.4f} +/- {top['sigma']:.4f} eV")

# The same chain with a second-neighbor hopping of 0.1 eV that the
# fitted model does not have: the p-value flags the missing physics.
wrong = measured + 2 * 0.1 * np.cos(2 * k[:, 0])
bad = fit_bands(build, [-1.3, 0.5], k, wrong, sigmas=sigma)
print(f"chi-squared {bad.chi2:.1f} for {bad.chi2_dof} degrees of freedom, "
      f"p-value {bad.p_value:.1e}")
```

```
p-value: 0.042
band width 4|t|: 4.0010 +/- 0.0244 eV
band top at k = pi: 2.2092 +/- 0.0151 eV
chi-squared 246.3 for 10 degrees of freedom, p-value 3.2e-47
```

`propagate_uncertainty` turns the fit's covariance into the error bar
of any number you compute from the parameters: here the band width and
the band energy at `k = pi`, a point the measurement did not reach.
By default it propagates to first order, and it first checks that the
quantity is close to linear over one standard deviation of the
parameters. If it is not (for example at a band crossing, or where the
quantity has a minimum), the call is refused and `method="monte_carlo"`
samples the parameters instead.

`fit.p_value` is the chance of a chi-squared at least this large if the
model is right and the stated errors are correct. The first fit gives
0.042: these data were generated from the model, and a value this low
happens by chance in about 4 % of such experiments. The second data set
contains physics the model lacks, and its p-value of 3e-47 says so
clearly. A small p-value means either the errors are underestimated or
the model is incomplete; the fit alone cannot tell which.

## 12. A 2D sample in an optical measurement

```python
import numpy as np
from hamop import (graphene, sigma_optical, sheet_optics,
                   sheet_conductivity_from_transmittance)

g = graphene(t=-2.7, a=2.46)
omega = np.array([1.0, 1.3])                # photon energies, eV
sigma = sigma_optical(g, omega, mu=0.0, mesh=120, eta=0.12, T=10.0)

free = sheet_optics(sigma)                  # free-standing sheet in air
on_glass = sheet_optics(sigma, n_in=1.0, n_out=1.5)   # on a substrate, index 1.5
for w, T, A, T_rel in zip(omega, free["T"], free["A"], on_glass["T_rel"]):
    print(f"photon {w:.1f} eV: free-standing T = {T:.4f}, A = {A:.4f}; "
          f"on the substrate T/T_bare = {T_rel:.4f}")

# The other way round: a measured T/T_bare of 0.9805 +/- 0.0010 on the
# same substrate gives the sheet conductivity in the package's unit.
m = sheet_conductivity_from_transmittance(0.9805, n_in=1.0, n_out=1.5,
                                          T_rel_err=0.0010)
print(f"measured Re sigma = {m['sigma']:.3f} +/- {m['sigma_err']:.3f} "
      "x e^2/(4 hbar)")
```

```
photon 1.0 eV: free-standing T = 0.9770, A = 0.0229; on the substrate T/T_bare = 0.9815
photon 1.3 eV: free-standing T = 0.9768, A = 0.0231; on the substrate T/T_bare = 0.9813
measured Re sigma = 1.079 +/- 0.056 x e^2/(4 hbar)
```

An optical experiment on a 2D material reports the transmittance `T`
(the fraction of light that passes), often as the ratio to the bare
substrate, `T/T_bare`. `sheet_optics` computes it, together with the
reflectance `R` and the absorptance `A`, from the sheet conductivity of
a 2D model at normal incidence. The free-standing graphene model
absorbs about 2.3 %, the value `pi alpha` measured by Nair et al.,
Science 320, 1308 (2008) (`alpha` is the fine-structure constant).
`sheet_conductivity_from_transmittance` goes the other way, from a
measured `T/T_bare` and its error to `Re sigma` with an error bar, so a
measured spectrum can be compared with `sigma_optical` point by point.
The substrate index 1.5 and the measured value 0.9805 are illustrative
numbers, not data for a real sample.

## 13. Conductivity and thermopower of a doped crystal

```python
import numpy as np
from hamop import graphene, boltzmann_transport

g = graphene(t=-2.7, a=2.46)
mu = np.array([0.3, 0.4, -0.3])               # chemical potentials, eV
r = boltzmann_transport(g, mu, T=300.0, mesh=300, tau=1e-14)   # tau in s

kB = 8.617333262e-5                           # Boltzmann constant, eV/K
for m, sig, S, L in zip(mu, r["sigma"], r["seebeck"], r["lorenz"]):
    cone = -(np.pi ** 2 / 3) * kB * (kB * 300.0) / m   # Dirac cone, V/K
    print(f"mu = {m:+.1f} eV: sigma = {sig[0, 0] * 1e3:.3f} mS, "
          f"S = {S[0, 0] * 1e6:+.2f} microvolt/K (cone {cone * 1e6:+.2f}), "
          f"Lorenz ratio {L[0]:.3e} V^2/K^2")
```

```
mu = +0.3 eV: sigma = 0.353 mS, S = -24.43 microvolt/K (cone -24.43), Lorenz ratio 2.380e-08 V^2/K^2
mu = +0.4 eV: sigma = 0.471 mS, S = -18.35 microvolt/K (cone -18.32), Lorenz ratio 2.407e-08 V^2/K^2
mu = -0.3 eV: sigma = 0.353 mS, S = +24.43 microvolt/K (cone +24.43), Lorenz ratio 2.380e-08 V^2/K^2
```

`boltzmann_transport` gives the conductivity, Seebeck coefficient and
electronic heat conductivity of a bulk crystal or a large 2D sheet in
the relaxation-time approximation of the Boltzmann equation, the
picture used by the BoltzTraP code (Madsen and Singh, Comput. Phys.
Commun. 175, 67 (2006)). Here graphene is doped to 0.3 and 0.4 eV
(electrons) and to -0.3 eV (holes), with a constant relaxation time of
10 fs. Three checks against the Dirac cone, all exact for a cone at
this doping: the conductivity equals `(e^2/h)(2 mu tau / hbar)`
(0.353 and 0.471 mS); the Seebeck coefficient equals
`-(pi^2/3)(k_B/e)(kT/mu)` (to the printed digits at 0.3 eV, within
0.2 % at 0.4 eV, where the 300 x 300 mesh limits the accuracy), and it
changes sign with the carriers; and the Lorenz ratio is below
`(pi^2/3)(k_B/e)^2 = 2.443e-8 V^2/K^2` by the factor
`1 - (pi^2/3)(kT/mu)^2`. A constant `tau` cancels in `S` and in the
Lorenz ratio; `tau` may also be a function of energy (tutorial 3).

## 14. A ribbon: periodic in one direction of the plane

```python
import numpy as np
from hamop import TightBindingModel, bands, dos

# A strip of W = 3 rows of the square lattice (spacing 1 Angstrom,
# hopping t = -1 eV), repeated along x only: one lattice vector in a plane.
W, t = 3, -1.0
strip = TightBindingModel(positions=[[0.0, float(y)] for y in range(W)],
                          norb=1, cell=[[1.0, 0.0]])
for y in range(W):
    strip.add_hop(y, y, (1,), [[t]])                 # along the strip
    if y + 1 < W:
        strip.add_hop(y, y + 1, (0,), [[t]])         # across it

k = np.array([[0.0, 0.0], [np.pi / 2, 0.0]])         # Cartesian k, 1/Angstrom
exact = [sorted(2 * t * np.cos(kx) + 2 * t * np.cos(p * np.pi / (W + 1))
                for p in range(1, W + 1)) for kx in k[:, 0]]
print("bands agree with the closed form to 1e-12 eV:",
      np.abs(bands(strip, k) - exact).max() < 1e-12)
print("cell length:", strip.cell_volume, "Angstrom; reciprocal vector:",
      np.round(strip.reciprocal_vectors, 4))
rho = dos(strip, [-2.0, 0.0, 2.0], mesh=600, eta=0.05)
print("DOS at -2, 0, 2 eV:", np.round(rho, 4), "states/eV per cell")
```

```
bands agree with the closed form to 1e-12 eV: True
cell length: 1.0 Angstrom; reciprocal vector: [[6.2832 0.    ]]
DOS at -2, 0, 2 eV: [0.7805 0.6105 0.7805] states/eV per cell
```

A model that repeats in fewer directions than its space has (a ribbon,
a nanotube, a chain lying in a plane) is built with fewer lattice
vectors than Cartesian components, here one vector in two dimensions.
The bands of this strip are the standing waves across it,
`-2|t| cos(kx) - 2|t| cos(p pi / (W + 1))`, `p = 1..W`. Wave vectors
stay Cartesian: `monkhorst_pack` places them along the lattice vector,
and `reciprocal_vectors` gives the matching reciprocal vector. The
velocity across the strip enters the optics (`sigma_optical` with
`direction=1` gives the transitions between the standing waves),
while nothing conducts across it in `boltzmann_transport`. Before
0.14.0 such a model was accepted, but every function given `mesh=`
failed with a NumPy error.

## 15. A quantum spin Hall insulator: the Z2 index

```python
import numpy as np
from hamop import kane_mele, haldane, chern_number, z2_invariant

lam_so = 0.06                          # spin-orbit coupling, eV (t1 = -1 eV)
print(f"gap closes at lam_v = 3 sqrt(3) lam_so = {3 * np.sqrt(3) * lam_so:.4f} eV")
for lam_v in (0.1, 0.5):               # staggered sublattice energy, eV
    # without Rashba, S_z is conserved: two Haldane copies, one per spin
    up = round(chern_number(haldane(t2=lam_so, phi=np.pi / 2, m_ab=lam_v)))
    down = round(chern_number(haldane(t2=lam_so, phi=-np.pi / 2, m_ab=lam_v)))
    for lam_r in (0.0, 0.05):          # Rashba coupling, eV
        m = kane_mele(lam_so=lam_so, lam_v=lam_v, lam_r=lam_r)
        z2 = z2_invariant(m, n_occ=2)["z2"]
        note = f"   (spin Chern numbers {up:+d}, {down:+d})" if lam_r == 0 else ""
        print(f"lam_v = {lam_v}, lam_r = {lam_r}: Z2 = {z2}{note}")
```

```
gap closes at lam_v = 3 sqrt(3) lam_so = 0.3118 eV
lam_v = 0.1, lam_r = 0.0: Z2 = 1   (spin Chern numbers +1, -1)
lam_v = 0.1, lam_r = 0.05: Z2 = 1
lam_v = 0.5, lam_r = 0.0: Z2 = 0   (spin Chern numbers +0, +0)
lam_v = 0.5, lam_r = 0.05: Z2 = 0
```

The Kane-Mele model is graphene with spin-orbit coupling `lam_so`
(Kane and Mele, Phys. Rev. Lett. 95, 226801 and 146802 (2005)). Time
reversal makes its Chern number zero, so `chern_number` cannot tell
its two phases apart. `z2_invariant` can. Without the Rashba term
`lam_r` each spin is a copy of the Haldane model of example 3, and
the Z2 index is half the difference of the two spin Chern numbers,
mod 2: 1 below `lam_v = 3 sqrt(3) lam_so`, where the gap closes, and
0 above. The Rashba term mixes the two spins, so the spin Chern
numbers no longer exist, but the Z2 index still does, and here it
keeps its value because the gap stays open.

`z2_invariant` follows the hybrid Wannier centers
(`hybrid_wannier_centers`) across half the Brillouin zone and counts
how often they cross the largest gap between them (Soluyanov and
Vanderbilt, Phys. Rev. B 83, 235401 (2011)). It adds k-lines where the
centers move too fast, and it refuses a model without time-reversal
symmetry, an odd number of occupied bands, or bands that touch.

## 16. A 3D topological insulator: strong and weak Z2 indices

```python
import numpy as np
from hamop import PAULI, TightBindingModel, z2_invariant_3d

s0, sx, sy, sz = PAULI["0"], PAULI["x"], PAULI["y"], PAULI["z"]
mass, Gam = np.kron(sz, s0), [np.kron(sx, s) for s in (sx, sy, sz)]

def cubic_ti(M, tz=1.0):
    """Two orbitals of opposite parity times spin on a cubic lattice:
    H(k) = [M - cos kx - cos ky - tz cos kz] tau_z + sum_i sin k_i tau_x s_i."""
    m = TightBindingModel([[0.0, 0.0, 0.0]], 4, cell=np.eye(3))
    m.add_hop(0, 0, (0, 0, 0), M * mass)
    for i, t in enumerate((1.0, 1.0, tz)):
        image = [0, 0, 0]
        image[i] = 1
        m.add_hop(0, 0, tuple(image), -0.5 * t * mass + Gam[i] / 2j)
    return m

for M, tz in [(2.0, 1.0), (1.0, 0.2), (4.0, 1.0)]:
    r = z2_invariant_3d(cubic_ti(M, tz), n_occ=2)
    print(f"M = {M}, tz = {tz}: nu0;(nu1 nu2 nu3) = {r['label']}")
```

```
M = 2.0, tz = 1.0: nu0;(nu1 nu2 nu3) = 1;(000)
M = 1.0, tz = 0.2: nu0;(nu1 nu2 nu3) = 0;(001)
M = 4.0, tz = 1.0: nu0;(nu1 nu2 nu3) = 0;(000)
```

A crystal with time-reversal symmetry in three dimensions has four Z2
indices, written `nu0;(nu1 nu2 nu3)` (Fu, Kane and Mele, Phys. Rev.
Lett. 98, 106803 (2007)). `nu0 = 1` is a **strong** topological
insulator. `nu0 = 0` with some `nu_i = 1` is a **weak** one, which is
equivalent to a stack of 2D quantum spin Hall layers; here the layers
are stacked along z, where the hopping `tz` is weak. All four 0 is an ordinary
insulator. `z2_invariant_3d` computes the 2D index of the six planes of
the Brillouin zone at 0 and half a reciprocal vector along each
direction, with `z2_invariant`, and combines them. The model has
inversion symmetry, so the parity formula of Fu and Kane (Phys. Rev. B
76, 045302 (2007)) gives the same indices from eight momenta; the
tests check that in every phase of the model.

## 17. Overlapping orbitals: Chern number, quantum metric and Hall conductivity

```python
import numpy as np
from hamop import haldane, chern_number, quantum_weight, sigma_tensor

for s in (None, 0.1):                  # without and with overlap s
    h = haldane(t1=-1.0, t2=0.1, m_ab=0.2, s=s)
    C = chern_number(h, mesh=24)
    q = quantum_weight(h, mesh=36)
    sxy = sigma_tensor(h, [0.0], mu=0.0, directions=(0, 1), mesh=72,
                       T=1.0, eta=1e-5, spin=1)[0].real * np.pi / 2
    print(f"s = {s}: Chern number {C:+.6f}, from the metric {q['chern']:+.6f}, "
          f"tr K = {q['tr_K']:.4f}, Kubo sigma_xy = {sxy:.5f} e^2/h")
```

```
s = None: Chern number +1.000000, from the metric +1.000002, tr K = 1.2101, Kubo sigma_xy = 1.00000 e^2/h
s = 0.1: Chern number +1.000000, from the metric +1.000002, tr K = 1.2111, Kubo sigma_xy = 1.00336 e^2/h
```

Since 0.16.0 the quantum geometry (`quantum_geometric_tensor`,
`quantum_metric`, `quantum_weight`) and the Berry curvature dipole
also take models with overlap. The geometry is that of the
orthogonalized orbitals, and its curvature integrates to the same
Chern number as `chern_number`. The last column is a limit to know
about: with overlap, the Kubo Hall conductivity of `sigma_tensor` is
not exactly `C e^2/h` (here 1.00336 instead of 1, on any fine mesh).
The velocity it uses with overlap corresponds to position matrix
elements `S_ij (tau_i + tau_j)/2`, and with them x and y do not
commute. The deviation grows about as the square of the overlap.

## 18. Bond currents with overlapping orbitals

```python
import numpy as np
from hamop import chain_lead_blocks, transmission, bond_currents

t, s, eps = -1.0, 0.2, 0.8            # hopping, overlap and impurity, eV
H00, H01 = chain_lead_blocks(t=t)
S00, S01 = np.eye(1), s * np.eye(1)
layers, coup = [H00, H00 + eps, H00], [H01, H01]
ov = dict(layers_S=[S00] * 3, coup_S=[S01] * 2, lead_S00=S00, lead_S01=S01)

E = 0.3
T = transmission([E], layers, coup, H00, H01, eta=1e-9, **ov)[0]
J, offs = bond_currents(E, layers, coup, H00, H01, eta=1e-9, **ov)
tE = t - E * s                        # the bond as seen at energy E
exact = (4 * tE**2 - E**2) / ((4 * tE**2 - E**2) + eps**2)
print(f"T(E) = {T:.6f}   closed form {exact:.6f}")
print("current through each bond:", np.round([J[0, 1], J[1, 2]], 6))
```

```
T(E) = 0.873127   closed form 0.873127
current through each bond: [0.873127 0.873127]
```

With overlap, an electron of energy `E` sees the coupling `E S - H`,
so this chain behaves like an orthogonal chain with hopping
`t - E s`, and the closed form of example 4 applies with that
hopping. `bond_currents` takes the same overlap arguments as
`transmission` since 0.16.0 and uses `H - E S` in place of `H`; the
current through every bond equals `T(E)`.

## 19. Optics from any code that gives H(k) and S(k) (new in 0.17.0)

Many density-functional codes return the Hamiltonian and overlap
matrices at any wave vector you ask for, but not the real-space blocks
a `TightBindingModel` is built from. `KSpaceModel` takes such a
function directly: it moves the matrices to the atom-centered gauge
and takes the k-derivatives by central differences, so every function
of the package works on it. Here a small overlap model stands in for
the external code.

```python
import numpy as np
import hamop
from hamop.berry import _bloch_periodic

# Stand-in for a density-functional code: a function that returns the
# Bloch matrices H(k), S(k) of a layer in the lattice ("periodic") gauge,
# as GPAW or Wannier90 do. Here they come from a small overlap model.
ref = hamop.TightBindingModel([[0.0, 0.0], [1.42, 0.0]], 1,
                              [[2.13, 1.23], [2.13, -1.23]])
ref.add_hop(0, 0, (0, 0), [[-0.6]])
ref.add_hop(1, 1, (0, 0), [[0.6]])
for im in [(0, 0), (-1, 0), (0, -1)]:
    ref.add_hop(0, 1, im, [[-2.7]], [[0.1]])

def my_code(k):
    return _bloch_periodic(ref, k)          # (H(k), S(k))

model = hamop.KSpaceModel(my_code, ref.positions, 1, ref.cell)
w = np.array([1.5, 2.0, 3.0])
a = hamop.sigma_optical(model, w, mu=0.0, mesh=60)
b = hamop.sigma_optical(ref, w, mu=0.0, mesh=60)
print("from H(k):   ", " ".join(f"{x:.5f}" for x in a))
print("from blocks: ", " ".join(f"{x:.5f}" for x in b))
```

```
from H(k):    1.41079 1.50208 1.77690
from blocks:  1.41080 1.50208 1.77690
```

Both agree to a few parts in a million, the error of the central
differences (`order=4` brings it down to about 1e-11). Rebuilding
real-space blocks from H(k) on a coarse k-mesh instead gets the energies
at the mesh points right but can get the optics badly wrong when hops
reach farther than half the cell: in the test suite's four-atom cell
the rebuilt model misses the conductivity by up to 28 times its size,
and in the MoS2 vacancy study that this release follows it inflated
the absorption of distorted supercells by factors of 66 to 290.

## 20. How strongly an exciton is bound in a thin layer (new in 0.17.0)

An electron and the hole it leaves behind attract each other, and in
a single layer that attraction is strong because the field lines run
mostly outside the layer. `wannier_exciton` solves the hydrogen-like
equation of the pair with the thin-layer interaction of Rytova and
Keldysh. `eps` is the average dielectric constant of the two sides and
`r0` the screening length of the layer.

```python
from hamop import wannier_exciton

# MoS2 with the reduced mass 0.271 of relaxed PBE bands at K
hbn = wannier_exciton(0.271, eps=4.45, r0=34.0)          # in hBN
free = wannier_exciton(0.271, eps=1.0, r0=2 * 3.14159265 * 6.6)
print(f"in hBN:        1s bound by {hbn.binding_energy:.3f} eV, "
      f"rms radius {hbn.radii[0]:.1f} A")
print(f"free standing: 1s bound by {free.binding_energy:.3f} eV, "
      f"rms radius {free.radii[0]:.1f} A")
print("in hBN, 1s 2s 3s (eV):", " ".join(f"{e:.3f}" for e in hbn.energies))
```

```
in hBN:        1s bound by 0.219 eV, rms radius 12.5 A
free standing: 1s bound by 0.567 eV, rms radius 10.3 A
in hBN, 1s 2s 3s (eV): -0.219 -0.051 -0.022
```

These are the numbers of the MoS2 vacancy study (0.22 eV in hBN and
0.57 eV free standing). The test suite also reproduces the 1s binding
energies that Goryca et al. (Nat. Commun. 10, 4172 (2019)) published
for MoS2, MoSe2, MoTe2 and WS2 in hBN, and the exact 2D hydrogen
series.

## 21. Absorption with excitons, from the bands of a model (new in 0.17.0)

`exciton_spectrum` solves the Bethe-Salpeter equation on the bands
of any layer model: the attraction between electron and hole, and the
exchange term that pushes bright excitons up when electron and hole sit
on the same atoms. Without the interaction it gives exactly the
`sigma_optical` result, so the two can be compared directly.

```python
import numpy as np
import hamop

# A gapped honeycomb layer (gap 2 eV at K) as a stand-in for a 2D
# semiconductor, screened like a layer in hBN
g = hamop.graphene(t=-1.0)
lay = hamop.TightBindingModel(g.positions, 1, g.cell)
lay.add_hop(0, 0, (0, 0), [[-1.0]])
lay.add_hop(1, 1, (0, 0), [[1.0]])
for im in [(0, 0), (-1, 0), (0, -1)]:
    lay.add_hop(0, 1, im, [[-1.0]])

w = np.linspace(1.0, 3.0, 201)
kw = dict(mu=0.0, mesh=36, eps=4.45, r0=34.0, eta=0.05)
free = hamop.exciton_spectrum(lay, w, interaction=False, **kw)
full = hamop.exciton_spectrum(lay, w, **kw)
print(f"lowest transition:     {free.lowest_transition:.3f} eV")
print(f"lowest bright exciton: {full.energies[0]:.3f} eV "
      f"(bound by {full.binding_energy():.3f} eV)")
print(f"absorption peak: {w[np.argmax(free.sigma)]:.2f} eV without, "
      f"{w[np.argmax(full.sigma)]:.2f} eV with the interaction")
```

```
lowest transition:     2.000 eV
lowest bright exciton: 1.667 eV (bound by 0.333 eV)
absorption peak: 2.83 eV without, 1.67 eV with the interaction
```

The interaction moves the absorption peak from 2.83 eV to a bound
exciton 0.33 eV below the lowest transition. The binding energy changes by
about 1 % between 36 x 36 and 48 x 48 meshes; check this for your own
model, since the cost grows with the cube of the number of
transitions.

## 22. A vacancy: its level, the size of the cell, and which transitions absorb (new in 0.17.0)

A missing atom leaves a level in the gap. In a supercell the vacancy
meets its periodic copies, so its level spreads into a band and the
absorption depends on the cell size. The absorption per vacancy,
`kappa`, stops changing once the copies no longer interact, which makes
it the number to report. `sigma_by_transition` says which transitions
make the absorption.

```python
import numpy as np
import hamop

# A gapped honeycomb layer whose missing atom leaves a level in the gap
lay = hamop.TightBindingModel(hamop.graphene(a=2.5).positions, 1,
                              hamop.graphene(a=2.5).cell)
lay.add_hop(0, 0, (0, 0), [[-1.0]])
lay.add_hop(1, 1, (0, 0), [[1.0]])
for im in [(0, 0), (-1, 0), (0, -1)]:
    lay.add_hop(0, 1, im, [[-1.5]])
for s in (0, 1):
    for im in [(1, 0), (0, 1), (1, -1)]:
        lay.add_hop(s, s, im, [[-0.3]])
vb, cb, gap = hamop.band_edges(lay, 0.0, mesh=30)
print(f"bands end at {vb:.2f} and {cb:.2f} eV")

w = np.linspace(0.05, 2.2, 216)
for n, mesh in [(3, 8), (4, 6), (6, 4), (8, 3)]:       # 24 x 24 equivalent
    sc = hamop.supercell(lay, n)
    vac = hamop.remove_sites(sc, [0])                  # the vacancy
    near = [i for i, p in enumerate(vac.positions)     # its neighbors
            if min(np.linalg.norm(p - sc.positions[0] - np.array(m) @ sc.cell)
                   for m in [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)])
            < 1.6]
    level = hamop.defect_bands(vac, near, mesh=mesh, window=(vb, cb))[0]
    parts = [hamop.sigma_by_transition(vac, w, 1.6, near, mesh=mesh,
                                       eta=0.05, T=0.0, direction=d,
                                       window=(vb, cb)) for d in (0, 1)]
    sig = 0.5 * (parts[0]["total"] + parts[1]["total"])
    kappa = hamop.absorption_per_defect(w, sig, vac.cell_volume, 1,
                                        0.15, gap - 0.2)
    share = hamop.integrated_absorption(
        w, 0.5 * (parts[0]["defect->conduction"]
                  + parts[1]["defect->conduction"]), 0.15, gap - 0.2) \
        * vac.cell_volume / kappa
    print(f"{n} x {n}: level {level.energy:.3f} eV, band width "
          f"{1e3 * level.width:6.1f} meV, per vacancy {kappa:5.2f} "
          f"sigma0 eV A^2, {100 * share:.0f} % defect -> conduction")
```

```
bands end at -0.10 and 1.90 eV
3 x 3: level 1.411 eV, band width  345.8 meV, per vacancy 45.31 sigma0 eV A^2, 100 % defect -> conduction
4 x 4: level 1.413 eV, band width  124.2 meV, per vacancy 51.03 sigma0 eV A^2, 100 % defect -> conduction
6 x 6: level 1.414 eV, band width   24.7 meV, per vacancy 52.03 sigma0 eV A^2, 100 % defect -> conduction
8 x 8: level 1.414 eV, band width    1.2 meV, per vacancy 52.14 sigma0 eV A^2, 100 % defect -> conduction
```

The band of the vacancy level narrows from 346 meV to about 1 meV
while the absorption per vacancy settles within 0.2 % from the 6 x 6
cell on, all of it from the filled vacancy level into the empty bands.
The meshes are chosen so that every cell samples the same 24 x 24
primitive-cell wave vectors.

## 23. Even and odd states under the mirror plane of a layer (new in 0.17.0)

A layer with a horizontal mirror plane has states that are even or
odd under z -> -z, and light polarized in the plane only connects
states of the same kind. `mirror_operator` builds the reflection from
the parity of each orbital about its own atom, and `symmetry_labels`
gives the label of every state.

```python
import numpy as np
import hamop

# A metal atom (s and pz orbitals) between two atoms at z = +-1.6 A
a = 3.2
cell = [[a, 0.0, 0.0], [0.5 * a, 0.5 * np.sqrt(3) * a, 0.0]]
xy = (np.array(cell[0]) + cell[1]) / 3.0
m = hamop.TightBindingModel([[0, 0, 0], xy + [0, 0, 1.6],
                             xy + [0, 0, -1.6]], [2, 1, 1], cell)
m.add_hop(0, 0, (0, 0), np.diag([0.5, 1.5]))
m.add_hop(1, 1, (0, 0), [[-1.0]])
m.add_hop(2, 2, (0, 0), [[-1.0]])
for im in [(0, 0), (-1, 0), (0, -1)]:
    m.add_hop(0, 1, im, [[-0.8], [-0.6]])    # s and pz to the top atom
    m.add_hop(0, 2, im, [[-0.8], [0.6]])     # pz changes sign below
m.add_hop(1, 2, (0, 0), [[-0.3]])

U = hamop.mirror_operator(m, orbital_parity=[1, -1, 1, 1])  # z -> -z
e, parity = hamop.symmetry_labels(m, U, k=[0.3, -0.7, 0.0])
for en, p in zip(e, parity):
    print(f"{en:7.3f} eV  {'even' if p > 0 else 'odd'}")
```

```
-2.517 eV  even
 -1.409 eV  odd
  1.717 eV  even
  2.209 eV  odd
```

In-plane velocity matrix elements between an even and an odd state
are zero (the tests check this to 1e-12), so a transition between
them is dark for light at normal incidence.

## 24. How a disordered 2D metal loses its conductance (new in 0.18.0)

```python
import hamop

# How fast does a disordered 2D metal lose its conductance? The
# perturbative scaling function, beta = d ln g / d ln L, against its first
# term (g in e^2/h, both spins):
for g in (5.0, 2.5, 1.6, 1.0):
    full = hamop.weak_localization_beta(g)
    one = hamop.weak_localization_beta(g, loops=1)
    so = hamop.weak_localization_beta(g, "symplectic")
    print(f"g = {g}: beta {full:+.4f} (one loop {one:+.4f}, "
          f"{100 * (full / one - 1):.0f} % more); with strong spin-orbit "
          f"{so:+.4f}")

# The Anderson model on the square lattice (one spin, hopping 1): square
# samples of 8 and 16 sites at two disorders, 60 samples each
for w in (8.0, 14.0):
    f = hamop.anderson_flow(8, 16, w, samples=60, seed=3)
    print(f"W = {w:.0f}: typical g {f['g_small']:.3g} -> {f['g_large']:.3g}, "
          f"beta = {f['beta']:+.2f} +/- {f['beta_error']:.2f}")
```

```
g = 5.0: beta -0.1275 (one loop -0.1273, 0 % more); with strong spin-orbit +0.0636
g = 2.5: beta -0.2579 (one loop -0.2546, 1 % more); with strong spin-orbit +0.1271
g = 1.6: beta -0.4159 (one loop -0.3979, 5 % more); with strong spin-orbit +0.1974
g = 1.0: beta -0.7370 (one loop -0.6366, 16 % more); with strong spin-orbit +0.3076
W = 8: typical g 0.12 -> 0.0238, beta = -2.33 +/- 0.45
W = 14: typical g 0.000808 -> 1.93e-06, beta = -8.71 +/- 0.91
```

`weak_localization_beta` is the scaling function of a two-dimensional
metal from the perturbative series of the nonlinear sigma model (terms
to five loops for the orthogonal class). Its first term is the familiar
weak localization; the higher terms add 1 % at g = 2.5, 5 % at 1.6 and
16 % at 1, so the first-order rate is good down to about g = 2 and
needs care below. With strong spin-orbit coupling ("symplectic") the
sign turns: antilocalization. `anderson_flow` measures the same slope
numerically on the Anderson model, from the typical (geometric mean)
two-terminal conductance of square samples of two sizes; deep in the
insulator the slope is large and negative, close to ln g. These two
small sizes and 60 samples are for speed; the error bar shows the
sampling error, not the effect of the leads' contact resistance.


## 25. Hall coefficient of a band, electrons and holes (new in 0.19.0)

```python
import numpy as np
from hamop import TightBindingModel, boltzmann_transport

# Illustrative square lattice (a = 2.5 Angstrom) with nearest-neighbor
# hopping -1 eV and next-nearest 0.35 eV; tau = 10 fs.
m = TightBindingModel(positions=[[0.0, 0.0]], norb=1, cell=[[2.5, 0.0], [0.0, 2.5]])
for image, t in (((1, 0), -1.0), ((0, 1), -1.0), ((1, 1), 0.35), ((1, -1), 0.35)):
    m.add_hop(0, 0, image, [[t]])

mus = np.array([-2.0, -1.0, 0.0, 1.0, 3.0, 4.6])
r = boltzmann_transport(m, mus, 300.0, mesh=300, tau=1e-14, hall=True)
e = 1.602176634e-19
for mu, R, s in zip(mus, r["hall_coefficient"], r["sigma"]):
    RH = R[1, 0, 2]                                  # E_y = R_H j_x B_z
    print(f"mu {mu:+.1f} eV: R_H {RH:+.3f} m^2/C, 1/(e R_H) = {1 / (e * RH):+.2e} "
          f"carriers/m^2, sheet resistance {1 / s[0, 0]:.0f} ohm")
```

```
mu -2.0 eV: R_H -0.614 m^2/C, 1/(e R_H) = -1.02e+19 carriers/m^2, sheet resistance 1213 ohm
mu -1.0 eV: R_H +0.353 m^2/C, 1/(e R_H) = +1.77e+19 carriers/m^2, sheet resistance 334 ohm
mu +0.0 eV: R_H +0.502 m^2/C, 1/(e R_H) = +1.24e+19 carriers/m^2, sheet resistance 275 ohm
mu +1.0 eV: R_H +0.692 m^2/C, 1/(e R_H) = +9.02e+18 carriers/m^2, sheet resistance 280 ohm
mu +3.0 eV: R_H +1.504 m^2/C, 1/(e R_H) = +4.15e+18 carriers/m^2, sheet resistance 414 ohm
mu +4.6 eV: R_H +4.987 m^2/C, 1/(e R_H) = +1.25e+18 carriers/m^2, sheet resistance 1110 ohm
```

A Hall measurement reports R_H, and `1 / (e R_H)` is often read as the
carrier density with its sign. `boltzmann_transport(..., hall=True)`
computes R_H from the bands in the same relaxation-time picture as the
conductivity: the weak-field Hall conductivity follows from the band
velocities and the band curvature (the inverse effective mass), and
R_H from it and the conductivity. Near the bottom of the band the
carriers are electrons and R_H is negative. Here the sign changes
already below the middle of the band: past the saddle point of this
band (at -1.4 eV) the Fermi line closes around the corner of the
Brillouin zone, and the carriers behave as holes, although the band is
less than half full. `1 / (e R_H)` is then not the electron density.
With a constant tau, R_H does not depend on tau. The weak-field formula
holds when `omega_c tau` is small; the Hall part is for orthogonal
models with nondegenerate bands.
