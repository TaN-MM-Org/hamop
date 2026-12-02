# Tutorials

Three scripts in `examples/` carry a complete analysis from data to a
result with error bars. Each uses only `hamop`, makes its own synthetic
"measured" data with a fixed seed (replace them with yours), runs in
seconds and prints the result below. The test suite runs all three and
checks every printed number. Since 0.14.0 the scripts are also in the
source distribution, so the check runs from an unpacked sdist too.

## Gated graphene: from a Hall density to the absorption edge

`examples/tutorial_gated_graphene.py` starts from eight Hall readings
of the electron density of a gated graphene sheet. It averages them,
turns the density into the chemical potential `mu` with
`chemical_potential_from_density` (the interval comes from solving for
the density minus and plus its error), reports the quantum capacitance,
and computes the optical conductivity and the transmittance relative to
the bare substrate around the Pauli-blocking edge at `2 mu`. Below the
edge the transitions are blocked because their final states are
already filled; above it the absorption returns to the universal value.
The numbers in brackets are the conductivity at the two ends of the
`mu` interval.

```
Hall density: n = (5.980 +/- 0.047) x 1e12 cm^-2
chemical potential: mu = 0.2448 eV, interval [0.2438, 0.2458] eV
Pauli-blocking edge: 2 mu = 0.490 +/- 0.002 eV
quantum capacitance: 7.57 microfarad/cm^2
photon (eV)  Re sigma / (e^2/4 hbar)   T/T_bare (substrate n = 1.5)
   0.30      0.028 [0.027, 0.029]           0.9995
   0.45      0.326 [0.318, 0.334]           0.9940
   0.60      0.888 [0.884, 0.892]           0.9839
   0.90      1.014 [1.014, 1.014]           0.9817
```

## Band fit with a model check

`examples/tutorial_band_fit_model_check.py` fits 20 measured band
energies of a chain. The nearest-neighbor model fails its p-value test.
`compare_models` asks whether a second-neighbor hopping `t2` is needed
and answers yes, with a p-value of 2e-53. The extended model fits well
(p = 0.93) and recovers the true parameters within their error bars.
The last lines show why the check matters: at `k = pi`, a point the
measurement did not reach, the nearest-neighbor model predicts the band
top 0.17 eV too low, about 14 times its own error bar, while the
extended model is within its error bar of the truth.

```
step 1, nearest-neighbor fit: chi2 = 245.8 for 18 dof, p = 5.8e-42
step 2, is t2 needed? Delta chi2 = 236.5 for 1 dof, p = 2.3e-53
step 3, extended fit: chi2 = 9.3 for 17 dof, p = 0.93
   t  = -0.9991 +/- 0.0049 eV   (truth -1)
   e0 = +0.1966 +/- 0.0067 eV   (truth +0.2)
   t2 = +0.0749 +/- 0.0049 eV   (truth +0.08)
step 4, quantities not measured directly:
   band width 4|t|      = 3.9962 +/- 0.0194 eV   (truth 4)
   band top, k = pi     = 2.3446 +/- 0.0156 eV   (truth 2.36)
   same, nearest-neighbor model only: 2.1886 +/- 0.0118 eV
```

## Thermopower: what scatters the electrons?

`examples/tutorial_thermopower_scattering.py` takes six gate densities
of a graphene sheet, each with a Hall density (2 % error) and a Seebeck
coefficient `S` (error 1.5 microvolt/K) at 300 K. In the Boltzmann
picture `S` does not depend on the size of the relaxation time, but it
does depend on how the relaxation time changes with energy. The script
models that change as `tau ~ |E|^p` and finds `p` from the data: it
turns each density into `mu` with `chemical_potential_from_density`,
computes `S(mu)` with `boltzmann_transport`, adds the spread of `S`
over each `mu` interval to the error of that point, and fits `p` by
weighted least squares. The data were made with `p = 1`, for which the
conductivity of the Dirac cone grows linearly with the density. The
fit recovers `p = 1.00 +/- 0.02` with an acceptable chi-squared, and
the constant-`tau` model (`p = 0`), which predicts about half the
measured thermopower, is ruled out.

```
n (1e12/cm^2)   mu (eV)   S measured     S fit   S, constant tau
   2.00      0.1364    -94.0 +/- 1.5    -94.9        -50.3
   3.08      0.1727    -81.3 +/- 1.5    -80.2        -43.1
   4.10      0.2008    -67.8 +/- 1.5    -68.2        -35.3
   4.95      0.2218    -66.4 +/- 1.5    -63.9        -33.2
   6.46      0.2546    -52.5 +/- 1.5    -55.1        -28.4
   7.92      0.2827    -50.8 +/- 1.5    -50.8        -26.0
(S in microvolt/K; negative: electrons)
scattering exponent p = 1.00 +/- 0.02   (tau ~ |E|^p)
fit: chi2 = 5.8 for 5 dof, p-value 0.33
constant tau (p = 0): chi2 = 2779 for 6 dof, p-value 10^-597
```
