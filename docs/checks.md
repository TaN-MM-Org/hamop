# How the results are checked

355 automated tests run on every change, on Python 3.9, 3.10, 3.11,
3.12, 3.13 and 3.14, and once more on Python 3.10 with the oldest
NumPy (1.22.0) and SciPy (1.8.0) the package allows. The numerical
tests compare the package with a closed-form result, a symmetry, or a
second calculation done a different way; none compares against a
number stored from an earlier run. The main checks, with the
tolerances the tests use:

**Bands, DOS, optics**

- The chain's bands equal `e0 + 2t cos ka` to 1e-12; with overlap `s`
  they equal `2t cos ka / (1 + 2s cos ka)` to 1e-12.
- The chain's DOS at the band center equals `1/(2 pi |t|)` to 5e-4,
  and the DOS integrates to the orbital count to 1e-6.
- Graphene's bands touch at K to 1e-9 and sit at `-/+ 3|t|` at the zone
  center to 1e-12. Its optical conductivity at 1.0 and 1.3 eV is
  within 5 % of `e^2/(4 hbar)`.
- At `T = 0` a level exactly at `mu` is half occupied: the optics
  then equal the `T = 1 K` result to 1e-12 and half the result with
  `mu` in the gap, and `carrier_count` gives exactly 1 (spin 2 times
  1/2). Wrong-length, negative or unnormalized k-point weights are
  refused by `dos`, `sigma_optical`, `drude_weight`, `carrier_count`
  and `fermi_level`.
- The two-site molecule absorbs at `2|t|` (within 2e-3 eV) with the
  hand-derived peak height to 1e-3 relative; the Lorentzian lineshape
  also gives its hand-derived peak height to 1e-3.
- Shifting the energy zero with overlap (`H -> H + cS`) changes the
  conductivity, the tensor and the Drude weight by less than 1e-10
  (relative, for the Drude weight).
- The Drude weight of the half-filled chain equals `8 spin |t| a` to
  1e-3 relative, and is below 1e-12 for an empty or full band. At
  graphene's Dirac point, where the two bands are degenerate, it equals
  the eigenvector-free form `Tr[(dH/dk)^2] (-df/de)` to 1e-12 in both
  directions, and on a mesh through K and K' `D_xx = D_yy` to 1e-12, as
  the hexagonal symmetry requires.
- The routines that loop over k-points (`bands`, `dos`, `fermi_level`,
  `carrier_count`, `sigma_optical`, `sigma_tensor`, `drude_weight`)
  agree with the 0.12.1 one-k-point-at-a-time code, kept in the tests
  as the reference, to 1e-12 relative for six models (orthogonal,
  overlapping, complex, spinful, with dipole blocks, and one whose
  overlap matrix drops a state at every k-point).
- An on-site transition is exactly dark without a dipole block; with
  one, its peak matches the hand-derived value to 1e-3 relative, in
  the dense route. The same holds in a nonorthogonal basis (two
  uncoupled atoms give exactly twice one atom).

**Topology and geometry**

- The Haldane model's Chern number is 1 in the topological phase and 0
  in the trivial phase, to 1e-12; it flips sign with the flux; all
  bands together give 0. The same integers come out with overlap and
  in both frames; the sparse solver gives 2 for two stacked copies,
  like the dense one.
- `sigma_xy(0)` equals the Chern number times `e^2/h` to 1e-6, sign
  included, and the tensor is antisymmetric to 1e-12.
- The block versions of `berry_curvature` (and so `chern_number`),
  `band_curvatures`, `berry_dipole` and `quantum_weight` (0.14.0) agree
  with the 0.13.0 point-by-point code, kept in the tests as the
  reference: plaquette fluxes to 1e-10 for six models in both frames
  (Haldane in both phases, with overlap, Kane-Mele, all bands, and a
  Hofstadter cell with three filled bands; measured differences are
  below 1e-14), the energies at the plaquette centers to 1e-12 and the
  curvature dipole (`method="fermi"`) to 1e-10 relative, and the
  quantum-weight tensor to 1e-9 relative (its finite differences
  amplify rounding; measured 1e-12).
- The SSH chain's Zak phases are 0 or pi to 1e-9 and differ by pi,
  with and without overlap.
- The Kane-Mele model equals two Haldane copies to 1e-12, and its gap
  at K is `6 sqrt(3) lambda_so` to 1e-9.
- The Chern marker of a 10 x 10 flake sums to zero to 1e-8, and its
  bulk average is within 0.05 of the Chern number.
- The Berry curvature dipole is below 1e-10 with inversion symmetry
  and below 1e-12 for completely filled bands. For gapped graphene it
  at least halves when the mesh doubles, and one strained bond makes
  it more than 10 times larger. With one mirror line, the component
  along the mirror is below 1e-8 times the other one. The two
  integral forms agree within 10 %.
- The quantum metric and curvature match the two-band closed forms to
  1e-4 relative; `tr g >= 2 sqrt(det g) >= |Omega|` holds at 25 random
  points per phase; the integrated Chern number is within 0.02 of the
  lattice one; `tr K >= |C|` holds in both phases.
- Listing the two lattice vectors of a crystal in the other order
  changes nothing (0.15.0): the Haldane model's Chern number stays 1 in
  both frames and with the sparse solver, matching `sigma_xy` to 1e-6;
  its plaquette fluxes are the same set to 1e-12; the Berry curvature
  dipole of strained gapped graphene is the same vector to 1e-10
  relative, by both integral forms.
- `berry_phase` with a closing reciprocal vector gives the same phase,
  to 1e-10, wherever the loop starts, in both frames, and in the atomic
  frame it equals an independent construction from periodic-gauge
  eigenvectors (0.15.0). Its sign is pinned to the spin-1/2 case: the
  exact phase of the discrete loop to 1e-10, and `pi (1 - cos theta)`
  to 1e-4 for 400 points.

**Magnetic fields and spin**

- A flux-threaded ring matches `2t cos((2 pi j + Theta)/N)` to 1e-12;
  two gauges give the same spectrum to 1e-12; the flux through one
  square is exact to 1e-12; the spectrum repeats after one flux
  quantum to 1e-12.
- The lowest Landau level of the square lattice sits at
  `-4|t| + hbar omega_c / 2` within 3 %.
- At zero flux the magnetic supercell equals folded bands to 1e-12;
  at half a flux quantum the square lattice matches
  `+/- 2|t| sqrt(cos^2 kx + cos^2 ky)` to 1e-12; at 1/3 the lowest
  band's Chern number matches `sigma_xy` to 1e-4.
- Spin doubling gives doublets to 1e-12, and a Zeeman term splits
  them by `2B` to 1e-12. With overlap, the Zeeman-split bands equal
  `(2t cos ka -/+ B)/(1 + 2s cos ka)` to 1e-12.
- A positive flux is a field along +z in `with_peierls` and in
  `magnetic_supercell`, for either order of the lattice vectors: the
  phase around a counterclockwise unit square is `+2 pi p/q` to 1e-12,
  and both orders give the Chern number -1 and the same `sigma_xy`
  within 1e-3 at flux 1/3 (0.15.0).
- `kane_mele` with its default arguments builds exactly the blocks of
  0.14.0. With `lam_v` it equals two Haldane copies to 1e-12, and the
  smaller of its gaps at K and K' is `2 |3 sqrt(3) lam_so - |lam_v||`
  to 1e-12. With `lam_r` each Rashba block equals `i lam_r (s x d)_z`
  for the bond direction `d` to 1e-15, time reversal holds to 1e-12,
  the bands form Kramers pairs at the four time-reversal-invariant
  momenta to 1e-12, and S_z is no longer conserved.

**Transport**

- The lead surface Green function matches its closed form to 1e-6.
- A clean chain transmits 1 inside the band (to 1e-4) and 0 outside
  (to 1e-8); with overlap it still transmits 1 inside the band; two
  uncoupled chains transmit 2.
- One impurity matches the closed form to 1e-5.
- The recursive sweep equals direct inversion to 1e-10 (1e-12 with
  self-energies, and with overlap at `eta = 0.05`); sparse equals
  dense to 1e-12.
- With overlap, the lead surface Green function matches its closed
  form to 1e-12 at `eta = 0.05`, the Green function of the closed
  device (leads detached) equals `(zS - H)^-1` to 1e-12, and `i(G - G^dag) = G(GamL + GamR + 2 eta S)G^dag` holds to
  1e-12.
- The Buttiker probe at zero coupling equals the coherent result to
  1e-12 and matches the single-site closed form to 1e-8; a probe on
  every layer gives a resistance linear in length (R^2 > 0.9999);
  current is conserved to 1e-12.
- SCBA with zero disorder equals the coherent result to 1e-12; its
  fixed point is converged below 1e-10 with `Im Sigma <= 0`; the
  central layer of a long chain matches the bulk SCBA equation to
  1e-3.
- The closed-device LDOS equals the eigenvalue sum to 1e-13 (and to
  1e-12 with overlap); bond currents obey Kirchhoff's law to 1e-7
  and every cut carries T to 1e-6.
- `principal_layers` reproduces hand-built blocks exactly and refuses
  layers that are too thin. A chain of spacing 1.42 Angstrom cut with
  width 1.42 gives 40 one-site layers (width 2.84: 20 two-site layers),
  and the impurity chain built that way matches its closed form to
  1e-5.
- `sancho_rubio` refuses at `eta = 0` inside the band; at `eta = 0`
  outside the band it matches the real closed form to 1e-12, and at
  `eta = 1e-12` inside the band the complex one to 1e-10. At the band
  center and other lead resonances (E = 0, 8.9e-16, 1e-10, 1.0 eV)
  with `eta = 1e-8` it matches the closed form at the same complex
  energy to 1e-8 for the chain, the chain with overlap and a two-site
  layer; the impurity chain's `T(E)` there matches its closed form to
  1e-7, and the 30 K conductance on a grid containing E = 0 matches
  the one from the closed-form `T(E)` to 1e-7.
- Finite temperature: for a constant `T(E) = tau` the conductance is
  `spin tau` to 1e-10, the Seebeck coefficient is below 1e-12 V/K and
  the Lorenz ratio equals `(pi^2/3)(k/e)^2` to 1e-9 relative at 30,
  300 and 900 K (exact for constant `T(E)`); for a linear `T(E)` the
  Seebeck coefficient equals the Mott form and the Lorenz ratio its
  closed form, both to 1e-9 relative (exact for linear `T(E)`); the
  current through a constant `T(E)` is `spin tau V` to 1e-10 and odd
  in the bias. For the impurity chain at 30 K the conductance matches
  `2 T(mu)` of the closed form to 1e-5 and `I/V` at a 0.1 mV bias
  matches `G` to 1e-6 relative; a band-edge step matches
  `2 [f(-2|t|) - f(2|t|)]` to 1e-4 on a 1e-5 eV grid.

**Wannier centers and the Z2 index (0.15.0)**

- A band made of one orbital has its hybrid Wannier center on that
  orbital, at (0.3, 0.6) of an oblique cell, to 1e-12 (atomic frame),
  and at 0 in the periodic frame; the SSH chain's center sits at the
  middle of the strong bond, 1/4 or 3/4 of the cell, to 1e-9.
- -2 pi times the sum of the centers equals `berry_phase` along the
  same loop to 1e-10 (mod 2 pi), for one and two occupied bands, with
  overlap, in both frames. The winding of the centers across the zone
  equals `chern_number`, a different algorithm, to 1e-9 for both
  Haldane phases, both flux signs and both orders of the lattice
  vectors.
- The Z2 index of the Kane-Mele model equals half the difference of
  its two spin Chern numbers, mod 2 (from `chern_number` of the two
  Haldane copies), at five values of `lam_v` on both sides of
  `3 sqrt(3) lam_so`, in both frames and along both axes.
- For a four-band model with inversion symmetry it equals the parity
  index of Fu and Kane (Phys. Rev. B 76, 045302 (2007)), computed from
  the parity eigenvalues at four momenta, on both sides of each of the
  model's three gap closings, with and without a term that mixes the
  spins.
- Along paths of growing Rashba coupling (up to 0.06 eV) on which the
  gap stays above 0.05 eV it keeps its value, 1 and 0. Two copies of a
  quantum spin Hall insulator give 0 (two crossings), one copy next to
  an ordinary insulator 1 (one crossing); coarse starting grids give
  the same result after refinement; a nearest-neighbor overlap of 0.1
  or 0.2 changes nothing. Models without time reversal, without Kramers
  pairs, with an odd `n_occ` or without a gap are refused.

**3D Z2 indices, overlap in geometry and currents, input checks (0.16.0)**

- `z2_invariant_3d` gives the four indices of the parity formula of
  Fu and Kane (eight momenta, combined as in Eqs. 2 and 3 of Fu, Kane
  and Mele) in six phases of a four-band cubic model: strong with
  (000) and with (111), weak along one or all three directions, and
  ordinary. The atomic frame and a sheared cell give the same indices;
  a term that breaks inversion but keeps the gap open changes nothing;
  Kane-Mele layers stacked along z give `0;(00z)` with `z` the 2D index
  of one layer from `z2_invariant`.
- With an overlap `S = 1 + r H` (which commutes with `H`, while
  `dS/dk` is not zero) the quantum geometric tensor equals that of the
  orthogonal model at 30 random k-points to 1e-9 relative (measured
  4e-11, the finite differences). With overlap it does not change
  under `H -> H + c S` (measured 9e-11), `tr g >= 2 sqrt(det g) >=
  |Omega|` holds at 25 points, and its curvature integrates to the
  plaquette Chern number within 1e-5 on a 36 x 36 mesh (measured 1.6e-6,
  as without overlap) for three models with Chern numbers 1, 0 and -1.
- The Berry curvature dipole with overlap: the two integral forms
  converge to each other (19 %, then 2.0 % apart on meshes 48 and 144);
  the single mirror forces it perpendicular to the mirror (to 1e-8 of
  the other component); a shift of the energy zero with `mu` changes it
  by less than 1e-10 relative; filled bands and inversion give zero.
- Bond currents with overlap obey Kirchhoff's law (1e-7), every cut
  carries the `T(E)` of `transmission` with the same overlap (1e-6),
  and the impurity chain with overlap matches the closed form with the
  hopping `t - E s` (1e-7; measured 6e-9). With `H` in place of
  `H - E S` the cuts are off by 0.14.
- With overlap `s = 0.1` the Kubo `sigma_xy(0)` of the insulating
  Haldane model is 1.00336 e^2/h on meshes 36 and 72 (a documented
  limit, see Limits), while its Chern number is 1.
- `chern_number` refuses gapless graphene (Dirac points on the grid)
  and the spin-degenerate lowest band of the Kane-Mele model, in both
  frames and with the sparse solver; gapped models give the same
  integers as before. `dos`, which since 0.16.0 adds only the states
  within 9 widths of each energy, equals the full Gaussian sum to
  1e-13 of its largest value (measured 4e-15), also for a model whose
  band count changes with k. NaN and infinite inputs listed under
  "When it refuses" are refused.

**Large systems, k-grids, interpolation, files, fitting**

- Sparse and dense matrices are identical; Lanczos matches the open
  chain's closed form to 1e-8 (with overlap too).
- KPM DOS: band-center value within 1 %, integral within 0.5 %, zero
  outside the band with overlap. The in-place Chebyshev recurrence
  equals the 0.12.1 one to 1e-12 (exact trace) and bit for bit
  (stochastic trace); bounds that cut the spectrum are refused. KPM conductivity: molecular line
  weight within 3 % of the closed form, and within 2 % of the dense
  route on a dimerized chain.
- The time-reversal fold reproduces DOS and conductivity to 1e-12 and
  the Drude weight to 1e-10; the six-fold fold of graphene reproduces
  the DOS to 1e-12 and the chemical potential to 1e-9, and wrong
  operations are refused. `find_point_group` finds 12, 8 and 2
  operations for the hexagonal, square and chain lattices. Operations
  given as a generator are checked like a list. On an uneven mesh,
  (8, 4) or (6, 3), a group that moves grid points off the grid is
  refused, and the two axis mirrors of the square lattice, which fit,
  reproduce the full-grid DOS to 1e-12. The array versions of the
  orbit fold and of the time-reversal fold (0.14.0) give the points,
  order and weights of the 0.13.0 loops (weights exactly, k-points to
  1e-13).
- A model whose overlap matrix drops a state at one k-point only:
  `fermi_level` returns the root of `carrier_count` to 1e-9,
  `band_edges` the extremes of a k-point-by-k-point loop exactly, and
  `carrier_density` and its inverse are consistent to 1e-8.
- Fourier interpolation reproduces the bands to 1e-12 for five models
  and flags a too-coarse grid.
- A hand-written graphene `hr.dat` reproduces `graphene()` bands to
  1e-12 and its optical conductivity to 1e-10; a hand-written graphene
  `tb.dat` (Wannier90 number formats, a degeneracy-2 shell, centers
  off the plane) reproduces the bands to 1e-12 and both in-plane
  optical conductivities to 1e-7 relative (the file stores 8
  significant digits), while moving the centers to the origin changes
  the optics by more than 1 %; a save/load round trip
  keeps each block to 1e-9 (the file stores 10 decimals); four kinds
  of corrupted file (too few lines, a duplicate element, a short
  degeneracy list, a non-Hermitian Hamiltonian) and a mismatched cell
  are refused.
- On the chain the fit covariance matches its closed form to 1e-6
  relative; 300 seeded simulated experiments match the reported error
  bars within 15 %; a design that cannot separate the parameters is
  refused.
- Propagated error bars of band energies (linear in the parameters)
  match the closed form `g^T C g` to 1e-6 relative; across 200 seeded
  simulated experiments the scatter of the fitted band width matches
  its propagated error bar within 15 %, and the p-values of these
  correct-model fits fall below 0.1 in 4 % to 16 % of cases (10 %
  expected). The p-value equals the closed-form chi-squared tail for
  2 and 10 degrees of freedom to 1e-12. The Monte Carlo method agrees
  with the linear one within 5 %; for a quantity with zero slope the
  linear method is refused and the Monte Carlo mean and spread match
  the chi-squared closed form within 6 % and 10 %.
- The sheet formulas match an independent thin-film (Airy) calculation
  of a film of vanishing thickness carrying the same sheet conductance
  to 1e-6, for five combinations of conductivity and refractive
  indices, with `T + R + A = 1` to 1e-14. The fine-structure constant
  agrees with SciPy's CODATA value to 1e-8; free-standing graphene
  absorbs 2.3 %, as reported by Nair et al. (2008); the inverse
  recovers the film's conductivity to 1e-5, and its error bar matches
  20000 seeded noisy measurements within 3 %.
- `compare_models`: for the chain with and without a second-neighbor
  hopping (energies linear in the parameters) the chi-squared and F
  statistics equal the least-squares closed forms computed with
  `numpy.linalg.lstsq` to 1e-6 relative, and the p-values the
  chi-squared and F tail functions to 1e-6; across 60 seeded simulated
  experiments without `t2` the statistic averages 1 (within 0.45; it
  came out 1.25) and p < 0.1 occurs 1 to 13 times (11); with
  `t2 = 0.1 eV` the p-value is below 1e-10 and the fitted `t2` is
  within 4 error bars of the truth.
- `carrier_density`: the chain matches the exact integral of its
  density of states (adaptive quadrature) to 1e-9 at five chemical
  potentials, and graphene matches its closed-form dispersion summed
  on the same grid to 1e-10, with electron-hole symmetry to 1e-10.
  The inverse returns the chemical potential to 1e-9, its interval
  ends reproduce the density minus and plus its error to 1e-6 of the
  error, `dn/dmu` equals a finite difference of the density to 1e-6
  and the chain's closed form to 1e-3. For graphene at 0.2 and 0.4 eV
  (300 K) the density matches the Dirac cone (by quadrature) and the
  quantum capacitance matches `2 e^2 mu / (pi (hbar v_F)^2)` within
  1 %; the lattice bands deviate from the cone by 0.1 % and 0.4 %.
  The elementary charge equals SciPy's exact SI value.

**Bulk transport and ribbons (0.14.0)**

- `boltzmann_transport` for the chain matches an adaptive quadrature of
  the closed-form dispersion (no eigenvectors, no mesh) to 1e-9 for the
  conductivity, the Seebeck coefficient and the Lorenz ratio, with a
  constant and with an energy-dependent relaxation time (measured
  1e-13). Graphene at +/-0.3 eV and 300 K matches the Dirac-cone closed
  forms within 1 % (measured deviations below 2.5e-3): the conductivity
  `e^2 tau v_F^2 N(mu) / 2`, the Seebeck coefficient
  `-(pi^2/3)(k_B/e)(kT/mu)`, the Lorenz ratio
  `(pi^2/3)(k_B/e)^2 [1 - (pi^2/3)(kT/mu)^2]`, and, for `tau ~ |E|`,
  the Seebeck coefficient of a conductivity that grows as `E^2`. With a
  constant relaxation time the conductivity equals the Drude weight
  times `tau / (pi hbar)` to 1e-10, at the Dirac point too; rotating an
  anisotropic crystal rotates all three tensors to 1e-9; a constant
  relaxation time scales the conductivity and drops out of `S` and the
  Lorenz ratio to 1e-12. The Planck constant equals SciPy's exact SI
  value.
- A chain lying at 30 degrees in a plane gives the DOS, chemical
  potential and carrier density of `linear_chain` to 1e-12, and its
  Drude weight and Boltzmann conductivity projected on x and y are the
  chain's times cos^2 and sin^2 of the angle. A strip of the square
  lattice matches its closed-form bands to 1e-12 and, built a second
  way as a 2D model with a vacuum cell, gives the same DOS, optics and
  Boltzmann results to 1e-12.

**Localization in two dimensions (0.18.0)**

- `weak_localization_beta`: one loop equals -2/(pi g) (1e-14); every
  class equals its printed series term by term (1e-14); the symplectic
  series equals -2 beta_O(-t/2) to the t^5 term, as Evers and Mirlin
  state; the full orthogonal series is 1, 5 and 16 % above one loop at
  g = 2.5, 1.6 and 1, as the Supplemental Material of the letter
  "Mg-capped GaN hole gases sit among neutral Mg at the two-dimensional
  metal-insulator crossover" prints (measured 1.3, 4.5 and 15.8 %).
- A clean strip conducts exactly its number of open channels (1e-6):
  all of them at the band center with open sides, and those with
  |E - eps_n| < 2 at E = 2.5.
- The recursive and the dense NEGF routes give the same conductance for
  a disordered sample (1e-9), and the same seed the same samples.
- One dimension, weak disorder: d <ln T> / dL equals -2 gamma with
  Thouless's gamma = W^2 / (24 (4 - E^2)) at E = 0.5, within four
  standard errors of the sampling (measured within 1 %); the band
  center E = 0 is avoided, where the Kappus-Wegner anomaly changes it.
- Since 0.18.1 the samples are solved in one batched recursion; each
  conductance equals `transmission` on the same sample from
  `anderson_layers` with the same seed (1e-10; measured below 1e-14),
  with open and periodic sides, at and away from the band center, and
  for a single column.
- Two disorders in the insulator: the conductance falls with size, and
  the slope is more negative for the stronger disorder and smaller g.

**Hall effect in the Boltzmann picture (0.19.0)**

- A nearly parabolic band: the Hall coefficient of the square lattice
  near its bottom is -1/(n e) and near its top +1/(p e), with n and p
  counted on the same k-grid, to 0.3 %; an elliptical pocket (hoppings
  -1 and -0.4 eV) gives -1/(n e) too, and a constant tau drops out
  (1e-10). At half filling particle-hole symmetry gives R_H = 0
  (1e-12).
- Non-circular Fermi lines (next-nearest hopping 0.35 eV): the Hall
  conductivity of an electron pocket at Gamma and a hole pocket at M
  equals N. P. Ong's geometric formula, from the area swept by the mean
  free path around the Fermi line, traced independently by root
  finding, to 1 % at 150 K (the remaining difference is the finite
  temperature: done once outside the test suite, 0.4 % at 150 K and
  1.5 % at 300 K for the electron pocket, on meshes of 400 and 800),
  with opposite signs for the two pockets.
- Simple cubic lattice near its band bottom: R_yxz, R_zyx and R_xzy are
  each -1/(n e) within 1 %.
- Refused: overlap models, and a mesh on which degenerate states carry
  the conductivity (an explicitly spin-degenerate model).

**External Bloch matrices, excitons and defects (0.17.0)**

- `KSpaceModel` built from a model's own H(k) and S(k), in either
  gauge, gives the same matrices to 1e-13, derivatives within 1e-5
  (order 2, measured 2e-6) and 1e-10 (order 4, measured 1e-11) of the
  exact ones, and the same optical conductivity to the same accuracy,
  with overlap and complex blocks. Halving the step divides the error
  by 4 (order 2) and 16 (order 4) within 5 %. Bands and the Chern
  number of the Haldane model come out the same. In a four-atom cell
  whose hops reach beyond half the cell, blocks rebuilt from a 2-point
  k-mesh reproduce the energies at the mesh points to 1e-12 but miss
  the conductivity by more than 20 % of its peak (measured: 28 times
  it), while the `KSpaceModel` of the same H(k) agrees to 1e-5. Feeding
  lattice-gauge matrices as `gauge="atomic"` leaves the energies right
  but changes the optics by more than 5 %, which the tests pin as the
  reason the gauge must be stated.
- `wannier_exciton` with `r0 = 0` gives the 2D hydrogen series
  `-4 Ry mu / (eps^2 (2n - 1)^2)` for n = 1 to 4 to 1e-5 (measured
  2e-7) and the 1s radius `sqrt(3/8) a_B`. It reproduces the 1s binding
  energies of M. Goryca et al., Nat. Commun. 10, 4172 (2019) for MoS2
  (two samples), MoSe2, MoTe2 and WS2 in hBN within 1.5 meV, the
  rounding their two- or three-digit parameters allow (measured at most
  1.4 meV), and the values of the MoS2 vacancy study (0.22 eV in hBN
  and 0.57 eV free standing for a reduced mass of 0.271). Its
  Gaussian-basis integral matches an adaptive quadrature to 1e-13, and
  `keldysh_potential` matches the q-space form to 1e-7. CODATA 2018
  constants give `e^2^2 / (4 hbar^2/2m) = Ry` to 1e-9.
- `exciton_spectrum` without the interaction equals the average of
  `sigma_optical` over x and y to 1e-10, also with overlap. For two
  parabolic bands its binding energy lies within 5 % of
  `wannier_exciton` and changes by less than 1 % between 24 x 24 and
  36 x 36 meshes. Shifting the whole crystal, or moving an atom by a
  lattice vector, leaves energies and spectrum unchanged to 1e-9. The
  exchange term never lowers a level and does change some; stronger
  screening binds less; the exciton states are orthonormal. The same
  layer made spinful (`with_spin`, `spin=1`) gives the singlets of the
  spinless calculation and three triplets for each of its states to
  1e-9, and the same absorption to 1e-8.
- A pristine supercell gives the same optical conductivity as the
  primitive cell on the equivalent mesh to 1e-10 (also in 3D space with
  overlap and dipole blocks), and its Gamma-point energies are the
  folded bands. A vacancy in a gapped honeycomb layer gives one in-gap
  band at 1.414 eV whose width falls from above 0.3 eV (3 x 3) to below
  2 meV (8 x 8), while the absorption per vacancy changes by less than
  0.5 % between 6 x 6 and 8 x 8 and by more than 10 % from 3 x 3. The
  transition classes add up to `sigma_optical` to 1e-10 at 0 and 300 K.
- In a three-atom layer with a horizontal mirror, every state is even
  or odd (labels +-1 to 1e-8), with the image atom in the same or in
  another cell, and in-plane velocity matrix elements between opposite
  parities vanish to 1e-12. Operators that are not symmetries are
  refused.
