# Changelog

Every physical claim added in any release is pinned by a test against
an exact result; the release notes on GitHub carry the full anchor
lists. Versions below 1.0 may move the API between minor versions;
such changes are called out here and in the release notes.

## 0.19.1 (2026-12-16)

The MoS2 vacancy study that hamop comes from is now published:
T. M. Mahim, M. M. Rahman and A. S. M. Mohsin, "Sub-gap optical
absorption of sulfur vacancies in monolayer MoS2: supercell size
effects, vacancy arrangement, and a machine-learning Hamiltonian
model", Materials Today Communications, 116944 (2026),
doi:10.1016/j.mtcomm.2026.116944. The README, the package docstring,
the method notes of `kspace`, `excitons` and `defects`, and
CITATION.cff now cite the published article instead of the
manuscript; the section numbers they point to were checked against
the accepted manuscript. No code changed, and every result is the same.

## 0.19.0 (2026-12-06)

The Hall effect in the Boltzmann picture, which the limits listed as
missing. Every earlier result is unchanged.

### Added

- `boltzmann_transport(..., hall=True)`: the weak-field Hall
  conductivity sigma_abc (per tesla) and the Hall tensor R_abc
  (E_a = R_abc j_b B_c; `[1, 0, 2]` is the usual R_H of a sheet), in the
  relaxation-time approximation with tau(E), from the band velocities
  and the exact band curvature of perturbation theory. Checked against
  -1/(n e) and +1/(p e) for nearly parabolic bands in 2D and 3D, zero at
  particle-hole symmetry, and N. P. Ong's geometric formula for
  non-circular Fermi lines (1 %). Orthogonal models without dipole
  blocks, nondegenerate bands.
- Example 25; 4 new tests (355 in all).

## 0.18.1 (2026-12-06)

Faster Anderson samples; no result changes.

### Changed

- `anderson_conductance` (and so `anderson_flow`) solves all samples
  together: the lead self-energies once, then the recursive Green
  function over the columns with the samples stacked. Measured: 100
  samples of 16 x 16 in 0.06 s instead of 0.60 s, 32 x 32 in 0.76 s
  instead of 3.1 s, 400 chains of 200 sites in 0.01 s instead of 2.6 s.
  The samples are the same as before for the same seed, and a new test
  checks every conductance against `transmission` on the same sample
  (1e-10; measured below 1e-14).

## 0.18.0 (2026-12-05)

Localization in two dimensions, used in the Supplemental Material of
the letter "Mg-capped GaN hole gases sit among neutral Mg at the
two-dimensional metal-insulator crossover" (manuscript, 2026), which
cites hamop. No earlier result changes: examples 1 to 23 print the
same as with 0.17.0.

### Added

- `weak_localization_beta`: the scaling function beta(g) of a 2D metal
  from the perturbative series of the nonlinear sigma model, for the
  orthogonal (five loops), unitary and symplectic classes.
- `anderson_layers`, `anderson_conductance`, `anderson_flow`: the
  Anderson model on the square lattice between clean leads, its
  two-terminal conductances from the recursive Green function, and the
  numerical slope d <ln g> / d ln L between two sizes.
- Example 24 in `docs/examples.md`.
- Anchors (`tests/test_localization.py`): the printed series, the
  numbers of the letter's Supplemental Material, the channel count of a
  clean strip, the dense NEGF route, and Thouless's localization length
  in one dimension.

## 0.17.1 (2026-12-03)

Documentation only: no code, results or printed output changed.

### Changed

- Plainer wording in `docs/`: the double hyphen used as a dash is
  replaced by a colon, a comma or parentheses.

## 0.17.0 (2026-12-02)

Optics from Bloch matrices taken directly from any code, excitons, and
tools for point defects in supercells, following the revised MoS2
vacancy study the package comes from (T. M. Mahim, M. M. Rahman and
A. S. M. Mohsin, "Sub-gap optical absorption of sulfur vacancies in
monolayer MoS2: supercell size effects, vacancy arrangement, and a
machine-learning Hamiltonian model", manuscript, 2026). The README is
now a short overview, and the details moved to `docs/`. No public
function was removed or renamed, and results of earlier calls are
unchanged: all 18 examples of 0.16.0 print exactly what they printed
before.

### Added

- `KSpaceModel(bloch_function, positions, norb, cell, gauge="periodic",
  delta=1e-3, order=2, time_reversal_symmetric=False)`: a model defined
  by a function k -> H(k) or (H(k), S(k)), as first-principles codes
  and Wannier interpolations give them. The matrices are moved to the
  atom-centered gauge, H_a = exp(-i k . tau_mu) H exp(i k . tau_nu),
  and differentiated by central differences (error of order delta^2,
  or delta^4 with `order=4`), as in Section 2.2 and Supplementary
  Section S2 of the study. All optics, band, DOS, carrier, Boltzmann
  and Berry-phase functions accept it; tools that need real-space
  blocks refuse it with a message. `to_atomic_gauge` does the gauge
  change alone. Why it matters: blocks rebuilt from H(k) on a coarse
  mesh mix periodic images when hops reach beyond half the cell; the
  energies at the mesh points stay right but the optics do not (28
  times the peak in the test, factors of 66 to 290 in the study).
  Tests: `tests/test_kspace.py`. Example 19.
- `wannier_exciton(reduced_mass, eps, r0, n_states=3)`: s-states of an
  electron-hole pair in a thin layer with the Rytova-Keldysh
  interaction W(q) = 2 pi e^2 / [q (eps + r0 q)], from a large Gaussian
  basis; and `keldysh_potential(r, eps, r0)`. Tests: the 2D hydrogen
  series to 1e-5, the 1s binding energies of Goryca et al., Nat.
  Commun. 10, 4172 (2019) for MoS2, MoSe2, MoTe2 and WS2 in hBN within
  1.5 meV, and the study's 0.22 eV (hBN) and 0.57 eV (free standing).
  Example 20.
- `exciton_spectrum(model, omega, mu, mesh, eps, r0, n_valence=1,
  n_conduction=1, scissor=0.0, exchange=True)`: the absorption of a
  layer model with the electron-hole interaction, from the
  Bethe-Salpeter equation in the Tamm-Dancoff form (Eqs. S3 to S5 of
  the study): the screened attraction between Loewdin atom charges
  spread as Gaussians, with the q + G = 0 term averaged over the
  k-point cell, and the exchange term between the atom charges of the
  transition densities. Without the interaction it equals
  `sigma_optical` to 1e-10; a spinful copy of a layer gives the
  singlets and three triplets per state of the spinless calculation;
  shifting the crystal or moving an atom by a lattice vector changes
  nothing. Tests: `tests/test_excitons.py`. Example 21.
- `supercell`, `remove_sites`, `site_weights`, `defect_bands`,
  `sigma_by_transition`, `integrated_absorption`,
  `absorption_per_defect`, `mirror_operator` and `symmetry_labels`:
  build supercells and vacancies, find the defect levels and the width
  of their bands, split the optical conductivity into valence ->
  defect, defect -> conduction and so on (a state is a defect state
  above a Mulliken weight of 0.25 on chosen atoms, as in Supplementary
  Section S3), the integrated sub-gap absorption and the absorption per
  defect, and the even and odd states under a mirror plane. Tests:
  `tests/test_defects.py` (a pristine supercell equals the primitive
  cell on the equivalent mesh to 1e-10; the classes add up to the
  total; a vacancy's band narrows from 0.35 eV to 1 meV while the
  absorption per vacancy settles; opposite parities give zero in-plane
  matrix elements). Examples 22 and 23.

### Changed

- The README is a short overview; examples, tutorials, conventions,
  the function list, the checks and the limits are in `docs/`, which
  now ships in the source distribution. `tests/test_tutorials.py`
  reads the tutorial output from `docs/tutorials.md`.
- The Berry-phase functions take the lattice-gauge matrices of a
  `KSpaceModel` from its `bloch_periodic` method.
- The citation of the study the package comes from now names the
  revised manuscript, and says that its first version took the
  k-derivatives from blocks rebuilt on a coarse mesh.

## 0.16.0 (2026-11-25)

The strong and weak Z2 indices of 3D crystals, overlapping orbitals in
the quantum geometry, the Berry curvature dipole and the bond currents
(all three refused them before), a gap check in `chern_number`, checks
against NaN and infinite inputs that gave silent nonsense, and a
faster `dos`. No public function was removed or renamed, and the new
arguments come last with defaults. Results of valid calls are
unchanged, except that `chern_number` now refuses bands that touch,
and `dos` sums in a different order (differences of rounding size,
4e-15 of the largest value in the tests). All 15 README examples of
0.15.0 print exactly what they printed before.

### Added

- `z2_invariant_3d(model, n_occ, n_k=48, n_lines=11, frame="lowdin",
  max_lines=1025, gap_tol=0.3, move_tol=0.3, tr_tol=1e-6,
  gap_min=1e-6)`: the indices nu0; (nu1 nu2 nu3) of a 3D crystal with
  time-reversal symmetry (L. Fu, C. L. Kane and E. J. Mele, Phys. Rev.
  Lett. 98, 106803 (2007), Eqs. 2 and 3). The 2D index of the planes at
  fractions 0 and 1/2 along each reciprocal vector is computed with the
  Wannier-center flow of `z2_invariant` and all of its checks; nu_i is
  the index of the plane at 1/2 along b_i, nu0 the sum mod 2 of the two
  planes along any b_i, and the three values of nu0 must agree. Tests
  (`tests/test_wilson_z2_3d.py`): the parity formula of Fu and Kane
  (Phys. Rev. B 76, 045302 (2007)) at the eight time-reversal-invariant
  momenta for a four-band cubic model in six phases (1;(000), 0;(111),
  1;(111), 0;(000), 0;(001), 0;(010)); the atomic frame and a sheared
  cell; an inversion-breaking term with the gap kept open; Kane-Mele
  layers stacked along z against `z2_invariant` of one layer
  (0;(001) and 0;(000)); refusals. Example 16.
- Overlapping orbitals in `quantum_geometric_tensor`, `quantum_metric`
  and `quantum_weight`: the geometry of the Loewdin-orthogonalized
  orbitals (Bloch Hamiltonian S^-1/2 H S^-1/2, projector
  S^1/2 C C^dag S^1/2) in the atomic gauge. Before 0.16.0 refused.
  Tests: with S = 1 + r H the tensor equals that of the orthogonal model
  (1e-9; measured 4e-11) although dS/dk is not zero; invariance under
  H -> H + c S (1e-9; measured 9e-11); tr g >= 2 sqrt(det g) >= |Omega|
  at 25 points; the curvature integrates to the plaquette Chern number
  within 1e-5 on a 36 x 36 mesh for Chern numbers 1, 0 and -1 (measured
  1.6e-6, 8e-7, 6e-10). Example 17.
- Overlapping orbitals in `band_curvatures` and `berry_dipole`: energies
  of H c = e S c, fluxes of the atomic frame of `berry_curvature`, and
  band velocities <n| dH/dk - e_n dS/dk |n>. Before 0.16.0 refused.
  Tests: the two integral forms converge to each other (19 %, 4.5 %,
  2.0 % apart on meshes 48, 96, 144 for overlap 0.1); the mirror
  constraint (1e-8; measured 6e-14); invariance under H -> H + c S with
  mu -> mu + c (1e-10; measured 2e-13); zero for filled bands and with
  inversion; a complete set of band curvatures sums to zero.
- `bond_currents(..., layers_S=None, coup_S=None, lead_S00=None,
  lead_S01=None)`: overlap, with H - E S in place of H. Tests:
  Kirchhoff's law (1e-7; measured 1.4e-9), every cut and both contacts
  against `transmission` with the same overlap (1e-6; measured 1e-8);
  the impurity chain with overlap s against the closed form of the
  orthogonal chain with hopping t - E s (1e-7; measured 6e-9); with H
  alone the cuts are off by 0.14. Example 18.
- `chern_number(..., gap_min=1e-6)` and `berry_curvature(...,
  gap_min=None)`: see Fixed.
- README examples 16 (3D Z2 indices), 17 (Chern number, quantum metric
  and Hall conductivity with overlap) and 18 (bond currents with
  overlap), with their output.

### Changed

- `chern_number` refuses, by default, occupied bands that come closer
  than 1e-6 eV to the empty ones at a grid point (see Fixed);
  `gap_min=None` gives the 0.15.0 behavior.
- `dos` sorts the states and adds, for each block of energies, only the
  states within 9 Gaussian widths (the terms left out are below
  exp(-40.5) = 2.6e-18 each). Measured with one thread, median of 3
  runs, on a shared machine under load: graphene with 2001 energies on
  a 300 x 300 mesh 9.3 s before, 0.33 s now (20 to 28 times faster
  between repeated measurements). Test:
  `test_windowed_dos_equals_the_full_gaussian_sum` (1e-13 of the largest
  value; measured 4e-15), also for a model whose band count changes with
  k.
- Two existing tests asserted that overlap models were refused by the
  quantum geometry and by `band_curvatures`. They now assert the new
  behavior: `tests/test_geometry.py::test_refusals` checks that an
  overlap matrix that is not positive definite is refused (the chain
  with s = 0.5 at k = pi), and `tests/test_nonlinear.py::test_refusals`
  that the band curvatures of a complete set with overlap sum to zero.
- Documented, not changed: with overlap the Kubo Hall conductivity of
  `sigma_tensor` is not exactly quantized. The velocity
  dH/dk - (e_n + e_m)/2 dS/dk corresponds to position matrix elements
  S_ij (tau_i + tau_j)/2, for which x and y do not commute. The
  insulating Haldane model with overlap 0.1 gives 1.00336 e^2/h on
  meshes 36 and 72 (1.00764 for 0.15) while its Chern number is 1.
  Test: `test_hall_conductivity_with_overlap_is_not_exactly_quantized`.
  Docstring of `sigma_tensor`, README Limits and example 17.
- The tutorials quote "hamop 0.16.0" (their output is unchanged).

### Fixed

- `chern_number` did not check the band gap, so it returned an integer
  for bands that touch, where the Chern number is not defined: gapless
  graphene with its Dirac points on a 24 x 24 mesh gave 0.0, and the
  lowest band of the Kane-Mele model, degenerate with the second,
  raised "vanishing link overlap; refine the grid", which no grid
  fixes. The direct gap above band `n_occ` is now checked at every grid
  point, by the dense and the sparse solver, in both frames. Test:
  `test_chern_number_refuses_bands_that_touch`.
- Non-finite inputs that gave silent nonsense are refused:
  `add_hop` and `set_dipole` accepted NaN and infinite blocks (a NaN
  hopping gave NaN bands, `linear_chain(t=inf)` an optical conductivity
  of 0.0); `sigma_optical` returned [0.0] for mu = NaN and for a NaN
  photon energy; `carrier_count` returned nan for T = NaN;
  `drude_weight`, `carrier_density` and `berry_dipole` returned nan for
  mu = NaN; `dos` returned [0.0] for eta = inf. The check sits in the
  shared Fermi function, so every function that fills states refuses a
  non-finite mu or T. Tests: `test_non_finite_blocks_are_refused`,
  `test_non_finite_mu_and_temperature_are_refused`,
  `test_berry_dipole_refuses_non_finite_mu`.
- `landauer_conductance`, `landauer_current` and `thermoelectric`: a NaN
  chemical potential failed with NumPy's "zero-size array to reduction
  operation maximum", and `spin=-2` returned G = -2 for an open
  channel. Both are refused with a message. Test:
  `test_landauer_inputs_are_checked`.

### Not included

- A velocity with commuting position operators for overlap models, which
  would make the Hall conductivity of `sigma_tensor` exactly quantized:
  it would change every optical result with overlap and the documented
  identity of the velocity, and no published convention was checked for
  it here. The deviation is documented instead (see Changed).
- The Hall coefficient in `boltzmann_transport`: it needs second
  k-derivatives of the band energies, which are not defined where bands
  touch, and no independent check was prepared for it in this release.
- `symmetry_fold` for direction-dependent quantities (sigma_xx, the
  Drude weight): the group average of the tensor would be exact only
  for operations that are symmetries of the velocity matrix elements,
  and the fold checks the eigenvalues only.
- The gap checks of `chern_number` and of the Z2 functions see only the
  k-points they sample; a gap that closes between them, or for
  `z2_invariant_3d` away from its six planes, is not detected.
- With overlap, the quantum geometry (Loewdin-orthogonalized orbitals)
  and the curvature dipole (atomic frame) use different, both valid,
  conventions; their local curvatures differ, their Chern numbers do
  not. No measurement or exact result was found that singles out one.
- Files written by Wannier90 with `write_ndegen_applied = true` remain
  untested: no such file was at hand, and one made by hand would test
  only the reader against itself.
- Unchanged from earlier releases: maximally localized Wannier
  functions, inelastic or vertex-corrected SCBA, `kpm_sigma` with
  overlap or for the Hall response, and the construction of the
  time-reversal operator in the Z2 functions.

### Checks (tests)

- 293 tests (275 before): new `tests/test_regressions_0160.py` (6),
  `tests/test_wilson_z2_3d.py` (5) and `tests/test_overlap_geometry.py`
  (7); two assertions changed in existing tests (see Changed). Every
  test in `tests/test_regressions_0160.py` except the `dos` equality
  fails on 0.15.0, and so do the overlap tests except the documented
  Hall limit. The new tests take about 7 s on a shared 2-CPU machine.

## 0.15.0 (2026-11-10)

The Z2 index of 2D insulators with time-reversal symmetry and the
hybrid Wannier centers it is built from, Rashba and staggered terms for
the Kane-Mele model, and three bugs fixed: in two of them the order in
which the lattice vectors were listed changed a sign (Chern numbers and
curvature dipoles; the field direction of magnetic supercells), in the
third the eigensolver's arbitrary phase entered `berry_phase` with
`closure`. No public function was removed or renamed; results of valid
calls are unchanged except where a bug is fixed below (left-handed
cells, and `berry_phase` with `closure`).

### Added

- `z2_invariant(model, n_occ, n_k=48, n_lines=11, axis=0,
  frame="lowdin", max_lines=1025, gap_tol=0.3, move_tol=0.3,
  tr_tol=1e-6, gap_min=1e-6)` (new module `hamop.wilson`): the Z2 index
  (C. L. Kane and E. J. Mele, Phys. Rev. Lett. 95, 146802 (2005)) of a
  2D model with time-reversal symmetry, from the flow of the hybrid
  Wannier centers over half the Brillouin zone, counted against the
  middle of the largest gap between them (A. A. Soluyanov and D.
  Vanderbilt, Phys. Rev. B 83, 235401 (2011); R. Yu, X. L. Qi, A.
  Bernevig, Z. Fang and X. Dai, Phys. Rev. B 84, 075119 (2011)). Lines
  are added where the centers move too fast, a check of the kind the
  Z2Pack code uses (D. Gresch et al., Phys. Rev. B 95, 075146 (2017));
  its form and thresholds are this package's own. Refused: fewer or
  more than two lattice vectors, an odd `n_occ` or one that leaves no
  empty band, no Kramers pairs on the
  lines s = 0 and 1/2 or different centers at s and 1 - s (no time
  reversal; two spin copies of a Chern insulator are caught this way),
  a direct gap below `gap_min` at a sampled k-point, and a flow that
  cannot be followed within `max_lines` lines. Works with overlap, in
  both frames, and for a sheet in 3D space. Tests
  (`tests/test_wilson_z2.py`): the Kane-Mele model against half the
  difference of its spin Chern numbers from `chern_number` of its two
  Haldane copies (five values of `lam_v`, both frames and axes); a
  four-band model with inversion symmetry against the parity index of
  L. Fu and C. L. Kane, Phys. Rev. B 76, 045302 (2007), from parity
  eigenvalues at the four time-reversal-invariant momenta (six values of
  M across three gap closings, with and without a spin-mixing term);
  constancy along Rashba paths on which the gap stays above 0.05 eV;
  stacked copies (1 + 1 = 0, two crossings); coarse starting grids,
  overlaps of 0.1 and 0.2, and every refusal.
- `hybrid_wannier_centers(model, n_occ, s=None, n_k=48, axis=0,
  frame="lowdin", gap_min=1e-6)`: the eigenvalues of the Wilson loop
  (each link replaced by its unitary polar factor) as centers in units
  of the lattice vector, for a model with one or two lattice vectors.
  Tests: a band made of one orbital has its center on the orbital
  ((0.3, 0.6) of an oblique cell, 1e-12, atomic frame); the SSH centers
  are 1/4 and 3/4 (1e-9); -2 pi times their sum equals `berry_phase`
  (1e-10, both frames, with overlap); their winding equals
  `chern_number` (1e-9, both Haldane phases, both flux signs, both
  orders of the lattice vectors); a chain in a plane and a sheet in 3D
  (1e-12).
- `kane_mele(..., lam_r=0.0, lam_v=0.0)`: the nearest-neighbor Rashba
  term i lam_r (s x d_ij)_z and the staggered energy +/- lam_v of Eq.
  (1) of Kane and Mele, PRL 95, 146802 (2005), each added only when
  nonzero. Tests: the default builds exactly the 0.14.0 blocks; with
  `lam_v` the model equals two Haldane copies (1e-12) and its smallest
  gap at K, K' is 2 |3 sqrt(3) lam_so - |lam_v|| (1e-12); the Rashba
  blocks equal i lam_r (s x d)_z for the bond directions (1e-15), time
  reversal holds (1e-12), Kramers pairs at the four invariant momenta
  (1e-12), and S_z is not conserved.
- `hamop.berry._states_many(..., gaps=True)` (private) also returns the
  direct gap above the occupied bands; the default call is unchanged.

### Fixed

- `berry_curvature` ran every plaquette loop b1 first and b2 second,
  which is clockwise in Cartesian k-space when the lattice vectors are
  left-handed (det(cell) < 0). Listing the two lattice vectors of the
  same crystal in the other order therefore flipped the sign of the
  fluxes, of `chern_number` (both frames, both solvers), of
  `band_curvatures` and of `berry_dipole`, while `sigma_tensor` and
  `quantum_weight`, which work in Cartesian axes, did not change. The
  Haldane model (t1 = -1, t2 = 0.1, phi = pi/2) with its lattice
  vectors as (a2, a1): before C = -1.000000, now +1.000000, as its
  sigma_xy(0) = +1.000000 e^2/h requires (TKNN). Gapped graphene with
  one strained bond (mass 0.5 eV, bond scale 1.3, mesh 36, mu = 0.9 eV,
  kT = 0.3 eV): `berry_dipole` gave D = (-0.005340, +0.009250) Angstrom
  for (a1, a2) and (+0.005340, -0.009250) for (a2, a1) ("fermi" form:
  (-0.005866, +0.010160) and its negative); now both cells give the
  first. The fluxes are now negated for a left-handed cell; right-handed
  cells, which include every built-in model, give bit-identical results.
  Tests: `test_chern_number_does_not_depend_on_the_order_of_the_lattice_vectors`,
  `test_plaquette_fluxes_of_a_relisted_cell_are_the_same_set`,
  `test_berry_dipole_does_not_depend_on_the_order_of_the_lattice_vectors`.
- `magnetic_supercell` took the Peierls phase counterclockwise in the
  fractional (u, v) coordinates, which is clockwise in the plane for a
  left-handed cell, so the field was reversed. Square lattice, flux 1/3,
  lattice vectors (a2, a1): the phase around a counterclockwise unit
  square was -2 pi/3 (now +2 pi/3, the direction `with_peierls` uses for
  phi > 0), and sigma_xy(0) with mu = -1.3 eV in the lowest gap +1.0000
  e^2/h (now -1.0000, as for (a1, a2)). Right-handed cells are
  bit-identical. Test:
  `test_magnetic_supercell_field_direction_does_not_depend_on_the_cell_order`.
- `berry_phase` with `closure=G` solved for the occupied states at
  k0 + G again instead of building them from those at k0, so the phase
  the eigensolver chose for them entered the result. Haldane model with
  m_ab = 0.2, a loop of 60 points along b1 at s2 = 0: atomic frame,
  before -1.211349 when started at 0 and +1.930244 when started at
  b1/2 (pi apart), now -1.211349 for every start; periodic frame with
  `closure=b1`, before +3.088952, now -0.052641, the value without
  `closure`. The end states are now D^dag s(k0), D = diag(exp(i G.tau)),
  in the atomic frame and s(k0) in the periodic frame. Test:
  `test_berry_phase_closure_does_not_depend_on_the_solver_phase`.

### Changed

- `berry_phase` refuses a `closure` that is not a reciprocal lattice
  vector (the loop would not be closed). Test:
  `test_closure_must_be_a_reciprocal_lattice_vector`.
- Documented, not changed: `berry_phase` returns arg prod det <u_i|u_i+1>,
  which is minus Berry's phase (M. V. Berry, Proc. R. Soc. Lond. A 392,
  45 (1984)), the convention of the plaquette fluxes that sum to 2 pi C.
  Test: `test_berry_phase_sign_convention_spin_half` (exact discrete
  loop to 1e-10, pi (1 - cos theta) to 1e-4). The fluxes of
  `berry_curvature` lie in [-pi, pi] (a left-handed cell negates them).
- CI: the test workflow runs on `ubuntu-24.04` instead of
  `ubuntu-latest`, which no longer provides Python 3.9.
- The tutorials quote "hamop 0.15.0" (their output is unchanged).

## 0.14.0 (2026-10-18)

Bulk thermoelectric transport, models periodic in fewer directions
than their space (ribbons, which crashed before), three bugs fixed in
the k-grid folding and the band filling, the topology and geometry
loops made many times faster, and a third tutorial. No public function was removed or
renamed; results of valid calls are unchanged except where a bug is
fixed below (and by floating-point rounding, about 1e-12 relative or
less, where the topology sums are now taken as array operations).

### Added

- `boltzmann_transport(model, mu, T, mesh=None, kpts=None, weights=None,
  tau=1e-14, spin=2, ...)` (new module `hamop.boltzmann`): the
  conductivity tensor, the Seebeck tensor, the electronic thermal
  conductivity at zero current and the Lorenz ratio in the
  relaxation-time approximation of the Boltzmann equation, in SI units
  (G. K. H. Madsen and D. J. Singh, Comput. Phys. Commun. 175, 67
  (2006), Eqs. 9 to 18), for one chemical potential or an array of them
  from one diagonalization. `tau` is a constant (seconds) or a function
  of the state energy. Band velocities are the Kubo velocity matrix
  elements (overlap included); at degenerate k-points the sum runs over
  the degenerate pairs, as in `drude_weight`. Refused: finite models,
  `T <= 0`, a relaxation time that is not positive and finite, a `mu`
  with no state within 60 kT, a `mu` at which nothing conducts, and a
  mesh on which one state carries more than 5 % of the conductivity.
  Tests: the chain against an adaptive quadrature of its closed-form
  dispersion (1e-9; measured 1e-13) for constant and energy-dependent
  `tau`; graphene at +/-0.3 eV, 300 K, against the Dirac-cone closed
  forms of sigma, S, the Lorenz ratio and S for `tau ~ |E|` (1 %;
  measured below 2.5e-3); sigma against the Drude weight times
  `tau / (pi hbar)` (1e-10); rotation of an anisotropic crystal (1e-9);
  scaling with a constant `tau` (1e-12).
- `hamop.model.H_PLANCK = 6.62607015e-34` J s, exact in the SI (CODATA
  2018), and `HBAR_EVS` derived from it and `E_CHARGE`; the tests check
  them against `scipy.constants`.
- Periodic models with fewer lattice vectors than Cartesian dimensions
  (a ribbon, a chain in a plane): `cell` of shape (p, dim) with p < dim.
  The k-points stay Cartesian; `monkhorst_pack` places them in the span
  of the lattice vectors; `cell_volume` is the length or area of the
  cell. New property `TightBindingModel.reciprocal_vectors`. Tests: a
  chain at 30 degrees in a plane against `linear_chain` (DOS, chemical
  potential, carrier density to 1e-12; Drude weight and Boltzmann
  conductivity projected by cos^2 and sin^2); the SSH chain in a plane
  (Zak phase, 1e-12); a square-lattice strip against its closed-form
  bands and against the same strip in a 2D cell with vacuum (DOS,
  optics, Boltzmann, 1e-12).
- `MANIFEST.in`: the source distribution now contains `examples/`,
  `CHANGELOG.md`, `CITATION.cff` and `CONTRIBUTING.md`, so
  `tests/test_tutorials.py` runs from the unpacked sdist (before it was
  skipped there).

### Fixed

- `symmetry_fold` iterated `ops` twice; given a generator, the first
  loop used it up and the spectral check saw no operation, so a
  non-symmetry was folded silently. Graphene with one bond of -3.2 eV
  (the others -2.7 eV) and the three-fold rotation, mesh 12, DOS with
  eta = 0.1 eV at -3, 1 and 2.5 eV: before 0.2636, 0.0492, 0.2212 (full
  grid 0.2393, 0.0657, 0.2078); now ValueError, as for a list. Test:
  `test_symmetry_fold_checks_operations_given_as_a_generator`.
- `symmetry_fold` mapped grid indices (idx g) instead of grid points
  ((idx / mesh) g), which differ when the mesh is uneven, so an
  operation that moves points off the grid was not detected and the
  orbits were wrong. Square lattice with second neighbors, mesh (8, 4),
  its 8 operations, DOS with eta = 0.2 eV at 0.5 and 2 eV: before 0.0422
  and 0.1310 (full grid 0.0729 and 0.2574); graphene on (6, 3) at 0.5
  eV: before 0.0000 (full grid 0.0737). Now refused; the axis mirrors,
  which fit the (8, 4) and (6, 3) meshes, reproduce the full grid to
  1e-12. For even meshes the result is exactly the same as before.
  Test: `test_symmetry_fold_with_an_uneven_mesh`.
- `fermi_level`, `band_edges`, `carrier_density` and
  `chemical_potential_from_density` raised NumPy's "inhomogeneous
  shape" ValueError (NumPy >= 1.24; an object array that failed later
  with older NumPy) for a model whose overlap matrix drops a state at
  some k-points only, while `dos`, `carrier_count` and `sigma_optical`
  handled it. For the test model (two orbitals, S singular at k = 0,
  mesh 24) `fermi_level(model, 0.5)` now returns -0.16244 eV, the root
  of `carrier_count` to 1e-9, and `band_edges` the extremes of a
  k-point-by-k-point loop. `bands` refuses such a model with an
  explanation (it must return an (nk, nbands) array). Test:
  `test_band_count_that_changes_with_k`.
- A cell with fewer lattice vectors than dimensions was accepted by
  `TightBindingModel`, but `monkhorst_pack`, `cell_volume` and every
  function given `mesh=` raised LinAlgError ("Last 2 dimensions of the
  array must be square"); it is now supported (see Added). Test:
  `test_chain_in_a_plane_equals_the_one_dimensional_chain`.

### Changed

- `TightBindingModel` refuses lattice vectors that are not finite,
  linearly dependent, or more numerous than the Cartesian dimensions
  (before: LinAlgError or "Singular matrix" at the first k-grid). Test:
  `test_cells_that_are_not_lattices_are_refused`.
- `symmetry_fold` checks the mesh (one positive count per lattice
  vector); `symmetry_fold` and `find_point_group` refuse a cell with
  fewer lattice vectors than dimensions; `berry_curvature` refuses a
  mesh below 1 (before: an empty array and a Chern number of 0).
- `tests/test_tutorials.py` reads the quoted output for any version
  number, and the two existing tutorials quote "hamop 0.14.0" (their
  output is unchanged).
- Type hints on the new functions.

### Performance

- `berry_curvature` (and with it `chern_number`, `band_curvatures` and
  `berry_dipole`), the plaquette-center loops of `band_curvatures` and
  `berry_dipole(method="fermi")`, and `quantum_weight` assemble and
  diagonalize all k-points at once (new private helpers
  `hamop.berry._bloch_periodic_many`, `_states_many`, `_links_many`,
  `hamop.geometry._qgt_many`). The sparse solver keeps the
  point-by-point loop. Measured speedups (one thread, median of 3 or 5
  runs, the lower of two measurements of each on a shared 2-CPU
  machine): `chern_number` for the Haldane model on a 48 x 48 mesh
  98x (3.24 s to 0.033 s); with overlap in the atomic frame, mesh 24,
  20x (5.64 s to 0.28 s); `berry_dipole` on a 48 x 48 mesh 140x
  (`method="grad"`, 4.90 s to 0.035 s) and 160x (`method="fermi"`,
  12.9 s to 0.079 s); `quantum_weight` for the Haldane model on an
  18 x 18 mesh 120x (3.73 s to 0.031 s). Equality is checked in
  `tests/test_batched_topology.py` against the 0.13.0 loops, kept there
  as the reference: plaquette fluxes to 1e-10 for six models in both
  frames (measured below 1e-14), energies to 1e-12, the curvature dipole
  to 1e-10 relative, the quantum-weight tensor to 1e-9 relative (finite
  differences amplify rounding; measured 1e-12).
- `symmetry_fold` and `monkhorst_pack(time_reversal=True)` fold the grid
  with integer array operations instead of a Python loop over the
  points: `symmetry_fold` for graphene with its 12 operations on a
  60 x 60 mesh 10x (1.68 s to 0.16 s), with time reversal on a
  120 x 120 mesh 36x (12.1 s to 0.34 s); the time-reversal fold of
  `monkhorst_pack` on a 300 x 300 mesh 17x (0.64 s to 0.037 s). The
  points, their order and the weights are integer logic and the same
  divisions; the tests compare them with the 0.13.0 loops, the weights
  exactly and the Cartesian k-points to 1e-13 (they pass through a
  matrix product) (`test_vectorized_grid_folds_equal_the_old_loops`).
- `boltzmann_transport` sums its three moments for each chemical
  potential with one matrix product over the states.

### Tutorials

- `examples/tutorial_thermopower_scattering.py`: six gate densities of
  graphene, each with a Hall density and a Seebeck coefficient at
  300 K; the densities become chemical potentials with intervals, and a
  weighted least-squares fit of `tau ~ |E|^p` to the thermopower gives
  p = 1.00 +/- 0.02 (chi-squared 5.8 for 5 dof), while a constant `tau`
  is ruled out (chi-squared 2779). About 8 s of CPU time. The output is
  quoted in the script and the README and checked by
  `tests/test_tutorials.py`.

### Tests

- 253 tests (222 before): new `tests/test_boltzmann.py` (8),
  `tests/test_regressions_0140.py` (8), `tests/test_batched_topology.py`
  (14 including parametrized cases), and one more case in
  `tests/test_tutorials.py`. The new tests take about 40 s on a shared
  2-CPU machine, 24 s of it the new tutorial script (about 8 s of CPU
  time).

## 0.13.0 (2026-10-17)

Two tools for a lab's own data, two bugs fixed, the k-point loops made
many times faster, and two tutorials. No public function was removed or
renamed; results of valid calls are unchanged except where a bug is
fixed below (and by floating-point rounding, at most 1e-12 relative,
where sums are now taken in a different order).

### Added

- `carrier_density(model, mu, n_neutral, ...)` and
  `chemical_potential_from_density(model, density, n_neutral,
  density_err=None, ...)` (new module `hamop.carriers`): the net carrier
  density per cm^dim at a chemical potential, counted from a stated
  neutral filling, and the inverse, with the interval that the
  density's error maps to (solved exactly at density -/+ error),
  `dn/dmu` and the quantum capacitance `e^2 dn/dmu` in F/cm^dim.
  Refused: finite models, densities the bands cannot hold, `T <= 0` in
  the inverse, and a k-mesh too coarse for the temperature (one state
  carrying more than 5 % of `dn/dmu`). Tests: the chain against the
  exact integral of its density of states by adaptive quadrature
  (1e-9, five chemical potentials); graphene against its closed-form
  dispersion summed on the same grid (1e-10) and electron-hole symmetry
  (1e-10); the inverse (mu to 1e-9; interval ends reproduce the density
  -/+ error to 1e-6 of the error); `dn/dmu` against a finite difference
  (1e-6) and the chain's closed form (1e-3); graphene at 0.2 and 0.4 eV
  against the Dirac-cone density (quadrature at 300 K) and the
  Dirac-cone quantum capacitance `2 e^2 mu / (pi (hbar v_F)^2)` (graphene's
  quantum capacitance was measured by J. Xia, F. Chen, J. Li and N. Tao,
  Nature Nanotechnology 4, 505 (2009)), within 1 % (the
  lattice deviates from the cone by 0.1 % and 0.4 %).
- `hamop.model.E_CHARGE = 1.602176634e-19` C, exact in the SI (CODATA
  2018); the test suite checks it against `scipy.constants.e`.
- `compare_models(build_simple, theta0_simple, build_extended,
  theta0_extended, kpts, energies, ..., embed=None)` (module
  `hamop.lab`): fits nested models to the same band energies and tests
  whether the extra parameters are needed, by the likelihood-ratio
  test (Delta chi-squared against chi-squared(Delta p); S. S. Wilks,
  Ann. Math. Statist. 9, 60 (1938)) with measurement errors, or by the
  F test of linear regression without them. `embed` verifies the
  nesting and starts the extended fit from the simple one. Refused:
  no extra parameters, no degrees of freedom, an `embed` that does not
  reproduce the simple model, and an extended fit that ends worse.
  Tests: both statistics against least-squares closed forms computed
  with `numpy.linalg.lstsq` (1e-6) and the p-values against the
  chi-squared and F tails (1e-6); 60 seeded experiments under the
  simple model (mean statistic 1.25, within 0.45 of 1; p < 0.1 in 11 of
  60, allowed 1 to 13); power against a real `t2 = 0.1 eV`
  (p < 1e-10).
- `drude_weight(..., degen_tol=1e-9)`: the energy window (eV) within
  which two states count as degenerate (see Fixed).

### Fixed

- `drude_weight` summed |M_nn|^2 over the diagonal only. At a k-point
  where two bands are degenerate that diagonal depends on the
  eigenvectors the solver happens to return inside the degenerate
  pair. Graphene (t = -2.7 eV, a = 2.46 Angstrom, mu = 0, 300 K): with
  only the Dirac point K as k-point, D was 3068.84 along x and 0.0
  along y (the eigenvector-free value is 3068.84 for both); on a
  30 x 30 mesh through K and K', D_xx = 3.5382 and D_yy = 3.2815, 7 %
  apart where the hexagonal symmetry makes them equal. The sum now runs
  over all pairs with |e_n - e_m| <= `degen_tol`, the zero-frequency
  limit (f_n - f_m)/(e_m - e_n) -> -df/de of the Kubo formula, which is
  basis independent: 3068.84 in both directions, and D_xx = D_yy =
  6.8196 on the mesh. Without degeneracies the result is unchanged
  (1e-12). Tests:
  `test_drude_weight_at_a_degenerate_k_point_is_basis_independent`,
  `test_drude_weight_away_from_degeneracies_is_unchanged`.
- `principal_layers` assigned sites to layers with
  floor((x - x0) / width), which falls one layer short when the
  division lands just below an integer (15 * 1.42 / 1.42 =
  14.999999999999998). A 40-site chain of spacing 1.42 Angstrom cut
  with width 1.42: before ValueError ("layers 14 and 16 couple"), now
  40 one-site layers and the impurity chain's closed-form transmission
  to 1e-5; with width 2.84: before layers of 3 and 1 sites, now twenty
  of 2. Positions within 1e-9 layer widths below a boundary count on
  it. Test: `test_principal_layers_with_a_non_integer_spacing`.

### Changed

- `kpm_dos` and `kpm_sigma` check their Chebyshev moments against the
  bound |mu_m| <= mu_0 that holds when the spectrum lies inside the
  energy window (a factor 10 is allowed for the stochastic trace and
  the nonorthogonal recurrence) and refuse `bounds` that cut the
  spectrum. Before: a 200-site chain with bounds (-1.9, 1.9) gave a DOS
  of -4.7e7 at E = -1 eV, and with (-1, 1) 5e52. Test:
  `test_kpm_refuses_bounds_that_cut_the_spectrum`.
- `principal_layers` refuses a layer width that is not a finite
  positive length (before: division by zero).
- Documentation: `sigma_tensor` and `monkhorst_pack` now state that a
  grid folded by time reversal is not valid for the Hall component
  (a != b). The fold keeps one of k and -k, whose Hall integrands are
  complex conjugates, so their imaginary parts double instead of
  cancelling: gapped graphene (`haldane(t2=0.0, m_ab=0.3)`, mesh 30)
  gives sigma_xy(0) = -0.912 on the folded grid and 0 on the full grid.
  This is a documentation change; a grid passed as `kpts` cannot be
  recognized as folded.
- Type hints on the new and changed functions.

### Performance

- New private helpers `TightBindingModel._bloch_many` and
  `hamop.eigsolve._eig_chunks` assemble and diagonalize H(k), S(k) and
  their k-derivatives for blocks of k-points with NumPy array
  operations; where canonical orthogonalization drops overlap
  directions the block falls back to `gen_eigh` one k-point at a time.
  `bands`, `dos`, `fermi_level`, `band_edges`, `carrier_count`,
  `sigma_optical`, `sigma_tensor` and `drude_weight` use them. Measured
  speedups (one thread, median of 5 runs, lower of two runs on a
  shared 2-CPU machine): `sigma_optical` graphene mesh 120, two photon
  energies, 140x (19.5 s to 0.14 s); `sigma_tensor` Haldane mesh 48,
  270x; `dos` graphene mesh 100 at 200 energies, 26x; `bands` graphene
  at 2000 k-points, 100x; `fermi_level` Kane-Mele mesh 60, 73x;
  `carrier_count` graphene mesh 100, 110x; `drude_weight` overlap chain
  mesh 800, 470x; `fit_bands` on README example 6, 2.5x. Equality is
  checked in `tests/test_batched_kpoints.py` against the 0.12.1
  per-k-point loops, kept there verbatim as the reference, to 1e-12
  relative for six models (orthogonal, overlap, complex Haldane,
  spinful, dipole blocks, and an overcomplete basis that exercises the
  fallback); measured differences are 1e-14 or below.
- `kpm_dos` evaluates its Chebyshev recurrence in place with the same
  operations in the same order, and takes the exact trace as a trace:
  2.5x faster for a 1000-site chain (19.3 s to 7.7 s; the
  nonorthogonal case is dominated by the sparse solves and unchanged).
  Same moments to 1e-15 (exact trace) and bit for bit (stochastic
  trace); test `test_kpm_dos_in_place_recurrence_equals_the_old_one`.
- The full test suite runs in about 110 to 150 s instead of 376 s on
  the same machine, with 32 more tests.

### Tutorials

- `examples/tutorial_gated_graphene.py`: Hall readings of gated
  graphene, averaged, turned into mu with an error interval and the
  quantum capacitance, then into the optical conductivity and the
  transmittance across the Pauli-blocking edge at 2 mu (about 3 s).
- `examples/tutorial_band_fit_model_check.py`: a band fit that fails
  its p-value, `compare_models` showing that a second-neighbor hopping
  is needed, the extended fit, and error bars of unmeasured quantities
  from both models (about 2 s).
- Both outputs are quoted in the scripts and in the README;
  `tests/test_tutorials.py` runs the scripts and checks every printed
  number to the last digit.

### Tests

- 222 tests (190 before): new `tests/test_regressions_0130.py` (4),
  `tests/test_batched_kpoints.py` (12 including parametrized cases),
  `tests/test_carriers.py` (10), `tests/test_compare_models.py` (3) and
  `tests/test_tutorials.py` (3). The new tests take about 35 s in all.

## 0.12.1 (2026-10-10)

Citation correction and packaging.

### Fixed (documentation)

- `sparse.py` (`kpm_sigma` and the module docstring): the double
  Chebyshev expansion and the finite-temperature optical conductivity
  were credited to Sec. V of Weisse et al., Rev. Mod. Phys. 78, 275
  (2006). That section compares the method with other numerical
  approaches; the expansion is in Sec. II.E and the conductivity in
  Sec. III.D, which are now cited.
- Packaging: the license is now given as the SPDX expression
  `license = "Apache-2.0"` with `license-files = ["LICENSE"]`, and the
  old license table and license classifier are gone. Building no longer
  prints setuptools' deprecation warnings (their support ends on
  2027-02-18). Building from source now needs setuptools 77 or newer;
  installing the package is unchanged.

## 0.12.0 (2026-10-10)

Two tools for a lab's own measurements, three bugs fixed, and input
checks and type hints across the public functions. No public function
was removed or renamed, and results of valid calls are unchanged.

### Added

- `propagate_uncertainty(fit, quantity, method="linear")` (module
  `hamop.lab`): the error bar and covariance of any quantity computed
  from the parameters of a `BandFit` (a band energy at an unmeasured k,
  a band width, a gap). "linear" is first-order propagation through
  `fit.cov` along its principal axes; it is refused when the quantity
  deviates from its linear prediction one standard deviation out by
  more than `nonlinearity_tol` (default 0.1) times the propagated
  error bar. "monte_carlo" samples N(theta, cov) with a seeded
  generator and also reports the 15.87/84.13 percentiles. Tests: the
  closed form g^T C g for band energies of the chain (1e-6 relative),
  200 seeded simulated experiments (band-width scatter within 15 % of
  the propagated error bar), Monte Carlo against linear (5 %), and the
  chi-squared closed form for a zero-slope quantity.
- `BandFit.p_value` (a property; the dataclass fields are unchanged):
  the chi-squared tail probability of the fit, None without
  measurement errors. Tested against the closed-form tail for 2 and 10
  degrees of freedom (1e-12) and for uniformity over simulated
  correct-model fits.
- `sheet_optics(sigma, n_in, n_out)` and
  `sheet_conductivity_from_transmittance(T_rel, n_in, n_out,
  T_rel_err, sigma_imag)`: normal-incidence transmittance, reflectance
  and absorptance of a 2D sheet between two transparent media, from
  the sheet conductivity in units of e^2/(4 hbar), and the inverse with
  an error bar. They use Z0 e^2/(4 hbar) = pi alpha exactly. Tests: an
  independent thin-film (Airy) calculation in the limit of zero
  thickness (1e-6), T + R + A = 1, the absorption of about pi alpha =
  2.3 % of free-standing graphene reported by R. R. Nair et al.,
  Science 320, 1308 (2008), and a seeded Monte Carlo of the inverse's
  error bar (3 %).
- `hamop.model.ALPHA`, the fine-structure constant 7.2973525693e-3
  (CODATA 2018: E. Tiesinga, P. J. Mohr, D. B. Newell and B. N. Taylor,
  Rev. Mod. Phys. 93, 025010 (2021)); the test suite checks it against
  `scipy.constants.fine_structure` to 1e-8. The same reference is now
  given for the Boltzmann constant.
- README examples 11 and 12.

### Fixed

- `TightBindingModel.monkhorst_pack(time_reversal=True)` checked only
  the H and S blocks for being real. A complex dipole block
  (`set_dipole`) keeps the bands even in k but not the optical matrix
  elements, so the k <-> -k fold gave a wrong optical conductivity.
  For the test model (one site, two orbitals, dipole element 0.3i Angstrom,
  40 k-points, mu = 0.5 eV, eta = 0.1 eV), sigma_optical at
  1, 2, 3 eV was 1.9489, 2.6526, 1.3849 with the folded grid against
  2.0963, 3.0159, 1.5778 on the full grid (7 %, 12 % and 12 % low).
  Now: ValueError, pointing to `symmetry_fold(..., time_reversal=True)`
  for eigenvalue-only quantities. Real dipole blocks fold exactly as
  before. Test: `test_time_reversal_fold_refuses_complex_dipole_blocks`.
- `add_hop` and `set_dipole` accepted negative site indices. The shape
  check used `norb[-1]`, but the block was assembled at the orbital
  offset `offsets[-1] = nao`, outside H, so it vanished without an
  error. Two-site molecule with `add_hop(0, -1, (0,), [[-1.0]])`:
  levels before (0, 0), correct (-1, +1); now ValueError. Out-of-range
  indices also raise ValueError now (before: IndexError). Test:
  `test_negative_site_indices_are_refused`.
- `save_wannier90_hr` wrote the comment verbatim as the header. With
  `comment=""` the file began with a blank line, and a comment with a
  line break gave two header lines; `load_wannier90_hr` skips blank
  lines, so it could not read either file back (before: ValueError
  "non-integer degeneracy entry" and "lines 2 and 3 must carry
  num_wann and nrpts"; now the round trip is exact to the written
  precision). Line breaks are collapsed to spaces and an empty comment
  is written as "written by hamop". Test:
  `test_hr_dat_round_trip_with_an_empty_or_multiline_comment`.

### Changed

- Input checks with messages that name the problem, where the old code
  failed later with an unrelated error or returned a meaningless
  number: lattice images with the wrong number of components (before:
  a matmul error at the first `bloch` call), `norb < 1`, positions and
  lattice vectors of different Cartesian dimension, a `mesh` of the
  wrong length, `eta <= 0` in `dos` and `sigma_optical` (before: a
  negative or NaN DOS and conductivity) and `eta < 0` in
  `sigma_tensor`, `gamma < 0` in `buttiker_transmission` and
  `multiprobe_transmission`, `W2 < 0` or `mixing` outside (0, 1] in
  `scba_transmission`, `window <= 0` in the Landauer functions,
  `n_occ` outside [1, nao] in the Berry functions, fewer than two
  vertices in `k_path`, and R-vectors with more than three components
  in `save_wannier90_hr` (now checked before the file is opened).
  Test: `test_input_checks_added_in_0120`.
- `sigma_optical` accepts a scalar photon energy (before: TypeError)
  and checks `lineshape` before the k-loop.
- Type hints on the public functions and methods.
- Docstrings corrected where they contradicted the code: `chern_marker`
  returns one value per orbital, not per site; `lowest_bands` with
  `sigma` returns the eigenvalues closest to sigma, the lowest ones
  only when sigma lies at or below the bottom of the spectrum; the
  `hamop.kubo` module docstring now mentions the dipole blocks.
- 190 tests (171 before): new `tests/test_regressions_0120.py` (4),
  `tests/test_sheet_optics.py` (10 including parametrized cases), and
  5 new tests in `tests/test_lab.py`.

## v0.11.0 - 2026-09-30

Finite-temperature transport, a one-file Wannier90 import, and three
silent wrong answers turned into errors or correct numbers.

### Added

- `landauer_conductance`, `landauer_current`, `thermoelectric` (new
  module `hamop.landauer`): conductance (units of e^2/h), current at a
  finite bias (units of e^2/h times 1 V), Seebeck coefficient (V/K),
  electronic heat conductance at zero current ((e^2/h) V^2/K) and
  Lorenz ratio (V^2/K^2) from a transmission T(E) sampled on an
  energy grid, by trapezoid sums of the Landauer integrals (Datta,
  Electronic Transport in Mesoscopic Systems (1995), ch. 2; Sivan and
  Imry, Phys. Rev. B 33, 551 (1986)). The grid is checked: it must
  reach 30 kT beyond every chemical potential and have steps of at
  most kT there. No constant beyond the Boltzmann constant is used.
- `load_wannier90_tb`, `from_wannier90_tb`: read the Wannier90
  `seedname_tb.dat` file (lattice vectors, H(R) and position matrix
  elements; layout from the Wannier90 user guide and the writer
  `hamiltonian_write_tb`). The model takes the cell and the orbital
  centers (diagonal position elements at R = 0) from the file; both
  H(R) and r(R) are divided by the degeneracy of R. The off-diagonal
  position elements are returned by the loader but not used (the
  package's optics use the site-diagonal position operator).
  Trailing lattice directions without hopping are dropped (a 2D
  material from a 3D code imports as 2D), and a cell that cannot be
  cut that way without changing its geometry is refused.
- `hamop.model.fermi_dirac` and `hamop.model.check_kgrid`: the one
  Fermi function and the one k-weight check that the spectrum, Kubo
  and KPM modules now share.

### Fixed

- `sancho_rubio` could return a wrong surface Green function without
  warning. (1) It returned the last iterate when the decimation had
  not converged after `maxiter` steps, which always happens at
  `eta = 0` inside a lead band. (2) When E equals an eigenvalue of the
  lead layer (E = 0 for a chain with zero on-site energy) the first
  decimation steps divide by a number of size eta; with a small eta
  the decimation loses up to log10(1/eta) digits and can pass its own
  convergence test at a wrong answer. Every result is now checked
  against the lead's Dyson equation g = (A - a g b)^-1 (relative
  residual <= `check_tol` = 1e-10, new keyword) and for retardedness
  (i (g - g^dag) has no negative eigenvalues); a decimation that fails
  is recomputed from the lead's decaying modes (generalized
  eigenproblem of b + A lam + a lam^2 = 0, mode-matching form of Lee
  and Joannopoulos, Phys. Rev. B 23, 4988 and 4997 (1981)), which
  must pass the same checks. If neither route passes, RuntimeError is
  raised.
- At `T = 0` a level exactly at `mu` gave (e - mu)/(kB T) = 0/0 = NaN
  in `sigma_optical`, `sigma_tensor` and `carrier_count`, with
  divide-by-zero warnings at every `T = 0` call; `fermi_level` and
  `kpm_sigma` used the same expression. `T = 0` is now the exact step, with occupation 1/2 at `mu`.
- Explicit k-point weights were used unchecked: a weight list shorter
  than the k-point list was truncated by `zip`, and weights not
  summing to 1 rescaled every result. `dos`, `fermi_level`,
  `band_edges`, `sigma_optical`, `sigma_tensor`, `drude_weight` and
  `carrier_count` now refuse wrong-length, negative, non-finite or
  unnormalized (|sum - 1| > 1e-6, loose enough for single-precision
  weights) weights. `band_edges` ignores weights, so it does not
  check them.

### Behavior changes

- `sancho_rubio(0.5, *chain_lead_blocks(t=-1.0), eta=0.0)`: before
  0.9236 + 0i (exact: 0.25 - 0.9682i), and
  `transmission([0.5], ..., eta=0.0)` gave 0.0 inside the band; now
  RuntimeError.
- Chain lead at the band center E = 0: with `eta = 1e-8` the surface
  Green function was -6.7e7 i, now -0.999999995 i (closed form at the
  same complex energy: -(1 - eta/2) i); with the default `eta = 1e-6`
  it was -0.99996589 i, now -0.99999950 i. The impurity chain of
  README example 4 (eps = 0.8): T(0) at `eta = 1e-8` was 1.4e-15 and
  T(8.9e-16) was 0.9745, both now 0.86206894 (eta -> 0 limit
  0.86206897); at `eta = 1e-6` T(0) was 0.86207437, now 0.86206638.
  Where the decimation passes the Dyson check (every other energy in
  the test suite) results are unchanged.
- Two-level atom with a level at `mu`, `T = 0` (the test model):
  `carrier_count` before NaN, now 1.0; `sigma_optical` at 1.0 eV
  before NaN, now 49.13 (equal to the `T = 1 K` value to 1e-12).
  At `T = 0` with no level exactly at `mu`, occupations change from
  1/(1 + e^60) (about 9e-27) to exactly 0 or 1; nothing else changes
  at `T > 0` (the same formula is used).
- `dos(linear_chain(), [2.0], kpts=k, weights=w[:3])` with the
  10-point grid: before 0.0 (correct value 0.798), now ValueError;
  with `weights=2*w`: before 1.596, now ValueError.

### Tests

- New `tests/test_landauer.py` (6 tests), `tests/test_wannier_tb.py`
  (3 tests) and `tests/test_regressions_0110.py` (9 tests; each fix is
  pinned by a check that fails on 0.10.1). 171 tests in total (153
  before).

## v0.10.1 - 2026-09-22

Bug fixes, a rewritten README, and CI coverage of every supported
Python version.

### Fixed

- Overlap models: an on-site block added without its own `S_block`
  added another identity to the on-site overlap each time. Adding an
  on-site energy or a Zeeman term in a second `add_hop` call (for
  example after `with_spin`) therefore changed S and gave wrong bands.
  Each site's on-site overlap is now the identity unless an on-site
  `S_block` is given for it (`TightBindingModel` and the
  periodic-gauge assembly used by the Berry functions).
- NEGF with overlap: the reverse coupling block of z S - H was built as
  the conjugate transpose of z S - H, i.e. with conj(z). It is now
  z S^dag - H^dag in `sancho_rubio`, the lead self-energies,
  `transmission`, `transmission_direct`, `transmission_sparse`,
  `buttiker_transmission`, `scba_transmission`,
  `multiprobe_transmission`, `device_greens` and `device_ldos`. The
  error was of order eta * S (negligible at the default eta = 1e-6,
  visible at the finite eta used for local DOS). Orthogonal models
  are unaffected.
- `device_ldos` ignored the inter-layer overlap blocks (`coup_S`) in
  its Mulliken LDOS; they are now included.
- `with_spin` dropped intra-atomic dipole blocks; they are now copied
  as kron(X, identity) per direction.
- `carrier_count` on a periodic model without `mesh` or `kpts`
  silently summed k = 0 only; it now refuses, like `dos` and
  `sigma_optical`.
- `drude_weight` returned NaN at T = 0 and a negative weight at
  T < 0; it now refuses T <= 0. `sigma_optical`, `sigma_tensor`,
  `carrier_count`, `fermi_level` and `kpm_sigma` now refuse T < 0.
- Stale text: the `with_peierls` error message and module docstring
  said magnetic unit cells were not implemented (they are:
  `magnetic_supercell`); the `set_dipole` docstring said overlap was
  refused in the optics (it is supported); the `bond_currents`
  docstring said overlap was "refused" (the function simply takes no
  overlap arguments).

### Tests

- New `tests/test_regressions.py` with six tests, each failing on
  0.10.0: `test_onsite_blocks_in_two_calls_do_not_double_the_overlap`,
  `test_with_spin_keeps_the_dipole_blocks`,
  `test_device_ldos_uses_the_inter_layer_overlap`,
  `test_carrier_count_refuses_a_periodic_model_without_a_grid`,
  `test_temperatures_the_fermi_factors_cannot_use_are_refused`,
  `test_negf_with_overlap_builds_z_s_minus_h_at_finite_eta`.
  153 tests in total (147 before).
- CI now runs Python 3.10 as well (3.9 to 3.14), plus an
  `oldest-dependencies` job with NumPy 1.22.0 and SciPy 1.8.0 on
  Python 3.10.

### Changed

- README rewritten for non-specialists: a word guide, eight examples
  with their exact output (checked by running them), every public
  name, the refusals, and the checks with the tolerances the tests
  actually use.

### Corrections to earlier notes

- The 0.10.0 README said "147 tests across Python 3.9 through 3.13";
  CI then ran 3.9 and 3.11-3.14 (not 3.10). Its Status section still
  said "v0.8.0" and "136 tests".
- Earlier text called several checks "exact" or "machine precision"
  where the tests use tolerances: the Wannier90 save/load round trip
  is checked to 1e-9 per block (the file stores 10 decimals), not
  exactly (0.7.0); the imported model's optical conductivity to 1e-10
  (0.7.0); the chain fit covariance to 1e-6 relative, not "exactly"
  (0.9.0); the C6-folded chemical potential to 1e-9, not 1e-12, and
  the time-reversal-folded Drude weight to 1e-10, not 1e-12.
- 0.7.0 said "every refusal fires on a deliberately corrupted file";
  the tests cover four kinds of corrupted file and a mismatched cell.
- 0.8.0 said the along-bond dipole component "cancels to 1e-8"; the
  test checks it below 1e-8 times the perpendicular component.
- 0.6.0 said nonorthogonal bases are "refused" by `bond_currents`; no
  error is raised, the function has no overlap arguments.

## v0.10.0 - 2026-09-18

Quantum geometry, and a future-proofing pass.

- `geometry.quantum_geometric_tensor` / `quantum_metric` /
  `quantum_weight`: the gauge-invariant quantum geometric tensor of
  the occupied subspace via projector finite differences -- metric,
  Berry curvature (in the package's own plaquette sign convention,
  fixed by an independent-path identity), and the integrated
  quantum-weight tensor with the bound tr K >= |Chern| (Provost &
  Vallee (1980); Peotta & Torma, Nat. Commun. 6, 8944 (2015);
  Onishi & Fu, PRX 14, 011052 (2024)).
- CI now also runs on Python 3.14.
- Anchors: three independent code paths agree (projector QGT,
  two-band Bloch-sphere closed forms, plaquette Chern number); the
  exact Gram-matrix chain tr g >= 2 sqrt(det g) >= |Omega| asserted
  pointwise; the integrated bound in both Haldane phases; metric
  symmetry and positive semidefiniteness; refusals at band
  crossings and for overlap models.

## v0.9.0 - 2026-09-17

Lab adaptability: fit the model to measured bands, and plan the
measurement first.

- `lab.fit_bands`: weighted least-squares fit of any user
  parameterization (a builder theta -> `TightBindingModel`) to
  measured band energies at known k-points, with the standard
  (J^T W J)^-1 covariance, chi-squared when measurement errors are
  supplied, and refusals of non-identifiable designs (scale-invariant
  rank test, so mixed units cannot fake a degeneracy).
- `lab.band_information`: the same matrix before any data exist --
  predicted error bars and an identifiability verdict for a planned
  (k-point, band) set.
- `lab.design_kpoints`: greedy D-optimal choice of the most
  informative k-points (Pukelsheim, Optimal Design of Experiments,
  SIAM (2006)).
- Anchors: on the linear chain the model is linear in (t, e0), so the
  reported covariance equals the textbook closed form
  sigma^2 (X^T X)^-1 with X = [2 cos(ka), 1], exactly; noiseless fits
  recover the truth; 300 seeded Monte-Carlo experiments match the
  reported error bars; a same-cos(ka) design is exactly rank-one and
  refused by planner and fit alike; the greedy design never loses to
  a random subset.

## v0.8.0 - 2026-09-13

Physics upgrade: the Berry curvature dipole -- the band-geometric
generator of the nonlinear Hall effect in time-reversal-symmetric
crystals (Sodemann and Fu, Phys. Rev. Lett. 115, 216806 (2015)).

- `berry_dipole`: D_alpha = sum_n int d^2k/(2 pi)^2 f_n dOmega_n/dk_alpha
  by two genuinely independent routes -- method="grad" (central
  differences of the band-resolved plaquette-flux field, works at
  kT = 0) and method="fermi" (the Fermi-surface form with the
  analytic Fermi-window derivative and Hellmann-Feynman velocities)
  -- with per-band contributions reported. Units: Angstrom (2D).
  Turning D into a nonlinear Hall voltage needs a scattering time
  and device geometry that are deliberately not guessed.
- `band_curvatures`: per-band lattice curvature density and energies
  on the mesh, via exact abelian differences of the tested
  Fukui-Hatsugai-Suzuki fluxes; the complete band set sums to zero
  identically, asserted.
- `fermi_occupation`: the occupation factor, exact step at kT = 0.
- Anchors, symmetry doing the verifying: inversion symmetry
  (Haldane at zero mass) cancels D exactly on the mesh; completely
  filled bands carry exactly zero dipole whatever the symmetry (the
  BZ average of a gradient); time reversal + C3 (unstrained gapped
  graphene) forces D -> 0 with mesh refinement while one scaled bond
  (broken C3) converges to a nonzero dipole an order of magnitude
  above the trigonal residual -- the strain-switch that makes the
  nonlinear Hall effect a strain probe; a single mirror line pins D
  perpendicular to itself (component along the bond cancels to 1e-8);
  and the two integral forms agree where the answer is nonzero.
- Honest limits: orthogonal bases only (refused for overlap models
  rather than dropping the dS terms), and the curvature field is
  computed in the atomic frame deliberately -- the Loewdin frame's
  periodic gauge identification preserves Chern totals but
  redistributes flux locally, which a first moment feels; the C3
  anchor is what caught this, and the docstring records it.

## v0.7.0 - 2026-09-12

Real-materials release: the standard interchange format for
first-principles-derived tight-binding Hamiltonians now imports in
one line.

- `from_wannier90` / `load_wannier90_hr` / `save_wannier90_hr`:
  strict parsing of the Wannier90 ``seedname_hr.dat`` format
  (degeneracy weights divided per the convention), model construction
  with user-supplied lattice vectors and optional Wannier centers
  (hr.dat carries neither; they come from you, stated rather than
  guessed -- centers are exactly irrelevant for eigenvalue-derived
  quantities and matter only for the optical matrix elements), and
  an exact write/read round trip. Refusals with explanations: wrong
  element counts, duplicate or missing elements, truncated
  degeneracy lists, a cell dimension that does not match the
  R-vectors, and real-space Hermiticity violations
  (H(R) != H(-R)^dagger), which are never symmetrized silently.
- Anchors: a graphene hr.dat written independently of the parser
  reproduces the closed-form-anchored `lattices.graphene` bands at
  random k to 1e-12, closes the gap at the Dirac point, and gives
  the identical Kubo optical conductivity through the imported
  model; centers shift changes no eigenvalue (gauge invariance,
  asserted); the round trip preserves H(k) against an independent
  direct Bloch sum; degeneracy division is checked entry by entry;
  and every refusal fires on a deliberately corrupted file.
- README: a "Real materials in" section; status counts updated.

## v0.6.0 - 2026-09-10

Local spectroscopy and current imaging: the NEGF device becomes
spatially resolvable, with every new observable anchored to an exact
identity.

- `device_greens`: full retarded device Green function with embedded
  lead broadenings; held to the exact finite-eta spectral identity
  i(G - G^dag) = G (GamL + GamR + 2 eta) G^dag at ANY eta (machine
  precision, asserted).
- `device_ldos`: orbital-resolved LDOS of the open (or closed)
  device; the closed-device case equals the exact Lorentzian
  eigen-sum to 1e-13, the clean-ribbon case is translation-uniform,
  and the open case is positive.
- `bond_currents`: zero-temperature bond-current map for left-lead
  injection (Paulsson and Brandbyge, PRB 76, 115117 (2007)),
  antisymmetric and oriented; Kirchhoff holds at every interior
  orbital, EVERY inter-layer cut sums to the independently computed
  Caroli transmission, the contact layers inject/drain exactly +T/-T,
  and the map vanishes outside the lead band. Nonorthogonal bases
  are refused rather than approximated.

## v0.5.0 - 2026-09-05

- Hofstadter magnetic supercells for periodic 2D models at rational
  flux (`magnetic_supercell`), with a self-validating gauge check;
  anchored on exact zero-flux band folding, the pi-flux square-lattice
  closed form, and the TKNN consistency of the lowest Hofstadter
  band's Chern number with `sigma_tensor` on the same magnetic cell.
- Automatic point-group detection (`find_point_group`) by exact
  lattice-automorphism enumeration filtered through the spectral
  check; hexagonal (12), square (8) and chain (2) group orders pinned.
- Multi-probe dephasing network (`multiprobe_transmission`,
  D'Amato-Pastawski): exact current conservation, exact single-probe
  reduction to the Buttiker formula, Ohmic length scaling.
- Real-space topology for finite systems: the Bianco-Resta local
  Chern marker (`chern_marker`), whose whole-system total vanishes
  identically and whose bulk average reproduces the periodic Chern
  number. A finite-system KPM Hall conductivity is deliberately NOT
  offered: the tests prove Im Tr[PxQy] = 0 for any bounded system in
  the site-diagonal position formulation, so such a routine could
  only return broadening artifacts.
- Intra-atomic dipoles in nonorthogonal bases (the eigenstate
  operator identity makes the orthogonal expression exact there too),
  and in `kpm_sigma` through the exact sparse operator i(HX - XH).
- Fourier (Wannier-style) band interpolation
  (`fourier_interpolation`): exact to machine precision when the
  hopping range fits the sampling window, undersampling detected by a
  residual check.
- CI now tests Python 3.9, 3.11, 3.12 and 3.13.

## v0.4.0 - 2026-09-04

- Uniform magnetic fields on finite models by Peierls substitution
  (`with_peierls`): machine-precision ring spectra, gauge invariance,
  plaquette flux and flux-quantum periodicity; Landau-level anchor.
- Verified point-group k-mesh folding (`symmetry_fold`) for spectral
  observables; refuses unverified operations.
- Elastic self-consistent Born disorder self-energy
  (`scba_transmission`), cross-checked against the independent bulk
  scalar SCBA equation of the chain.
- Atomic-frame Berry phases (frame="atomic"): a second link
  convention; Chern integers agree exactly with the Loewdin frame.
- KPM for nonorthogonal bases (sparse LU of S) and the KPM
  Kubo-Greenwood conductivity (`kpm_sigma`); sparse Berry solver;
  sparse-LU device transmission (`transmission_sparse`).
- Intra-atomic dipole velocity term (`set_dipole`), anchored on the
  hand-derived atomic s->p line.

## v0.3.0 - 2026-09-04

- Complex interband conductivity tensor `sigma_tensor` including the
  finite-frequency Hall component; sigma_xy(0) = C e^2/h against the
  package's own Chern number, sign included (TKNN).
- Nonorthogonal topology through the smooth Loewdin frame.
- Spin as a first-class convention (`with_spin`, `PAULI`,
  `kane_mele`).
- Per-layer interaction self-energies and the current-conserving
  Buttiker dephasing probe.
- Sparse assembly, Lanczos low-energy bands, KPM density of states.
- Time-reversal k-mesh folding.

## v0.2.0 - 2026-09-04

- Wilson-loop Berry phases, lattice Berry curvature and Chern numbers
  (Fukui-Hatsugai-Suzuki); Haldane phase diagram and SSH Zak anchors.
- Intraband Drude weight; Lorentzian lineshape option.
- Verified automatic principal-layer partitioning
  (`principal_layers`); `k_path`; `ssh` and `haldane` builders.

## v0.1.1 - 2026-09-04

- Version bump for the first Zenodo-archived release (concept DOI
  10.5281/zenodo.22311381).

## v0.1.0 - 2026-09-04

- Model container with exact k-derivatives (atomic gauge),
  canonical-orthogonalization eigensolver, band structures, DOS,
  chemical potentials, Kubo-Greenwood optical conductivity in units
  of e^2/(4 hbar), Sancho-Rubio surface Green functions, recursive and
  direct-inversion Landauer transmission; 23 closed-form tests.
