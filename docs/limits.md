# Limits

## When it refuses, and why

`hamop` raises an error with an explanation, instead of returning a
doubtful number, when:

- a periodic model is given to `dos`, `fermi_level`, `band_edges`,
  `sigma_optical`, `sigma_tensor`, `drude_weight` or `carrier_count`
  without `mesh` or `kpts`;
- a function for finite models (`with_peierls`, `principal_layers`,
  `kpm_dos`, `kpm_sigma`, `chern_marker`) gets a periodic one, or a
  function that needs a k-grid (`monkhorst_pack`, `symmetry_fold`,
  `find_point_group`, `fourier_interpolation`) gets a finite one;
  `berry_curvature`, `chern_number`, `band_curvatures`,
  `berry_dipole`, `quantum_weight` and `magnetic_supercell` need a
  periodic 2D model;
- a function that does not handle overlap gets a model with overlap:
  `kpm_sigma`, `chern_marker`, and `solver="sparse"` in the Berry
  functions (the quantum-geometry functions, `band_curvatures` and
  `berry_dipole` take overlap since 0.16.0, but refuse an overlap
  matrix that is not positive definite or that would drop a state);
- `monkhorst_pack(time_reversal=True)` is asked of a model with
  complex hopping blocks, where pairing `k` with `-k` is not
  guaranteed;
- an operation given to `symmetry_fold` does not map the lattice to
  itself, changes the eigenvalues at a random test `k`, or moves grid
  points off the grid;
- `magnetic_supercell` cannot represent the flux in its gauge; the
  message names an equivalent flux that works;
- `principal_layers` finds a coupling that skips a layer (the layers
  are thinner than the hopping range);
- the quantum geometry is asked at a `k` where the occupied and empty
  bands are closer than `gap_min` (the geometry is undefined there);
- a Berry link between neighboring k-points vanishes ("refine the
  grid"), or the overlap matrix is not positive definite in the
  `lowdin` frame;
- a Wannier90 file is malformed (wrong counts, duplicate or missing
  elements, a short degeneracy list, an orbital index out of range),
  its Hamiltonian is not Hermitian, or the cell does not match the
  file; a `tb.dat` file lacks its position section, lists different
  R vectors in its two sections, or has a cell that cannot be cut to
  the number of periodic directions without changing its geometry;
- explicit k-point weights do not match the k-points in number, are
  negative, or do not add up to 1;
- the lead surface Green function (`sancho_rubio`, used by every
  transport function) fails its Dyson-equation check by both routes
  (decimation and decaying modes); this always happens at `eta = 0`
  inside a lead band;
- the energy grid given to `landauer_conductance`, `landauer_current`
  or `thermoelectric` does not reach 30 `kT` beyond the chemical
  potentials, has a step larger than `kT` there, is not increasing,
  or `T <= 0`; `thermoelectric` also refuses when nothing is
  transmitted in the Fermi window;
- a planned or measured set of band energies cannot tell the fit
  parameters apart, or there are fewer measurements than parameters;
- `propagate_uncertainty` (linear method) is given a quantity that is
  not close to linear over one standard deviation of the parameters;
- `sheet_optics` gets a negative `Re sigma` (gain) or a refractive index
  that is not real and positive; `sheet_conductivity_from_transmittance`
  gets a transmittance ratio above what a passive sheet allows (by more
  than three times its stated error, or at all when no error is given);
- `monkhorst_pack(time_reversal=True)` is asked of a model with complex
  dipole blocks (`set_dipole`), where the optics at `k` and `-k` differ;
- a site index is negative or out of range, or a lattice image has the
  wrong number of components;
- a block has the wrong shape, an on-site or dipole block is not
  Hermitian, or a finite model is given a non-zero lattice image;
- a broadening `eta` is not positive (`dos`, `sigma_optical`; negative
  in `sigma_tensor`), a dephasing `gamma` or disorder strength `W2` is
  negative, or `n_occ` exceeds the number of bands;
- photon energies given to `sigma_optical` or `kpm_sigma` are zero or
  negative (`sigma_tensor` accepts `omega = 0`, the static Hall
  conductivity of example 3), or the lineshape is unknown;
- the temperature is negative; `drude_weight` also refuses `T = 0`,
  and `berry_dipole(method="fermi")` needs `kT > 0`;
- `lowest_bands` is asked for the full spectrum, a filling or `mu`
  lies outside the spectrum, or the SCBA iteration does not converge;
- `kpm_dos` or `kpm_sigma` is given `bounds` that do not enclose the
  spectrum (the Chebyshev moments then grow without limit; before
  0.13.0 the result was silently wrong, a DOS of -4.7e7 in the test);
- `principal_layers` gets a layer width that is not a positive length;
- `compare_models` is given an extended model without more parameters,
  too few data for it, an `embed` that does not reproduce the simple
  model, or an extended fit that ends worse than the simple one (the
  models are then not nested, or the fit stopped in another minimum);
- `chemical_potential_from_density` is asked for a density the bands
  cannot hold, at `T = 0`, or on a k-mesh so coarse for the temperature
  that one state carries more than 5 % of `dn/dmu` (then `mu` would
  jump from one mesh state to the next instead of following the
  density); `carrier_density` and its inverse refuse finite models;
- `boltzmann_transport` gets a finite model, `T <= 0`, a relaxation
  time that is not positive and finite for every state, a `mu` with no
  state within 60 `kT` (far outside the bands or deep inside a wide
  gap), a `mu` at which nothing conducts (a flat band), or a k-mesh so
  coarse for the temperature that one state carries more than 5 % of
  the conductivity;
- `symmetry_fold` is given a mesh that an operation maps off itself
  (since 0.14.0; for example the four-fold rotation on an (8, 4)
  mesh, which before gave wrong weights), or a model with fewer lattice
  vectors than dimensions (also refused by `find_point_group`);
- `TightBindingModel` is given lattice vectors that are linearly
  dependent or more numerous than the Cartesian dimensions (since
  0.14.0; before, the first k-grid failed with a NumPy error);
- `bands` is asked for a model whose number of bands changes with `k`
  (overlap directions dropped at some k-points), which cannot form one
  array; `dos`, `fermi_level`, `band_edges`, `carrier_count` and
  `carrier_density` handle such models;
- `berry_phase` is given a `closure` that is not a reciprocal lattice
  vector, so the loop is not closed (since 0.15.0);
- `z2_invariant` gets a model without two lattice vectors, an odd
  `n_occ`, a model whose Wannier centers show no time-reversal
  symmetry (no Kramers pairs on the two lines of `k` that time
  reversal maps onto themselves, or different centers at `k` and `-k`;
  two spin copies of a Chern insulator are refused this way), or a
  flow of centers it cannot follow within `max_lines` lines;
  `z2_invariant` and `hybrid_wannier_centers` refuse occupied and
  empty bands closer than `gap_min` at a sampled k-point (the centers
  are undefined there) and an `n_occ` that leaves no empty band;
- `z2_invariant_3d` (new in 0.16.0) gets a model without three lattice
  vectors, any input `z2_invariant` refuses for one of its six planes,
  or planes whose strong index `nu0` comes out differently along the
  three reciprocal vectors (a flow that was not resolved);
- `chern_number` (since 0.16.0) finds the occupied bands closer than
  `gap_min` (default 1e-6 eV) to the empty ones at a grid point, where
  their Chern number is not defined (before, gapless graphene gave 0);
  `gap_min=None` turns the check off;
- a hopping, overlap or dipole block, a chemical potential, a
  temperature, a photon energy, or a DOS energy or width is not
  finite, or the Landauer `spin` factor is not a positive number
  (since 0.16.0; before, a NaN chemical potential gave an optical
  conductivity of exactly 0 and a NaN hopping NaN bands, without an
  error).
- `KSpaceModel` (new in 0.17.0) gets matrices of the wrong shape, with
  a NaN, or not Hermitian, a step that is not positive, an order other
  than 2 or 4, or no lattice; and a tool that needs real-space blocks
  (`supercell`, `with_peierls`, `with_spin`, the sparse solvers) gets a
  `KSpaceModel`;
- `exciton_spectrum` (new in 0.17.0) gets a model that is not a layer,
  a `mu` that is not inside a gap on the whole mesh, more bands than
  the model has on either side, a scissor that closes the gap, or an
  active space that cuts through a group of degenerate bands (the
  result would depend on how the eigensolver picked vectors in it);
- `mirror_operator` finds an atom without a mirror image of the same
  kind, or `symmetry_labels` gets an operator that does not commute
  with H(k) and S(k).


## Deliberate limits

These are deliberate choices, not oversights:

- `weak_localization_beta` is an asymptotic series in 1/g: good for g
  above about 2, rough near 1, meaningless deep in the insulator.
  `anderson_flow` uses the two-terminal conductance of square samples
  between clean leads, so for g of the order of the number of channels
  the leads' contact resistance is part of it; the slope from two
  sizes is a finite difference, and its error bar is the sampling error
  only. The Anderson model is spinless with uniform on-site disorder.

- The velocity uses the site-diagonal position approximation; the
  intra-atomic part enters only through the dipole blocks you supply.
- `sigma_optical` sums transitions between bands only (pairs closer
  than 1 meV are left out); add `drude_weight` for metals.
- `symmetry_fold` is valid for results that depend on eigenvalues
  only (DOS, chemical potential, band edges, carrier count), not for
  direction-dependent ones such as `sigma_xx` or the Drude weight.
- The SCBA is elastic (disorder only) and has no vertex corrections
  (the next-order correction to the disorder-averaged conductance);
  inelastic electron-phonon scattering is not implemented.
  Electron-electron interaction enters only as a self-energy you
  supply; there is no mean-field or GW self-consistency.
- `kpm_sigma` covers orthogonal, finite models and the longitudinal
  response only. A KPM Hall conductivity of a finite system is not
  offered: in this position convention it is zero for any bounded
  system (`Im Tr[PxQy] = 0`, itself a test), so `chern_marker` is the
  finite-system alternative.
- `fourier_interpolation` is the Fourier step of Wannier
  interpolation; it does not build maximally localized Wannier
  functions (Marzari and Vanderbilt, Phys. Rev. B 56, 12847 (1997), is
  not implemented).
- With overlap, the quantum-geometry functions use the
  Loewdin-orthogonalized orbitals, each placed at its own site, and the
  Berry curvature dipole the curvature of the atomic frame (overlap at
  the bond midpoint). Both choices give the right Chern number, but the
  local metric and curvature of a nonorthogonal basis depend on such a
  choice, and the two differ locally. Intra-atomic dipole blocks
  (`set_dipole`) do not enter the geometry.
- With overlap, the Kubo Hall conductivity of `sigma_tensor` is not
  exactly `C e^2/h`. The velocity `dH/dk - (e_n + e_m)/2 dS/dk`
  corresponds to position matrix elements `S_ij (tau_i + tau_j)/2`, and
  with them x and y do not commute. For the Haldane model
  (`haldane(s=0.1, m_ab=0.2)`) the insulator gives 1.00336 e^2/h on any
  fine mesh, and 1.00764 for `s = 0.15` (about `s^2`). The Chern number
  from `chern_number` or `quantum_weight` is the integer. Changing the
  velocity to a convention with commuting positions would change every
  optical result with overlap, so it is not done here.
- `chern_number` returns a whole number (to rounding) on any mesh,
  but it is the right one only when the mesh resolves the Berry
  curvature and the occupied bands are separated from the empty ones.
  Since 0.16.0 it checks the gap, like `z2_invariant`,
  `z2_invariant_3d` and `hybrid_wannier_centers`, but only at the
  k-points it samples: a gap that closes between two grid points (or,
  for `z2_invariant_3d`, away from its six planes) is not seen, so
  check a result by refining the mesh or raising `n_k`.
- `z2_invariant` handles 2D crystals (two lattice vectors) and, since
  0.16.0, `z2_invariant_3d` 3D crystals (three). Time
  reversal is checked through what it implies for the Wannier centers
  (Kramers pairs on the two invariant lines, the same centers at `k`
  and `-k` on the starting lines); the time-reversal operator itself
  is not constructed. The thresholds of its refinement checks
  (`gap_tol`, `move_tol`) are choices made here, not values from the
  literature.
- `landauer_conductance`, `landauer_current` and `thermoelectric` take
  `T(E)` as given: a current at finite bias uses the same `T(E)` for
  every bias unless you recompute it (no self-consistent potential
  drop), and the heat conductance is the electrons' part only (no
  phonons). A step in `T(E)` inside the Fermi window (a band edge)
  converges only linearly in the grid step.
- `from_wannier90_tb` uses the diagonal position elements (the
  centers) and ignores the off-diagonal ones, in line with the
  site-diagonal position approximation above. Both Wannier90 readers
  divide every element by the degeneracy listed in the file; files
  written with `write_ndegen_applied = true` have not been tested.
- The lead surface Green function needs `eta > 0` inside a lead band.
  Its check (the Dyson-equation residual below 1e-10) bounds the
  error only up to the conditioning of that equation, which grows as
  `eta` shrinks; at `eta = 1e-8` the tests find errors below 1e-8,
  smaller than the shift the broadening itself causes.
- `propagate_uncertainty` and `BandFit.p_value` assume, like the fit's
  covariance, independent Gaussian measurement errors. The p-value
  tests the model and the stated errors together; it cannot say which
  of the two is wrong.
- `carrier_density` and `chemical_potential_from_density` assume rigid
  bands: doping or gating only moves `mu` and does not change the
  Hamiltonian (no self-consistent electrostatics, no screening), and
  the density is counted from the neutral filling you state. The
  quantum capacitance is `e^2 dn/dmu` of the model's bands, without
  disorder broadening.
- `compare_models` assumes independent Gaussian errors and nested
  models. Its p-value is exact for energies linear in the parameters
  and holds for small errors otherwise; it does not apply when the
  simple model sits on the edge of the extended model's allowed range
  (a parameter that must be positive, tested at zero).
- `sigma_tensor` with `a != b` (the Hall component) needs the full
  k-grid; a grid folded by time reversal gives a wrong result.
- `sheet_optics` treats normal incidence on a sheet much thinner than
  the wavelength, between transparent media. The back face of a
  substrate and multiple reflections inside it are not included (they
  largely cancel in `T/T_bare`). The sheet conductivity unit
  `e^2/(4 hbar)` is a sheet conductance only for a model periodic in
  two directions. A transmittance alone cannot separate `Re sigma`
  from `Im sigma`; the inverse assumes the `Im sigma` you give (0 by
  default), which enters only at second order.
- `boltzmann_transport` uses the relaxation-time approximation: one
  relaxation time per state that depends on the state's energy only
  (not on its direction or on k), no scattering back into the state
  (no vertex corrections), and only the electrons' heat conduction (no
  phonons, no phonon drag). It needs `hbar / tau` small against `kT`
  and the band spacing. Its Hall part (`hall=True`, since 0.19.0) is
  the weak-field limit (`omega_c tau` small), for orthogonal models
  without dipole blocks, with as many lattice vectors as dimensions and
  nondegenerate bands in the thermal window; it is refused otherwise.
  The anomalous Hall effect of the Berry curvature is not part of it
  (see `sigma_tensor` for that). On a model with fewer lattice vectors
  than dimensions the Seebeck tensor is taken in the conducting
  directions only.
- Models with fewer lattice vectors than dimensions (ribbons) work with
  the bands, DOS, optics, carrier and Boltzmann functions,
  `berry_phase`, `hybrid_wannier_centers`, the time-reversal fold and
  Fourier interpolation, and a sheet in 3D space (two lattice vectors)
  works with `z2_invariant`.
  `berry_curvature`, `chern_number`, `band_curvatures`, `berry_dipole`,
  `quantum_weight` and `magnetic_supercell` need a 2D model with two
  lattice vectors, and `symmetry_fold` and `find_point_group` need as
  many lattice vectors as dimensions; they refuse a ribbon. The optical conductivity of a ribbon is per unit
  length (unit `e^2/(4 hbar)` times Angstrom), as for a 1D chain.
- The package ships no material constants. The only physical constants
  in the code are the Boltzmann constant, the fine-structure constant,
  (since 0.13.0, for the quantum capacitance) the elementary charge,
  (since 0.14.0, for the Boltzmann coefficients) the Planck constant
  and (since 0.17.0, for the excitons) the electron mass and the vacuum
  permittivity, all CODATA 2018 values (Tiesinga, Mohr, Newell and Taylor, Rev. Mod.
  Phys. 93, 025010 (2021)); the elementary charge and the Planck
  constant are exact in the SI.
- `KSpaceModel` calls your function three times per k-point and
  direction (five with `order=4`), one k-point at a time; with an
  expensive external code, cache or batch on your side. Intra-atomic
  dipole blocks are not supported on it.
- The exciton tools are models, as in the study they come from: the
  attraction is a thin-layer interaction between atom charges (not a
  full dielectric matrix), the exchange uses atom charges of the
  transition densities (the study found 22.2 against 22.4 sigma0 eV
  A^2 from full transition densities for its vacancy), the Tamm-Dancoff
  form leaves out the coupling of excitation and de-excitation, the
  bands must be gapped, and the matrix is dense, so the cost grows with
  the cube of Nk n_valence n_conduction (about 2300 transitions take
  ten seconds). With a spinful model (`spin=1`) all exciton states come
  out together; they are not sorted into singlets and triplets.
- `wannier_exciton` gives s-states only (the bright ones), for
  parabolic bands.
- `mirror_operator` handles orbitals that map to plus or minus
  themselves under the reflection (s, p and d orbitals in the usual
  real form for z -> -z), and wave vectors in the mirror plane.

