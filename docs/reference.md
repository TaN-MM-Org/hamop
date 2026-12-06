# What is in the package

Each function's docstring (`help(hamop.sigma_optical)`, for example)
gives its inputs, units and conventions.

**The model**

- `TightBindingModel(positions, norb, cell=None)`: sites, orbitals
  per site and lattice vectors. `add_hop(i, j, image, H_block,
  S_block=None)` adds a hopping (and optional overlap) block;
  `set_dipole(i, X)` adds on-site position blocks; `bloch(k)` and
  `bloch_derivative(k, direction)` return `H(k), S(k)` and their
  exact `k`-derivatives; `monkhorst_pack(mesh, time_reversal=False)`
  returns an even k-grid with weights; `reciprocal_vectors` (new in
  0.14.0) gives the reciprocal lattice vectors. The cell may have fewer
  lattice vectors than Cartesian dimensions (a ribbon, example 14);
  lattice vectors that are linearly dependent are refused.
- `gen_eigh(H, S)`: eigenvalues of `H c = E S c`. It drops overlap
  directions below a threshold ("canonical orthogonalization"; Szabo
  and Ostlund, *Modern Quantum Chemistry*, sec. 3.4.5), so a nearly
  redundant set of orbitals does not produce huge wrong eigenvalues.
- Ready-made models: `linear_chain`, `two_site` (a two-atom
  molecule), `graphene`, `ssh`, `haldane`, and `chain_lead_blocks`
  (lead blocks of a chain, for transport).

**Bands and density of states**

- `bands`, `k_path` (a path through k-space for a band plot), `dos`
  (Gaussian-broadened DOS), `fermi_level` (chemical potential for a
  given filling), `band_edges` (valence-band top, conduction-band
  bottom and gap around `mu`).

**Optics**

- `sigma_optical`: the real optical conductivity (Gaussian or
  Lorentzian broadening).
- `sigma_tensor`: the complex conductivity tensor component
  `sigma_ab(omega)` between bands, including the Hall component
  `sigma_xy`.
- `drude_weight`: the intraband (Drude) weight. Where bands are
  degenerate at a k-point it sums over the degenerate pairs, so the
  result does not depend on which eigenvectors the solver returns.
- `carrier_count`: occupied states per cell, spin included.

**Topology and band geometry**

- `berry_phase` (along a closed loop in k-space), `berry_curvature`
  and `chern_number` (on a 2D k-grid, by the lattice method of Fukui,
  Hatsugai and Suzuki, J. Phys. Soc. Jpn. 74, 1674 (2005)). With
  overlap, two conventions are offered (`frame="lowdin"` or
  `"atomic"`); a sparse solver (`solver="sparse"`) serves large cells
  with few occupied bands. Since 0.16.0 `chern_number` refuses
  occupied bands that touch the empty ones at a grid point
  (`gap_min`), where the Chern number is not defined.
- `chern_marker`: the local Chern marker of a finite 2D model
  (Bianco and Resta, Phys. Rev. B 84, 241106(R) (2011)).
- `hybrid_wannier_centers`, `z2_invariant` (new in 0.15.0): the
  eigenvalues of the Wilson loop of the occupied bands as hybrid
  Wannier centers, and from their flow the Z2 index of a 2D crystal
  with time-reversal symmetry (Kane and Mele, Phys. Rev. Lett. 95,
  146802 (2005); method of Soluyanov and Vanderbilt, Phys. Rev. B 83,
  235401 (2011), and Yu, Qi, Bernevig, Fang and Dai, Phys. Rev. B 84,
  075119 (2011); its refinement checks are of the kind used by the
  Z2Pack code, Gresch et al., Phys. Rev. B 95, 075146 (2017)).
  Example 15. Both handle overlap, in both frames.
- `z2_invariant_3d` (new in 0.16.0): the strong and weak Z2 indices
  `nu0;(nu1 nu2 nu3)` of a 3D crystal with time-reversal symmetry
  (Fu, Kane and Mele, Phys. Rev. Lett. 98, 106803 (2007)), from the
  2D index of six planes of its Brillouin zone. Example 16.
- `berry_dipole`, `band_curvatures`, `fermi_occupation`: the Berry
  curvature dipole behind the nonlinear Hall effect (Sodemann and Fu,
  Phys. Rev. Lett. 115, 216806 (2015)), computed in two independent
  ways (`method="grad"` or `"fermi"`), the per-band curvature, and the
  Fermi occupation factor. Since 0.16.0 they take models with overlap
  (the curvature of the atomic frame, and band velocities with their
  `dS/dk` term).
- `quantum_geometric_tensor`, `quantum_metric`, `quantum_weight`:
  the quantum metric and Berry curvature of the occupied states
  (Provost and Vallee, Commun. Math. Phys. 76, 289 (1980); Peotta and
  Torma, Nat. Commun. 6, 8944 (2015); Onishi and Fu, PRX 14, 011052
  (2024)). Since 0.16.0 they take models with overlap: the geometry is
  then that of the Loewdin-orthogonalized orbitals (example 17).

**Spin and magnetic fields**

- `with_spin`: a spinful copy of a model; `PAULI`: the Pauli
  matrices, for adding Zeeman or spin-orbit terms; `kane_mele`: the
  Kane-Mele model (Kane and Mele, Phys. Rev. Lett. 95, 226801 (2005)),
  since 0.15.0 with the optional Rashba (`lam_r`) and staggered
  (`lam_v`) terms of Kane and Mele, Phys. Rev. Lett. 95, 146802 (2005).
- `with_peierls`: a uniform magnetic field on a finite model, by
  Peierls substitution: each hopping gets a phase set by the magnetic
  flux (Peierls, Z. Phys. 80, 763 (1933)).
- `magnetic_supercell`: a periodic 2D model at rational flux `p/q`
  per cell: the unit cell is repeated `q` times so that the field fits
  it (a Hofstadter magnetic cell).

**Transport**

- `transmission`: T(E) by a recursive sweep through the layers;
  `transmission_direct` and `transmission_sparse` compute the same
  quantity by dense and by sparse inversion. `sancho_rubio` gives
  the surface Green function of a lead (Lopez Sancho, Lopez Sancho
  and Rubio, J. Phys. F 15, 851 (1985)); every result is checked
  against the lead's own Dyson equation, and when the decimation
  fails that check it is recomputed from the lead's decaying modes
  (Lee and Joannopoulos, Phys. Rev. B 23, 4988 and 4997 (1981)).
- `principal_layers`: cuts a finite model into layers along an axis
  and checks that no coupling skips a layer.
- `buttiker_transmission`: one dephasing probe, an imaginary
  contact that scrambles the phase of the electrons passing it but
  draws no net current (Buttiker, Phys. Rev. B 33, 3020 (1986)); `multiprobe_transmission`: probes on many
  layers (D'Amato and Pastawski, Phys. Rev. B 41, 7411 (1990));
  `scba_transmission`: averaged on-site disorder, solved
  self-consistently (the self-consistent Born approximation, SCBA).
- `device_greens`, `device_ldos`, `bond_currents`: the device Green
  function, the local density of states per orbital, and the map of
  currents between orbitals (Paulsson and Brandbyge, Phys. Rev. B 76,
  115117 (2007)); since 0.16.0 `bond_currents` takes overlap too
  (example 18).
- `transmission`, `transmission_direct` and `transmission_sparse` also
  accept your own self-energy per layer (`sigma_int`).
- `landauer_conductance`, `landauer_current`, `thermoelectric`: the
  conductance, the current at a finite bias, and the Seebeck
  coefficient, electronic heat conductance and Lorenz ratio at a
  finite temperature, from `T(E)` sampled on an energy grid (example
  9; formulas from Datta, *Electronic Transport in Mesoscopic
  Systems*, Cambridge University Press (1995), ch. 2, and Sivan and
  Imry, Phys. Rev. B 33, 551 (1986)).

**Large systems**

- `bloch_sparse`, `bloch_derivative_sparse`: the same matrices as
  `bloch` and `bloch_derivative`, stored sparse.
- `lowest_bands`: only the lowest few eigenvalues (Lanczos method,
  an iterative solver that never forms the full eigenvector set).
- `kpm_dos`, `kpm_sigma`: DOS and optical conductivity of large
  finite models by the kernel polynomial method (Weisse, Wellein,
  Alvermann and Fehske, Rev. Mod. Phys. 78, 275 (2006)).

**Fewer k-points**

- `monkhorst_pack(..., time_reversal=True)` pairs `k` with `-k`.
- `symmetry_fold` folds a k-grid by a point group you supply;
  `find_point_group` finds that group. Both check every operation on
  the model first.

**Interpolation and file exchange**

- `fourier_interpolation`, `FourierInterpolator`: sample `H(k)` on a
  grid, transform to real space, and evaluate at any `k`.
- `from_wannier90`, `load_wannier90_hr`, `save_wannier90_hr`: read
  and write the Wannier90 `seedname_hr.dat` format.
- `from_wannier90_tb`, `load_wannier90_tb`: read the Wannier90
  `seedname_tb.dat` format, which also carries the lattice vectors and
  the position matrix elements (example 10).

**Fitting to measurements**

- `fit_bands`, `BandFit`, `band_information`, `design_kpoints`:
  example 6; `design_kpoints` uses greedy D-optimal selection, which
  adds, one at a time, the k-point that most shrinks the joint
  uncertainty of the parameters (Pukelsheim, Optimal Design of
  Experiments, SIAM (2006)).
- `propagate_uncertainty` and `BandFit.p_value` (example 11): the error
  bar of any quantity computed from fitted parameters, by first-order
  propagation through the fit covariance (refused when the quantity is
  not close to linear over one standard deviation) or by Monte Carlo
  sampling; and the chi-squared p-value of a fit, which says whether
  the data are consistent with the model and the stated errors.
- `compare_models` (tutorial 2): fits the same data with a simple model
  and with an extended model that contains it, and says whether the
  extra parameters are needed. With measurement errors it uses the
  likelihood-ratio (chi-squared) test (Wilks, Ann. Math. Statist. 9, 60
  (1938)); without them, the F test of linear regression. Both are
  exact when the band energies are linear in the parameters. An
  optional `embed` function, which places the simple parameters inside
  the extended model, lets it verify that the models are nested.

**Carrier density and gating**

- `carrier_density`: the net density of added electrons (negative
  for holes) at a chemical potential, per cm^2 for a 2D model (per cm
  in 1D, per cm^3 in 3D), counted from a neutral filling you give.
- `chemical_potential_from_density` (tutorial 1): the inverse, giving the
  chemical potential that holds a measured density (from the Hall
  effect or from the gate voltage), with the interval that the
  density's error bar maps to, `dn/dmu` and the quantum capacitance
  `e^2 dn/dmu` in F/cm^2. For graphene these follow the Dirac-cone
  forms `n = mu^2 / (pi (hbar v_F)^2)` and
  `C_Q = 2 e^2 |mu| / (pi (hbar v_F)^2)`. Graphene's quantum
  capacitance was measured by Xia et al., Nature Nanotechnology 4, 505
  (2009).

**Bulk transport (new in 0.14.0)**

- `boltzmann_transport`: the conductivity tensor, the Seebeck tensor,
  the electronic thermal conductivity at zero current and the Lorenz
  ratio of a periodic model, and with `hall=True` (new in 0.19.0) the
  weak-field Hall conductivity and Hall coefficient (example 25), in the relaxation-time approximation of
  the Boltzmann equation (Madsen and Singh, Comput. Phys. Commun. 175,
  67 (2006)), for one chemical potential or many at once (example 13,
  tutorial 3). The relaxation time is a constant or a function of the
  state's energy. The band velocities are the same velocity matrix
  elements as in the Kubo functions, so overlap models are handled,
  and where bands are degenerate the sum runs over the degenerate pairs,
  as in `drude_weight`. With a constant relaxation time the conductivity
  equals the Drude weight times `tau / (pi hbar)`.

**Comparing with optical measurements**

- `sheet_optics`, `sheet_conductivity_from_transmittance` (example 12):
  the transmittance, reflectance and absorptance of a 2D sheet at
  normal incidence between two transparent media, from the sheet
  conductivity of a 2D model, and the inverse, `Re sigma` with an error
  bar from a measured transmittance relative to the bare substrate.

**Optics from external Bloch matrices (new in 0.17.0)**

- `KSpaceModel(bloch_function, positions, norb, cell, gauge="periodic",
  delta=1e-3, order=2)`: a model defined by a function that returns
  H(k), or H(k) and S(k), at any wave vector, as density-functional
  codes and Wannier interpolations do (example 19). It moves the
  matrices to the atom-centered gauge and takes the k-derivatives by
  central differences with step `delta` (1/Angstrom), with an error of
  order `delta^2` (`order=2`) or `delta^4` (`order=4`). The optics,
  bands, DOS, carrier, Boltzmann and Berry-phase functions all work on
  it; tools that need the real-space blocks (supercells, Peierls
  phases, spin doubling, sparse solvers) refuse it with a message.
  `gauge="periodic"` is for `H(k) = sum_R exp(i k . R) H(R)` (GPAW,
  Wannier90, `FourierInterpolator.bloch`), `gauge="atomic"` for
  matrices that already carry the atomic phases. `to_atomic_gauge`
  does the conversion by itself.

**Excitons (new in 0.17.0)**

- `wannier_exciton(reduced_mass, eps, r0, n_states=3)`: the 1s, 2s,
  ... levels and radii of an electron-hole pair in a thin layer with the
  Rytova-Keldysh interaction (example 20); `binding_energy` is the 1s
  one. `keldysh_potential(r, eps, r0)` is the interaction in real
  space.
- `exciton_spectrum(model, omega, mu, mesh, eps, r0, n_valence=1,
  n_conduction=1, scissor=0.0, exchange=True)`: the absorption of a
  layer model with the electron-hole interaction, from the
  Bethe-Salpeter equation in the Tamm-Dancoff form on a uniform k-mesh
  (example 21). The attraction acts between the Loewdin charges that
  the electron and hole states place on each atom, spread as Gaussians
  of width `smearing` (0.8 Angstrom); the exchange term of the
  spin-singlet excitons uses the bare Coulomb interaction between the
  atom charges of the transition densities. `scissor` shifts the empty
  bands to correct the gap. The result holds the spectrum in the units
  of `sigma_optical`, the exciton energies and strengths, the lowest
  transition energy and `binding_energy()`; with `interaction=False`
  it equals `sigma_optical`.

**Localization in two dimensions (new in 0.18.0)**

- `weak_localization_beta(g, symmetry="orthogonal", loops=None)`: the
  scaling function beta(g) = d ln g / d ln L of a 2D metal from the
  perturbative series in t = 1/(pi g) (g in e^2/h, summed over spin),
  orthogonal (to five loops), unitary or symplectic (Y. Ueoka and K.
  Slevin, arXiv:1708.00152, Eqs. (11) to (13)); `loops` keeps fewer
  terms (example 24).
- `anderson_layers(length, width, disorder, rng, hopping=1.0,
  periodic=False)`: one sample of the Anderson model on the square
  lattice as the layer blocks the NEGF functions take, between clean
  leads.
- `anderson_conductance(length, width, disorder, samples=100,
  energy=0.0, seed=0, ...)`: two-terminal conductances (one spin,
  e^2/h) of many samples, from the recursive Green function. Since
  0.18.1 all samples run together (batched inverses over the columns),
  4 to 200 times faster than one NEGF call per sample, with the same
  samples and results.
- `anderson_flow(size_small, size_large, disorder, samples=100, ...)`:
  the numerical slope d <ln g> / d ln L between square samples of two
  sizes, with its sampling error and the typical conductances.

**Defects in supercells (new in 0.17.0)**

- `supercell(model, size)` repeats a model; `remove_sites(model,
  sites)` takes atoms out, with every block that touches them (example
  22).
- `site_weights(model, sites, mesh)` gives the energy and the Mulliken
  weight on chosen atoms of every state; `defect_bands` picks the bands
  that lie mostly on them and reports their mean energy and their
  width, which shows how strongly a defect still meets its periodic
  copies.
- `sigma_by_transition(model, omega, mu, sites, ...)` splits
  `sigma_optical` into "valence->defect", "defect->conduction",
  "defect->defect", "valence->conduction" and so on. A state is a
  defect state when more than `min_weight` (0.25) of it lies on `sites`
  and, with a `window`, its energy is inside it. The parts add up to
  the total.
- `integrated_absorption(omega, sigma, lower, upper)` and
  `absorption_per_defect(omega, sigma, cell_area, n_defects, lower,
  upper)` give the area under the sub-gap conductivity and that area
  times the cell area per defect, the number that stops depending on
  the cell size once the defects no longer interact.
- `mirror_operator(model, orbital_parity)` builds a reflection (by
  default z -> -z) on the orbitals, and `symmetry_labels(model, U, k)`
  gives each state's eigenvalue under it: +1 for even, -1 for odd
  states (example 23). In-plane light only connects states of the same
  parity.
