# Words, units and conventions

## Words used here

- **Site, orbital** -- an atom (site) carries one or more orbitals, the
  states an electron can occupy there.
- **Hopping** -- the energy that couples an orbital on one site to an
  orbital on another. You give each coupling once, in one direction;
  the reverse direction is added for you.
- **Hermitian** -- a matrix equal to its own conjugate transpose. An
  energy matrix must be Hermitian so that its energies are real; the
  reverse hopping added for you is the "Hermitian partner" of the one
  you give.
- **Overlap, nonorthogonal basis** -- in some models neighboring
  orbitals are not independent: they overlap by an amount `s`. The
  overlap matrix is called `S`. If you give no overlap, `S` is the
  identity (an **orthogonal basis**).
- **Periodic model, unit cell** -- a crystal repeats one unit cell.
  The package handles periodicity in any number of directions, and
  also **finite** models (a molecule, a flake, a device) with no
  repetition (`cell=None`). Since 0.14.0 a model can also repeat in
  fewer directions than its space has, such as a **ribbon** that
  repeats along x but has a finite width in y (example 14).
- **Wave vector k, Brillouin zone, k-mesh** -- in a crystal each
  electron state carries a wave vector `k`. All distinct `k` fill one
  cell of "k-space" called the Brillouin zone. Many results are sums
  over an even grid of `k` points, the **k-mesh** (`mesh=` in the
  functions).
- **Bloch Hamiltonian H(k)** -- the model's energy matrix at one `k`.
  Its eigenvalues are the band energies at that `k`.
- **Band structure, band gap** -- the band energies as `k` varies. A
  gap is an energy range with no states.
- **Density of states (DOS)** -- how many states lie near each energy.
- **Chemical potential `mu`, filling** -- states below `mu` are
  occupied (smoothly, at temperature `T`); the filling is the number
  of occupied states per cell.
- **Optical conductivity** -- how strongly light of photon energy
  `hbar omega` is absorbed. It is computed with the Kubo-Greenwood
  formula (the standard weak-field response formula) and returned in
  units of `e^2/(4 hbar)`. That unit is the measured absorption
  plateau of graphene, so graphene gives about 1.
- **Broadening `eta`** -- a small energy width given to each sharp
  line, so that sums over a finite k-mesh give smooth curves.
- **Drude weight** -- the part of the conductivity carried by freely
  moving electrons in a metal (the "intraband" part).
- **Transmission T(E)** -- the number of electron channels that pass
  through a device at energy `E`; in the Landauer picture the
  conductance is this number times `e^2/h` per spin. The device sits
  between two semi-infinite **leads** (wires), and is cut into
  **principal layers** that couple only to their nearest neighbors.
  The method is the **nonequilibrium Green function (NEGF)** method.
- **Conductance, Seebeck coefficient, Lorenz ratio** -- at a finite
  temperature `T` a measurement averages `T(E)` over a window of a few
  `kT` around the chemical potential (`k` is Boltzmann's constant). The
  conductance is that average times the number of spin directions,
  in units of `e^2/h`. The Seebeck
  coefficient is the voltage that appears per kelvin of temperature
  difference across the device. The Lorenz ratio is the heat
  conductance carried by the electrons divided by `G T`; for a smooth
  `T(E)` it is close to `(pi^2/3)(k/e)^2 = 2.443e-8 V^2/K^2`.
- **Relaxation time `tau`, Boltzmann transport** -- in a bulk crystal
  or a large sheet an electron scatters, on average, after a time
  `tau`. In the Boltzmann picture the conductivity, the Seebeck
  coefficient and the heat conductivity of the electrons follow from
  the band velocities and `tau`. The size of `tau` drops out of the
  Seebeck coefficient, but how `tau` changes with energy does not
  (tutorial 3).
- **Green function** -- the matrix `(zS - H)^-1` at the complex
  energy `z = E + i eta`. Its imaginary part gives the local density
  of states (the DOS on each orbital, **LDOS**), and the transmission
  is built from it.
- **Self-energy** -- a term added to a layer's Hamiltonian that
  describes what the rest of the system (a lead, disorder, a probe)
  does to it.
- **Zeeman term, spin-orbit coupling** -- energy terms that act on
  the electron's spin: the Zeeman term comes from a magnetic field and
  splits each level by `2B` (`B` in eV); spin-orbit coupling comes
  from the electron's own motion.
- **Berry phase, Chern number** -- properties of how the electron
  states change as `k` moves. The Chern number is a whole number that
  cannot change unless a band gap closes. It sets the quantized Hall
  conductivity `C e^2/h`.
- **Z2 index, quantum spin Hall insulator** -- in a crystal with
  time-reversal symmetry (no magnetic field, no magnetic order) the
  Chern number is always zero. The topological number is then the Z2
  index: 1 for a quantum spin Hall insulator, whose edges carry
  conducting states although its inside is insulating, and 0 for an
  ordinary insulator. Like the Chern number, it cannot change unless
  a band gap closes. A 3D crystal has four such indices: a **strong**
  topological insulator has `nu0 = 1`, a **weak** one (like a stack of
  2D layers) has `nu0 = 0` and some other index 1 (example 16).
- **Hybrid Wannier center** -- the average position, along one lattice
  direction, of an electron state that is localized along that
  direction and spread out along the other. How these centers move as
  the other component of `k` changes gives both the Chern number and
  the Z2 index.
- **Quantum metric** -- how fast the occupied electron states change
  as `k` moves; the Berry curvature is its partner.
- **Kernel polynomial method (KPM)** -- a way to get the DOS and the
  conductivity of very large finite models without computing every
  eigenvalue.
- **Atom-centered gauge** -- a choice of the phases of the Bloch
  matrices in which each orbital carries the phase of its own atom's
  position, `exp(i k . tau)`. The velocity of the electron is then
  simply the k-derivative of these matrices. Many first-principles
  codes use the lattice gauge instead, with the phase of the cell only;
  `KSpaceModel` converts between the two.
- **Exciton** -- an excited electron bound to the hole it left behind.
  In a single layer the binding is strong (a few hundred meV), and the
  absorption below and near the band gap comes from excitons.
- **Bethe-Salpeter equation** -- the equation whose solutions are the
  exciton states, as mixtures of many electron-hole transitions
  (`exciton_spectrum`); the hydrogen-like equation of `wannier_exciton`
  is its simplest form, for two parabolic bands.
- **Rytova-Keldysh interaction** -- the attraction between charges in
  a thin layer, `W(q) = 2 pi e^2 / [q (eps + r0 q)]`: like `1/(eps r)`
  far apart and weaker, only logarithmic, below the screening length
  `r0`.
- **Supercell, vacancy** -- a supercell repeats the primitive cell
  several times; a vacancy is an atom taken out of it. The vacancy then
  meets its periodic copies, which is the main error of such a
  calculation until the cell is large enough.
- **Mulliken weight** -- the part of a state that lies on chosen atoms,
  counted so that the weights of all atoms add up to one also with
  overlapping orbitals.
- **Mirror parity** -- whether a state stays the same (even) or changes
  sign (odd) when reflected in a mirror plane of the crystal.

## Install, units and conventions

```
pip install hamop
```

It needs Python 3.9 or newer, NumPy 1.22 or newer and SciPy 1.8 or
newer, and nothing else.

Units and conventions, stated once:

- Energies in eV, positions in Angstrom, `k` in 1/Angstrom, all
  Cartesian. Temperatures `T` are in kelvin, except `berry_dipole`,
  which takes `kT` in energy units.
- Each directed hopping block is added once; its Hermitian partner is
  implied.
- The optical conductivity is the real sheet conductivity in units of
  `e^2/(4 hbar)`. Spin degeneracy enters as an explicit factor
  `spin` (default 2). For a model made spinful with `with_spin`, pass
  `spin=1`. For a finite model the result is the conductivity times
  the system area; divide by your geometric area.
- `dos` counts states per unit cell per eV without spin; `fermi_level`
  takes the filling without spin; `carrier_count` includes spin.
- The velocity operator uses the usual tight-binding position
  convention: the position operator is diagonal at the sites. Extra
  on-site position blocks (`model.set_dipole`) add the intra-atomic
  term on top.
- Magnetic flux for `with_peierls` is given per square Angstrom, in
  units of the flux quantum; `magnetic_supercell` takes the flux
  `p/q` per unit cell. A positive flux is a field along +z in both,
  whatever the order of the lattice vectors (since 0.15.0).
- Berry curvature and Chern numbers are taken counterclockwise in the
  Cartesian (k_x, k_y) plane, whatever the order of the lattice
  vectors (since 0.15.0). `berry_phase` returns the phase of the
  product of the overlaps of neighboring states around the loop. That
  is minus Berry's phase (the integral of `i <u|du/dk>` along the
  loop); quantized values such as 0 and pi are the same either way.
- Temperature `T = 0` means the exact step occupation; a level exactly
  at `mu` counts as half occupied (the value the Fermi function has at
  `mu` for every `T > 0`).
- Bulk transport (`boltzmann_transport`) is in SI units: the
  conductivity in S/m for a 3D model, in S (per square) for a 2D model
  and in S m for a chain or a ribbon; the Seebeck coefficient in V/K;
  `tau` in seconds.
- Transport at finite temperature: conductance in units of `e^2/h`
  (multiply by `e^2/h = 3.874e-5 S` for siemens), current in units of
  `e^2/h` times 1 V (multiply by the same number for amperes), Seebeck
  coefficient in V/K, Lorenz ratio in V^2/K^2. `spin=2` counts both
  spin directions, as in the optics.
- Excitons (since 0.17.0): `eps` is the average dielectric constant of
  the media on both sides of the layer, `r0` the screening length in
  Angstrom (`r0 = 2 pi chi_2D`), reduced masses in units of the
  electron mass, energies in eV. The constants `e^2/(4 pi eps0)` and
  `hbar^2/(2 m_e)` are CODATA 2018 values (`hamop.excitons.E2` and
  `HBAR2_2ME`).
- Defect absorption (since 0.17.0): `integrated_absorption` returns
  sigma0 eV and `absorption_per_defect` sigma0 eV Angstrom^2, for a
  conductivity in units of `e^2/(4 hbar)`.

