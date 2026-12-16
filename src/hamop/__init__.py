"""hamop: one tight-binding Hamiltonian, every observable, strictly consistent.

Build a Hamiltonian once, as real-space blocks in an orthogonal or
nonorthogonal basis, and compute its band structure, density of states,
Kubo-Greenwood optical conductivity and Landauer transmission from the
same matrices, so that spectral, optical and transport statements about
one model can never drift apart.

Since 0.17.0 it also takes the Bloch matrices H(k), S(k) straight from
any code that gives them (`KSpaceModel`), computes excitons in thin
layers (`wannier_exciton`, `exciton_spectrum`), and analyzes point
defects in supercells (`supercell`, `sigma_by_transition`,
`absorption_per_defect`).

Where it comes from: the study of sulfur vacancies in monolayer MoS2 by
T. M. Mahim, M. M. Rahman and A. S. M. Mohsin, "Sub-gap optical
absorption of sulfur vacancies in monolayer MoS2: supercell size
effects, vacancy arrangement, and a machine-learning Hamiltonian model",
Materials Today Communications, 116944 (2026),
doi:10.1016/j.mtcomm.2026.116944 (code:
https://github.com/Tanvir-Mahmud-Mahim/mos2-vacancy-optics). This
package is the general-purpose engine distilled from that pipeline.
"""
from .berry import berry_curvature, berry_phase, chern_number
from .nonlinear import band_curvatures, berry_dipole, fermi_occupation
from .device import principal_layers
from .eigsolve import gen_eigh
from .kubo import carrier_count, drude_weight, sigma_optical, sigma_tensor
from .landauer import (landauer_conductance, landauer_current,
                       thermoelectric)
from .lattices import (chain_lead_blocks, graphene, haldane,
                       linear_chain, ssh, two_site)
from .interpolate import FourierInterpolator, fourier_interpolation
from .model import TightBindingModel
from .negf import (bond_currents, buttiker_transmission, device_greens,
                   device_ldos, multiprobe_transmission,
                   sancho_rubio, scba_transmission, transmission,
                   transmission_direct, transmission_sparse)
from .peierls import magnetic_supercell, with_peierls
from .berry import chern_marker
from .sparse import (bloch_derivative_sparse, bloch_sparse, kpm_dos,
                     kpm_sigma, lowest_bands)
from .spectrum import band_edges, bands, dos, fermi_level, k_path
from .spin import PAULI, kane_mele, with_spin
from .symmetry import find_point_group, symmetry_fold
from .wannier import (from_wannier90, from_wannier90_tb, load_wannier90_hr,
                      load_wannier90_tb, save_wannier90_hr)
from .lab import (BandFit, band_information, compare_models,
                  design_kpoints, fit_bands, propagate_uncertainty,
                  sheet_conductivity_from_transmittance, sheet_optics)
from .carriers import carrier_density, chemical_potential_from_density
from .boltzmann import boltzmann_transport
from .localization import (anderson_conductance, anderson_flow,
                           anderson_layers, weak_localization_beta)
from .geometry import (quantum_geometric_tensor, quantum_metric,
                       quantum_weight)
from .wilson import hybrid_wannier_centers, z2_invariant, z2_invariant_3d
from .kspace import KSpaceModel, to_atomic_gauge
from .excitons import (ExcitonSpectrum, WannierExciton, exciton_spectrum,
                       keldysh_potential, wannier_exciton)
from .defects import (DefectBand, absorption_per_defect, defect_bands,
                      integrated_absorption, mirror_operator, remove_sites,
                      sigma_by_transition, site_weights, supercell,
                      symmetry_labels)

__version__ = "0.19.1"
__all__ = [
    "TightBindingModel", "gen_eigh", "KSpaceModel", "to_atomic_gauge",
    "wannier_exciton", "WannierExciton", "keldysh_potential",
    "exciton_spectrum", "ExcitonSpectrum",
    "supercell", "remove_sites", "site_weights", "defect_bands",
    "DefectBand", "sigma_by_transition", "integrated_absorption",
    "absorption_per_defect", "mirror_operator", "symmetry_labels",
    "bands", "dos", "fermi_level", "band_edges", "k_path",
    "sigma_optical", "sigma_tensor", "drude_weight", "carrier_count",
    "berry_phase", "berry_curvature", "chern_number", "chern_marker",
    "band_curvatures", "berry_dipole", "fermi_occupation",
    "sancho_rubio", "transmission", "transmission_direct",
    "device_greens", "device_ldos", "bond_currents",
    "transmission_sparse", "buttiker_transmission", "scba_transmission",
    "multiprobe_transmission", "principal_layers",
    "landauer_conductance", "landauer_current", "thermoelectric",
    "bloch_sparse", "bloch_derivative_sparse", "lowest_bands",
    "kpm_dos", "kpm_sigma",
    "PAULI", "with_spin", "kane_mele",
    "with_peierls", "magnetic_supercell",
    "symmetry_fold", "find_point_group",
    "fourier_interpolation", "FourierInterpolator",
    "linear_chain", "two_site", "graphene", "ssh", "haldane",
    "chain_lead_blocks",
    "from_wannier90", "load_wannier90_hr", "save_wannier90_hr",
    "from_wannier90_tb", "load_wannier90_tb",
    "BandFit", "fit_bands", "band_information", "design_kpoints",
    "propagate_uncertainty", "sheet_optics",
    "sheet_conductivity_from_transmittance", "compare_models",
    "carrier_density", "chemical_potential_from_density",
    "boltzmann_transport",
    "quantum_geometric_tensor", "quantum_metric", "quantum_weight",
    "hybrid_wannier_centers", "z2_invariant", "z2_invariant_3d",
    "anderson_conductance", "anderson_flow", "anderson_layers",
    "weak_localization_beta",
]
