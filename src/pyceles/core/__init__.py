"""Core numerical kernels and assembly helpers."""

from .angular import uniform_periodic_azimuth_grid, uniform_polar_grid
from .fields import (
    AngularSpectrumSLMSource,
    AngularSpectrumSource,
    BesselBeam,
    BlochPlaneWave,
    CartesianPolarizedBesselBeam,
    CartesianPolarizedFocusedLaguerreGaussianBeam,
    DipoleCollection,
    DipoleSource,
    FinitePlaneSource,
    FinitePlaneSpectrumSource,
    FocusedLaguerreGaussianBeam,
    GaussianBeam,
    JonesPolarizedSource,
    LaguerreGaussianBeam,
    LocalExpansionSource,
    PlaneWave,
    SLMSource,
    Source,
    angular_spectrum_to_svwf_regular,
    fourier_plane_to_svwf_regular,
    polarization_to_jones,
    project_source_basis_to_svwf,
    project_source_to_svwf,
    pwp_to_svwf_regular,
    svwf_outgoing_to_pwp,
    svwf_regular_to_pwp,
)
from .fourier_plane import FourierPlaneSpectrum
from .lattice import DiffractionOrder2D, RectangularLattice2D
from .operators import (
    CompositeParticleTOperator,
    CouplingOperator,
    DenseTGroup,
    DiagonalTGroup,
    ParticleTGroupFactories,
    ParticleTGroupPlan,
    ParticleTPreparationContext,
    PreparedOperator,
    apply_A_numpy,
    apply_W_numpy,
    assemble_dense_A_numpy,
    estimate_translation_cache_bytes,
    make_dense_group_factory,
    make_prepared_A_and_rhs,
    plan_particle_t_groups,
    precompute_T_diagonal,
    prepare_matvec,
    rhs_Tb_numpy,
)
from .operators.mlfmm_directional import clear_caches as _clear_mlfmm_caches
from .operators.mode_metadata import clear_caches as _clear_mode_metadata_caches
from .particles import (
    LayeredSphere,
    Particle,
    ParticleCollection,
    PECSphere,
    Sphere,
    Spheroid,
    TMatrixParticle,
    layered_spheres_from_arrays,
    pec_spheres_from_arrays,
    spheres_from_arrays,
    spheroids_from_arrays,
)
from .periodic import PeriodicOptions, PeriodicSpec, plane_wave_k_parallel
from .periodic.ewald_policy import clear_caches as _clear_ewald_plan_caches
from .periodic.structural import clear_caches as _clear_periodic_structural_caches
from .plane_wave_spectrum import PlaneWaveSpectrum
from .spherical import clear_caches as _clear_spherical_caches
from .svwf import clear_caches as _clear_svwf_caches
from .svwf_rotation import clear_caches as _clear_svwf_rotation_caches
from .svwf_rotation import rotate_svwf_tmatrix_block, svwf_rotation_matrix
from .tmatrix import (
    layered_internal_ab_ratios,
    layered_mie_ab,
    layered_sphere_T_diagonal,
    particle_internal_ratios,
    particle_T_diagonal,
    particle_T_matrix_block,
    particle_T_matrix_blocks,
    pec_mie_ab,
    pec_mie_cross_sections,
    pec_mie_efficiencies,
    pec_sphere_T_diagonal,
)
from .translation import clear_caches as _clear_translation_caches
from .wigner import clear_caches as _clear_wigner_caches


def clear_caches() -> None:
    """Clear process-global core precompute caches.

    This is an explicit memory-management tool for interactive work and large
    parameter sweeps. `pyceles` does not clear these caches automatically
    because repeated solves in the same process often benefit from keeping the
    translation, rotation, and angular-recurrence tables warm.
    """

    _clear_mlfmm_caches()
    _clear_mode_metadata_caches()
    _clear_translation_caches()
    _clear_ewald_plan_caches()
    _clear_periodic_structural_caches()
    _clear_spherical_caches()
    _clear_svwf_caches()
    _clear_svwf_rotation_caches()
    _clear_wigner_caches()


__all__ = [
    "AngularSpectrumSLMSource",
    "AngularSpectrumSource",
    "BesselBeam",
    "BlochPlaneWave",
    "CartesianPolarizedBesselBeam",
    "CartesianPolarizedFocusedLaguerreGaussianBeam",
    "CompositeParticleTOperator",
    "CouplingOperator",
    "DenseTGroup",
    "DiagonalTGroup",
    "DiffractionOrder2D",
    "DipoleCollection",
    "DipoleSource",
    "FinitePlaneSource",
    "FinitePlaneSpectrumSource",
    "FocusedLaguerreGaussianBeam",
    "FourierPlaneSpectrum",
    "GaussianBeam",
    "JonesPolarizedSource",
    "LaguerreGaussianBeam",
    "LayeredSphere",
    "LocalExpansionSource",
    "PECSphere",
    "Particle",
    "ParticleCollection",
    "ParticleTGroupFactories",
    "ParticleTGroupPlan",
    "ParticleTPreparationContext",
    "PeriodicOptions",
    "PeriodicSpec",
    "PlaneWave",
    "PlaneWaveSpectrum",
    "PreparedOperator",
    "RectangularLattice2D",
    "SLMSource",
    "Source",
    "Sphere",
    "Spheroid",
    "TMatrixParticle",
    "angular_spectrum_to_svwf_regular",
    "apply_A_numpy",
    "apply_W_numpy",
    "assemble_dense_A_numpy",
    "clear_caches",
    "estimate_translation_cache_bytes",
    "fourier_plane_to_svwf_regular",
    "layered_internal_ab_ratios",
    "layered_mie_ab",
    "layered_sphere_T_diagonal",
    "layered_spheres_from_arrays",
    "make_dense_group_factory",
    "make_prepared_A_and_rhs",
    "particle_T_diagonal",
    "particle_T_matrix_block",
    "particle_T_matrix_blocks",
    "particle_internal_ratios",
    "pec_mie_ab",
    "pec_mie_cross_sections",
    "pec_mie_efficiencies",
    "pec_sphere_T_diagonal",
    "pec_spheres_from_arrays",
    "plan_particle_t_groups",
    "plane_wave_k_parallel",
    "polarization_to_jones",
    "precompute_T_diagonal",
    "prepare_matvec",
    "project_source_basis_to_svwf",
    "project_source_to_svwf",
    "pwp_to_svwf_regular",
    "rhs_Tb_numpy",
    "rotate_svwf_tmatrix_block",
    "spheres_from_arrays",
    "spheroids_from_arrays",
    "svwf_outgoing_to_pwp",
    "svwf_regular_to_pwp",
    "svwf_rotation_matrix",
    "uniform_periodic_azimuth_grid",
    "uniform_polar_grid",
]
