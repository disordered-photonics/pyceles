"""Independent spatial and dimensional invariants of native emitter loads."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

import pyceles as pcl


def _covariance_loads(rotation, *, scale=1.0, translation=(0, 0, 0), amplitude=1.0):
    # The first body emits from its lossless core. The absorbing shell and a
    # displaced neighbour give nontrivial material and enclosing-body loads.
    positions = np.array(
        [
            [0, 0, 0],
            [0.75, 0.5, 0.375],
            [1 / 32, -1 / 64, 3 / 128],
        ]
    )
    positions = scale * (positions @ rotation.T) + np.asarray(translation)
    moment = amplitude * scale**3 * (rotation @ np.array([1, 0.5j, 0.25 + 0.25j]))
    wavelength = 1.5 * scale
    particles = [
        pcl.LayeredSphere(tuple(positions[0]), (0.16 * scale, 0.25 * scale), (1.6, 1.8 + 0.1j)),
        pcl.Sphere(tuple(positions[1]), 0.16 * scale, 1.7 + 0.07j),
    ]
    config = pcl.SimulationConfig(
        wavelength=wavelength,
        n_medium=1.33,
        lmax=4,
        operator_backend="numpy",
        compute_dtype="complex128",
        accum_dtype="complex128",
        solver_method="direct",
        radial_lut_dr=scale / 16384,
        verbose=False,
    )
    run = pcl.Simulation(config, particles=particles).run(
        pcl.DipoleSource(
            wavelength,
            medium_n=1.33,
            position=tuple(positions[2]),
            dipole_moment=tuple(moment),
        ),
        include_farfield=False,
        retention=pcl.ResultRetention.minimal(),
    )
    return {
        scope: pcl.compute_force_torque(run, load_scope=scope, reaction_lmax=6)
        for scope in ("particle", "particle_and_emitters")
    }


@pytest.fixture(scope="module")
def native_emitter_loads():
    return _covariance_loads(np.eye(3))


@pytest.mark.parametrize(
    ("rotation", "parity", "scale", "translation", "amplitude"),
    [
        pytest.param(
            np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]]),
            1,
            1.0,
            (0.5, -0.25, 0.125),
            1.0,
            id="proper-rotation-and-translation",
        ),
        pytest.param(
            np.diag([-1, 1, 1]),
            -1,
            1.0,
            (0, 0, 0),
            1.0,
            id="reflection",
        ),
        pytest.param(
            np.eye(3),
            1,
            2.0,
            (0, 0, 0),
            0.75 + 0.5j,
            id="dilation-and-complex-amplitude",
        ),
    ],
)
def test_native_emitter_loads_obey_spatial_and_dimensional_covariance(
    native_emitter_loads, rotation, parity, scale, translation, amplitude
):
    transformed = _covariance_loads(
        rotation, scale=scale, translation=translation, amplitude=amplitude
    )
    # Under x' = s R x + d, lambda' = s lambda and p' = alpha s^3 R p,
    # E' has amplitude alpha. Stress therefore scales as |alpha|^2,
    # force as area, and centre torque as area times length. Torque is axial:
    # an improper R contributes det(R), whereas force remains a polar vector.
    # Whole m-multiplets preserve these identities even before lmax convergence.
    force_scale = max(np.linalg.norm(load.force) for load in native_emitter_loads.values())
    torque_scale = max(np.linalg.norm(load.torque) for load in native_emitter_loads.values())
    assert force_scale > 0
    assert torque_scale > 0
    force_factor = abs(amplitude) ** 2 * scale**2
    torque_factor = abs(amplitude) ** 2 * scale**3
    for scope, reference in native_emitter_loads.items():
        actual = transformed[scope]
        assert_allclose(
            actual.force,
            force_factor * (reference.force @ rotation.T),
            rtol=2e-10,
            atol=2e-10 * force_factor * force_scale,
        )
        assert_allclose(
            actual.torque,
            torque_factor * parity * (reference.torque @ rotation.T),
            rtol=2e-10,
            atol=2e-10 * torque_factor * torque_scale,
        )


@pytest.mark.parametrize(
    "host", [1.33, 1.33 + 0.08j], ids=["lossless-exterior", "absorbing-exterior"]
)
def test_offcentre_emitter_cannot_torque_lossless_concentric_spherical_material(host):
    # Tangential Minkowski traction is Re(E_t D_n* + H_t B_n*)/2 and is
    # continuous at each isotropic interface, including an absorbing exterior.
    # Its jump is normal and has no moment about the common centre. With all
    # particle layers lossless, the material torque is zero even for an
    # off-centre elliptic emitter. The prescribed emitter still carries recoil.
    wavelength, core_n = 1.5, 1.6
    point = np.array([1 / 32, -1 / 64, 3 / 128])
    moment = np.array([1, 0.5j, 0.25 + 0.25j])
    run = pcl.Simulation(
        pcl.SimulationConfig(
            wavelength=wavelength,
            n_medium=host,
            lmax=6,
            operator_backend="numpy",
            compute_dtype="complex128",
            accum_dtype="complex128",
            solver_method="direct",
            verbose=False,
        ),
        particles=[pcl.LayeredSphere((0, 0, 0), (0.16, 0.25), (core_n, 1.8))],
    ).run(
        pcl.DipoleSource(
            wavelength, medium_n=host, position=tuple(point), dipole_moment=tuple(moment)
        ),
        include_farfield=False,
        retention=pcl.ResultRetention.minimal(),
    )
    material = pcl.compute_force_torque(run, reaction_lmax=8)
    combined = pcl.compute_force_torque(run, load_scope="particle_and_emitters")
    # P_bulk / k0 is a physical angular-momentum flux scale in pyceles units,
    # independent of the computed material residual. The modest size parameter
    # and source offset below 0.27 core radii favour rapid multipole convergence;
    # finite L/G truncation still permits a small residual, not exact zero.
    k0 = 2 * np.pi / wavelength
    torque_scale = core_n * k0**3 * np.vdot(moment, moment).real / (12 * np.pi)
    assert np.linalg.norm(combined.torque[0]) > 1e-3 * torque_scale
    emitter_force = combined.force[0] - material.force[0]
    assert np.linalg.norm(np.cross(point, emitter_force)) > 1e-5 * torque_scale
    assert np.linalg.norm(material.torque[0]) < 2e-8 * torque_scale
