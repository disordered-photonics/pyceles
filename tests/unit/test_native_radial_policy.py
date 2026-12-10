"""Host-side native lookup certification for selected pairwise reception."""

import numpy as np
import pytest


def test_selected_pairwise_native_radius_certificate_is_checked_on_every_query():
    from pyceles.core.operators.reception import PairwiseRegularReception

    receiver = PairwiseRegularReception(
        np.array([[0.0, 0.0, 0.0]]),
        lmax_out=1,
        lmax_in=1,
        k=1e22,
        lut_dr=1e-22,
        compute_dtype=np.complex64,
        accum_dtype=np.complex64,
        backend="cupy",
        points=np.array([[1e-20, 0.0, 0.0]]),
    )
    for _ in range(2):
        with pytest.raises(ValueError, match="Pairwise reception radial query interval"):
            receiver._prepare(np.array([0]))


def test_selected_pairwise_native_certificate_ignores_unqueried_point_extent():
    from pyceles.core.operators.reception import PairwiseRegularReception

    receiver = PairwiseRegularReception(
        np.array([[0.0, 0.0, 0.0]]),
        lmax_out=1,
        lmax_in=1,
        k=1e-20,
        lut_dr=1e18,
        compute_dtype=np.complex64,
        accum_dtype=np.complex64,
        backend="cupy",
        points=np.array([[2e18, 0.0, 0.0], [1e20, 0.0, 0.0]]),
    )
    receiver._prepare(np.array([0]))
    with pytest.raises(ValueError, match="Pairwise reception radial query interval"):
        receiver._prepare(np.array([1]))
