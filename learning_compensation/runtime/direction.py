"""Restrict learned velocity correction using ONLINE geometry, never truth.

P is FAST-LIO's reliable-update matrix, not the weak-direction projector.
In the endpoint body frame P_b = R.T P_world R. Its complement I-P_b keeps
weak corrections; the detector's recovery gains gradually reduce them to zero.
"""
import numpy as np
from ..data.features import FEATURE_NAMES

PROJECTION_START = FEATURE_NAMES.index('projection_body_00')
VALID_INDEX = FEATURE_NAMES.index('geometry_valid')


def geometry(last_features):
    features = np.asarray(last_features, dtype=np.float64)
    if features.shape[-1] != len(FEATURE_NAMES) or not np.isfinite(features).all():
        raise ValueError('Invalid endpoint features')
    matrix = features[..., PROJECTION_START:PROJECTION_START + 9].reshape(features.shape[:-1] + (3, 3))
    matrix = (matrix + matrix.swapaxes(-1, -2)) * .5
    gains, basis = np.linalg.eigh(matrix)
    if np.any(gains < -1e-5) or np.any(gains > 1 + 1e-5):
        raise ValueError('Geometry gains outside [0,1]')
    gains = np.clip(gains, 0, 1)
    # The stored float32 frame transform can leave O(1e-8) identity errors.
    gains = np.where(np.abs(gains - 1) <= 1e-6, 1., gains)
    gains = np.where(np.abs(gains) <= 1e-6, 0., gains)
    valid = features[..., VALID_INDEX] > .5
    return gains, basis, valid


def restrict_body_residual(residual_body, last_features):
    residual = np.asarray(residual_body, dtype=np.float64)
    gains, basis, valid = geometry(last_features)
    if residual.shape != gains.shape or not np.isfinite(residual).all():
        raise ValueError('Residual/geometry shape or values invalid')
    weights = (1 - gains) * valid[..., None]
    weak_matrix = (basis * weights[..., None, :]) @ basis.swapaxes(-1, -2)
    return np.einsum('...ij,...j->...i', weak_matrix, residual)
