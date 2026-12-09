"""One causal feature implementation shared by preprocessing and live inference.

World means FAST-LIO camera_init. R maps IMU/body vectors into that world.
IMU: angular velocity rad/s, specific force m/s², both in IMU/body frame.
No positions, timestamps, truth, trajectory IDs or true sensor parameters enter X.
"""
import numpy as np
from scipy.spatial.transform import Rotation

FEATURE_NAMES = (
    ['gyro_' + a for a in 'xyz'] + ['specific_force_' + a for a in 'xyz']
    + ['velocity_body_' + a for a in 'xyz']
    + ['relative_rotation_%d%d' % (i, j) for i in range(3) for j in range(3)]
    + ['gyro_bias_' + a for a in 'xyz'] + ['acc_bias_' + a for a in 'xyz']
    + ['gravity_body_' + a for a in 'xyz']
    + ['projection_body_%d%d' % (i, j) for i in range(3) for j in range(3)]
    + ['geometry_valid', 'geometry_ratio']
)


def validate_series(t, values):
    if len(t) == 0 or len(t) != len(values):
        raise ValueError('Empty or mismatched time series')
    if not np.isfinite(t).all() or not np.isfinite(values).all():
        raise ValueError('Nonfinite time series')
    if np.any(np.diff(t) <= 0):
        raise ValueError('Timestamps must be strictly increasing; split clock resets into new trajectories')


def causal_indices(t, grid, max_age):
    indices = np.searchsorted(t, grid, side='right') - 1
    if np.any(indices < 0) or np.any(grid - t[np.maximum(indices, 0)] > max_age):
        raise ValueError('Window has missing, stale or insufficient causal history')
    return indices


def build_window(imu_t, imu, state_t, state, end, config):
    """state columns: p(3), q_xyzw(4), v_world(3), bg(3), ba(3),
    gravity_world(3), world_projection row-major(9), geometry_valid(1), ratio(1).
    History uses previous-sample hold, never interpolation from future inputs.
    """
    count = int(config['samples'])
    if count < 2 or config['rate_hz'] <= 0:
        raise ValueError('Window requires samples>=2 and rate_hz>0')
    grid = end - np.arange(count - 1, -1, -1) / config['rate_hz']
    ii = causal_indices(imu_t, grid, config['max_imu_age_s'])
    si = causal_indices(state_t, grid, config['max_state_age_s'])
    s = state[si]
    r = Rotation.from_quat(s[:, 3:7]).as_matrix()
    rt = r.transpose(0, 2, 1)
    relative = np.einsum('ij,njk->nik', r[-1].T, r)
    body = lambda vector: np.einsum('nij,nj->ni', rt, vector)
    projector = rt @ s[:, 19:28].reshape(-1, 3, 3) @ r
    x = np.concatenate((imu[ii], body(s[:, 7:10]), relative.reshape(-1, 9),
                        s[:, 10:16], body(s[:, 16:19]), projector.reshape(-1, 9),
                        s[:, 28:30]), axis=1)
    if x.shape != (count, len(FEATURE_NAMES)) or not np.isfinite(x).all():
        raise ValueError('Invalid feature shape or values')
    return x.astype(np.float32), r[-1]
