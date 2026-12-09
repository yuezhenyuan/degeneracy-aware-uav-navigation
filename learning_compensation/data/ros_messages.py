"""ROS message adapters without importing ROS, usable offline and online."""
import numpy as np


def vector(value):
    return [value.x, value.y, value.z]


def imu_row(message):
    return vector(message.angular_velocity) + vector(message.linear_acceleration)


def odom_row(message):
    pose = message.pose.pose
    q = pose.orientation
    # Existing FAST-LIO and simulator publish linear twist in their WORLD frame,
    # despite Odometry.child_frame_id. Do not silently apply standard body twist.
    return vector(pose.position) + [q.x, q.y, q.z, q.w] + vector(message.twist.twist.linear)


def audit_values(message):
    for status in message.status:
        if status.name == 'fast_lio/update_audit':
            return {item.key: float(item.value) for item in status.values}
    raise ValueError('Missing fast_lio/update_audit status')


def state_row(odom, audit):
    tail = [audit['post_' + name + '_' + str(i)]
            for name in ('gyro_bias', 'acc_bias', 'gravity') for i in range(3)]
    tail += [audit['world_projection_%d_%d' % (i, j)] for i in range(3) for j in range(3)]
    tail += [audit['scan_geometry_valid'], audit['scan_ratio']]
    # Audit and odometry must describe the same posterior and coordinate frame.
    for key, values in [('position', odom[:3]), ('velocity', odom[7:10])]:
        expected = [audit['post_%s_%d' % (key, i)] for i in range(3)]
        if not np.allclose(expected, values, atol=1e-6, rtol=1e-6):
            raise ValueError('Audit/odometry state mismatch')
    return odom + tail
