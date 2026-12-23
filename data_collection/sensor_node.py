"""Acquisition adapter around existing Lidar/Scene/ImuErrorModel.

Prescribed kinematics, not a dynamics/controller experiment. Truth drives ONLY
the shared renderer, display and offline labels. FAST-LIO receives IMU+LiDAR.
"""
import argparse
import json
import math
import sys
import threading
from .common import WORKSPACE, read
from .motion import sample


def run(spec_path, visualize=False):
    import numpy as np
    import rospy
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Imu
    from std_msgs.msg import Float64, String
    from std_srvs.srv import Trigger, TriggerResponse
    sys.path.insert(0, str(WORKSPACE / 'src/lidar_nav_sim/scripts'))
    from corridor_sim import Lidar, Scene, ImuErrorModel, yaw_profile, body_specific_force
    specification = read(spec_path)
    run = specification['run']
    m, scene, noise = run['motion'], run['scene'], run['noise']
    rospy.init_node('collection_sensor')
    for key in ('length', 'width', 'spacing', 'pillars', 'pillar_start', 'pillar_end'):
        rospy.set_param('~' + key, scene[key])
    rospy.set_param('~heading_degrees', m['heading_degrees'])
    rospy.set_param('/experiment/scene', dict(scene, heading_degrees=m['heading_degrees']))
    rospy.set_param('/experiment/trajectory', dict(distance=m['distance_m'], duration=m['duration_s'], dwell=m['dwell_s'], heading_degrees=m['heading_degrees']))
    rospy.set_param('/experiment/yaw', dict(mode='turn' if m['yaw']['degrees'] else 'none', **m['yaw']))
    model = ImuErrorModel('noisy_bias', noise['seed'])
    model.settings.update({k: noise[k] for k in ('profile', 'acc_sigma', 'gyro_sigma', 'acc_rw', 'gyro_rw', 'acc_bias', 'gyro_bias')})
    model.settings['bias_seed'] = noise['bias_seed']
    model.acc_bias = np.array(noise['acc_bias'], dtype=float)
    model.gyro_bias = np.array(noise['gyro_bias'], dtype=float)
    rospy.set_param('/experiment/imu_model', model.settings)
    gt_pub = rospy.Publisher('/sim/ground_truth', Odometry, queue_size=100)
    imu_pub = rospy.Publisher('/sim/imu', Imu, queue_size=1000)
    elapsed_pub = rospy.Publisher('/sim/probe_elapsed', Float64, queue_size=5)
    status_pub = rospy.Publisher('/collection/status', String, queue_size=20, latch=True)
    lock = threading.Lock()
    state = dict(start=None, last_stamp=None, last_status=0.)
    yaw_axis = math.radians(m['heading_degrees'])
    direction = np.array([math.cos(yaw_axis), math.sin(yaw_axis), 0.])
    initial = np.array([-math.sin(yaw_axis) * m['initial_lateral_m'],
                        math.cos(yaw_axis) * m['initial_lateral_m'], m['initial_height_m']])

    def start(_request):
        with lock:
            if state['start'] is None:
                state['start'] = rospy.Time.now()
                rospy.set_param('/experiment/probe_start', state['start'].to_sec())
                return TriggerResponse(success=True, message='Motion started after recorder/estimator readiness')
            return TriggerResponse(success=False, message='Motion already started')

    rospy.Service('/collection/start_motion', Trigger, start)
    # Existing renderer subscribes only to this truth stream and publishes the
    # unchanged /sim/lidar layout and timestamps. No second raycasting system.
    components = [Lidar()]
    if visualize:
        components.append(Scene())

    def tick(_event):
        with lock:
            now = rospy.Time.now()
            elapsed = -1. if state['start'] is None else (now - state['start']).to_sec()
            distance, velocity, acceleration = sample(m, elapsed)
            turn = m['yaw']
            yaw, yaw_rate = yaw_profile(elapsed, turn['degrees'], turn['start_s'], turn['duration_s'])
            force = body_specific_force(acceleration, yaw, yaw_axis)
            dt = .005 if state['last_stamp'] is None else (now - state['last_stamp']).to_sec()
            if dt < 0:
                raise RuntimeError('ROS clock went backwards')
            measured_force, omega = model.measure(force, [0, 0, yaw_rate], dt)
            state['last_stamp'] = now
            p, v = initial + distance * direction, velocity * direction
            gt = Odometry()
            gt.header.stamp, gt.header.frame_id, gt.child_frame_id = now, 'world', 'sim_probe'
            gt.pose.pose.position.x, gt.pose.pose.position.y, gt.pose.pose.position.z = map(float, p)
            gt.pose.pose.orientation.z, gt.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
            gt.twist.twist.linear.x, gt.twist.twist.linear.y, gt.twist.twist.linear.z = map(float, v)
            gt.twist.twist.angular.z = yaw_rate
            imu = Imu()
            imu.header.stamp, imu.header.frame_id = now, 'sim_probe'
            imu.orientation.w = 1.
            imu.orientation_covariance = [-1.] + [0.] * 8
            imu.angular_velocity.x, imu.angular_velocity.y, imu.angular_velocity.z = map(float, omega)
            imu.linear_acceleration.x, imu.linear_acceleration.y, imu.linear_acceleration.z = map(float, measured_force)
            imu.angular_velocity_covariance = (np.eye(3) * noise['gyro_sigma']**2).ravel().tolist()
            imu.linear_acceleration_covariance = (np.eye(3) * noise['acc_sigma']**2).ravel().tolist()
            gt_pub.publish(gt)
            imu_pub.publish(imu)
            elapsed_pub.publish(Float64(elapsed))
            if now.to_sec() - state['last_status'] >= .2:
                done = elapsed >= m['dwell_s'] + m['duration_s'] + m['post_dwell_s']
                status_pub.publish(String(json.dumps(dict(run_id=run['run_id'], stamp_ns=now.to_nsec(),
                    motion_start_stamp_ns=None if state['start'] is None else state['start'].to_nsec(),
                    elapsed_s=elapsed, done=done, phase='initialization' if elapsed < 0 else 'complete' if done else 'motion',
                    true_acc_bias=model.acc_bias.tolist(), true_gyro_bias=model.gyro_bias.tolist()))))
                state['last_status'] = now.to_sec()

    rospy.Timer(rospy.Duration(.005), tick)
    rospy.spin()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--spec', required=True)
    parser.add_argument('--visualize', action='store_true')
    args = parser.parse_args()
    run(args.spec, args.visualize)
