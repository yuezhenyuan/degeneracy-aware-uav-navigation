"""LiDAR-rate shadow velocity output. No truth, TF, odometry or planner writes."""
import threading
import time
from collections import deque
import numpy as np
from ..common import read_json
from ..data.features import build_window
from ..data.recording import fingerprint
from ..data.ros_messages import audit_values, imu_row, odom_row, state_row
from .predictor import Predictor
from .direction import restrict_body_residual


def run(checkpoint, config_path, workspace, device='cpu', compensation_mode='raw'):
    if compensation_mode not in ('raw', 'weak'):
        raise ValueError('Unknown compensation mode')
    import rospy
    from sensor_msgs.msg import Imu
    from nav_msgs.msg import Odometry
    from diagnostic_msgs.msg import DiagnosticArray
    from geometry_msgs.msg import TwistStamped
    from std_msgs.msg import String

    c = read_json(config_path)
    predictor = Predictor(checkpoint, device)
    model = predictor.checkpoint
    actual = fingerprint(workspace, c)
    if any(actual[k] != model['estimator_lock'][k] for k in actual) or c['window'] != model['window']:
        raise ValueError('Runtime estimator/window does not match checkpoint')
    if c['estimator']['required_ros_params'] != model['required_ros_params']:
        raise ValueError('Runtime parameter contract differs from checkpoint')
    rospy.init_node('learning_velocity_shadow')
    for name, expected in model['required_ros_params'].items():
        if rospy.get_param(name) != expected:
            raise ValueError('Unexpected live estimator parameter: ' + name)
    pub = rospy.Publisher('/learning_compensation/velocity', TwistStamped, queue_size=5)
    latency = rospy.Publisher('/learning_compensation/inference_status', String, queue_size=5)
    lock = threading.RLock()
    imu_history, states = deque(maxlen=10000), deque(maxlen=2000)
    pending_odom, pending_audit = {}, {}
    latest = {'published': -1, 'imu_received': 0., 'state_received': 0.}

    def reset():
        imu_history.clear()
        states.clear()
        pending_odom.clear()
        pending_audit.clear()
        latest.update(published=-1, imu_received=0., state_received=0.)
        rospy.logwarn('Time reset: cleared learning window, waiting for fresh history')

    def imu_callback(msg):
        with lock:
            if msg.header.frame_id != c['frames']['imu']:
                rospy.logerr_throttle(2, 'Unexpected IMU frame; withholding learning output')
                return
            stamp = msg.header.stamp.to_nsec()
            if imu_history and stamp <= imu_history[-1][0]:
                reset()
            imu_history.append((stamp, imu_row(msg)))
            latest['imu_received'] = time.monotonic()

    def state_callback(msg, kind):
        with lock:
            stamp = msg.header.stamp.to_nsec()
            if kind == 'odom':
                if msg.header.frame_id != c['frames']['odom']:
                    rospy.logerr_throttle(2, 'Unexpected odometry frame; withholding learning output')
                    return
                pending_odom[stamp] = msg
            else:
                pending_audit[stamp] = msg
            for stamp in sorted(set(pending_odom) & set(pending_audit)):
                odom, audit = pending_odom.pop(stamp), pending_audit.pop(stamp)
                if states and stamp <= states[-1][0]:
                    reset()
                    return
                try:
                    row = state_row(odom_row(odom), audit_values(audit))
                except (KeyError, ValueError) as error:
                    rospy.logerr_throttle(2, 'Invalid audit/odometry pair: %s', str(error))
                    continue
                states.append((stamp, row))
                latest['state_received'] = time.monotonic()
            for pending in (pending_odom, pending_audit):
                while len(pending) > 20:
                    del pending[min(pending)]

    def tick(_event):
        with lock:
            if not states or not imu_history:
                return
            stamp = states[-1][0]
            if stamp <= latest['published'] or time.monotonic() - min(latest['imu_received'], latest['state_received']) > .5:
                return
            origin = imu_history[0][0]
            it = np.array([(s - origin) * 1e-9 for s, _ in imu_history])
            st = np.array([(s - origin) * 1e-9 for s, _ in states])
            try:
                start = time.perf_counter()
                x, rotation = build_window(it, np.array([v for _, v in imu_history]), st,
                                           np.array([v for _, v in states]), (stamp - origin) * 1e-9, c['window'])
                residual_body = predictor.predict(x[None])[0]
                if compensation_mode == 'weak':
                    residual_body = restrict_body_residual(residual_body, x[-1])
                delta = rotation @ residual_body
                # Reject implausible output rather than silently clipping it.
                if np.linalg.norm(delta) > c['runtime']['max_residual_mps']:
                    raise ValueError('Residual exceeds configured output bound')
                velocity = np.array(states[-1][1][7:10]) + delta
                msg = TwistStamped()
                msg.header.stamp = rospy.Time(stamp // 1000000000, stamp % 1000000000)
                msg.header.frame_id = c['frames']['odom']
                msg.twist.linear.x, msg.twist.linear.y, msg.twist.linear.z = map(float, velocity)
                pub.publish(msg)
                import json
                latency.publish(json.dumps({'stamp_ns': stamp, 'compensation_mode': compensation_mode, 'feature_and_inference_ms': 1000 * (time.perf_counter() - start)}))
                latest['published'] = stamp
            except (ValueError, FloatingPointError) as error:
                rospy.logwarn_throttle(2, 'Learning output withheld: %s', str(error))

    rospy.Subscriber(c['topics']['imu'], Imu, imu_callback, queue_size=2000)
    rospy.Subscriber(c['topics']['odom'], Odometry, lambda m: state_callback(m, 'odom'), queue_size=100)
    rospy.Subscriber(c['topics']['audit'], DiagnosticArray, lambda m: state_callback(m, 'audit'), queue_size=100)
    rospy.Timer(rospy.Duration(.02), tick)
    rospy.spin()
