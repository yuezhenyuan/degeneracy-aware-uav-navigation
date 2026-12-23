"""Offline bag integrity/kinematic checks, never an accuracy rejection rule."""
import json
import math
from pathlib import Path
from .common import read, write
from .motion import sample, yaw_state


def classify(sensor_ok, motion_ok, localization_ok):
    if not sensor_ok:
        return 'collection_damaged'
    if not motion_ok:
        return 'motion_execution_failed'
    return 'accepted' if localization_ok else 'complete_localization_failed'


def timeline(stamps, maximum_gap_ns):
    issues = []
    for a, b in zip(stamps, stamps[1:]):
        if b <= a:
            issues.append(dict(start_ns=a, end_ns=b, reason='non_monotonic_stamp'))
        elif b - a > maximum_gap_ns:
            issues.append(dict(start_ns=a, end_ns=b, reason='timestamp_gap'))
    return issues


def inspect(directory, spec, execution):
    import numpy as np
    import rosbag
    from learning_compensation.data.ros_messages import imu_row, odom_row, audit_values, state_row
    directory = Path(directory)
    configuration = spec['settings']['acceptance']
    topics = spec['config']['topics']
    timestamps = {k: [] for k in ('imu', 'lidar', 'truth', 'odom', 'audit')}
    bad = {k: [] for k in timestamps}
    odom, audits, truth, statuses = {}, {}, [], []
    truth_yaw_rates, status_errors = {}, []
    lookup = {v: k for k, v in topics.items()}
    errors = []
    if list(directory.glob('*.bag.active')):
        errors.append('unclosed_bag_active')
    try:
        with rosbag.Bag(str(directory / 'sensors.bag')) as bag:
            # Iteration reads complete chunks, not just the bag index.
            for topic, message, bag_stamp in bag.read_messages():
                if topic == '/collection/status':
                    try:
                        statuses.append(json.loads(message.data))
                    except (ValueError, TypeError) as error:
                        status_errors.append(str(error))
                    continue
                key = lookup.get(topic)
                if key not in timestamps:
                    continue
                stamp = message.header.stamp.to_nsec()
                timestamps[key].append(stamp)
                if key == 'lidar':
                    if message.header.frame_id!='sim_lidar':
                        raise ValueError('Unexpected shared-renderer LiDAR frame')
                    offsets = {f.name: f.offset for f in message.fields}
                    if message.height != 1 or message.point_step != 16 or message.is_bigendian or any(offsets.get(k) != i * 4 for i, k in enumerate(('x', 'y', 'z'))):
                        raise ValueError('Unexpected renderer point format')
                    points = np.frombuffer(message.data, dtype='<f4').reshape(-1, 4)
                    finite = points.shape[0] == message.width and len(points) > 0 and np.isfinite(points).all()
                else:
                    if key == 'imu':
                        values = imu_row(message)
                    elif key == 'audit':
                        try:
                            values = audit_values(message)
                        except (ValueError, KeyError) as error:
                            bad[key].append(dict(stamp_ns=stamp, reason='invalid_audit: '+str(error)))
                            continue
                        audits[stamp] = values
                        values = list(values.values())
                    else:
                        values = odom_row(message)
                        finite_quaternion = abs(np.linalg.norm(values[3:7]) - 1) <= .001
                        if key == 'odom':
                            odom[stamp] = values
                        else:
                            truth.append((stamp, values))
                            truth_yaw_rates[stamp] = message.twist.twist.angular.z
                        if not finite_quaternion:
                            bad[key].append(dict(stamp_ns=stamp, reason='invalid_quaternion'))
                    finite = np.isfinite(values).all()
                    expected_frame = spec['config']['frames'].get(key)
                    if expected_frame and message.header.frame_id != expected_frame:
                        bad[key].append(dict(stamp_ns=stamp, reason='unexpected_frame'))
                if not finite:
                    bad[key].append(dict(stamp_ns=stamp, reason='nonfinite_or_empty_message'))
    except Exception as error:
        errors.append('bag_read_error: ' + str(error))
    limits = {'imu': configuration['max_imu_gap_s'], 'lidar': configuration['max_lidar_gap_s'],
              'truth': configuration['max_truth_gap_s'], 'odom': configuration['max_state_gap_s'], 'audit': configuration['max_state_gap_s']}
    statistics, invalid = {}, []
    for key, stamps in timestamps.items():
        issues = timeline(stamps, limits[key] * 1e9)
        duration = (stamps[-1] - stamps[0]) * 1e-9 if len(stamps) > 1 else 0.
        expected_rate = 10 if key in ('lidar', 'odom', 'audit') else 200
        too_few = duration <= 0 or len(stamps) < duration * expected_rate * configuration['min_rate_fraction']
        if too_few:
            issues.append(dict(reason='missing_or_insufficient_count'))
        statistics[key] = dict(count=len(stamps), duration_s=duration,
                               finite_and_frames_ok=not bad[key], timeline_ok=not issues)
        invalid += [dict(topic=topics[key], **item) for item in issues + bad[key]]
    sensor_ok = not errors and all(statistics[k]['finite_and_frames_ok'] and statistics[k]['timeline_ok'] for k in ('imu', 'lidar', 'truth'))
    m = spec['run']['motion']
    starts = {s['motion_start_stamp_ns'] for s in statuses if s.get('motion_start_stamp_ns') is not None}
    motion_ok = len(starts) == 1 and any(s.get('done') for s in statuses) and not status_errors
    motion_errors = {}
    if motion_ok and truth:
        start = next(iter(starts))
        angle = math.radians(m['heading_degrees'])
        axis = np.array([math.cos(angle), math.sin(angle), 0.])
        initial = np.array([-math.sin(angle) * m['initial_lateral_m'], math.cos(angle) * m['initial_lateral_m'], m['initial_height_m']])
        max_p = max_v = max_yaw = max_rate = 0.
        for stamp, values in truth:
            p, v, _ = sample(m, (stamp - start) * 1e-9)
            max_p = max(max_p, float(np.linalg.norm(np.array(values[:3]) - initial - p * axis)))
            max_v = max(max_v, float(np.linalg.norm(np.array(values[7:10]) - v * axis)))
            angle_expected, rate_expected = yaw_state(m, (stamp - start)*1e-9)
            angle_actual = 2*math.atan2(values[5], values[6])
            max_yaw = max(max_yaw, abs(math.atan2(math.sin(angle_actual-angle_expected), math.cos(angle_actual-angle_expected))))
            max_rate = max(max_rate, abs(truth_yaw_rates[stamp]-rate_expected))
        motion_errors = dict(max_position_difference_m=max_p, max_velocity_difference_mps=max_v, max_yaw_difference_rad=max_yaw, max_yaw_rate_difference_radps=max_rate)
        motion_ok = max_p <= configuration['motion_position_tolerance_m'] and max_v <= configuration['motion_velocity_tolerance_mps'] and max_yaw <= 1e-5 and max_rate <= 1e-5
        # Require endpoint evidence beyond the actual motion, not only a status.
        motion_ok = motion_ok and (truth[-1][0] - start) * 1e-9 >= m['dwell_s'] + m['duration_s'] + m['post_dwell_s'] - .25
    aligned = []
    geometry = dict(normal=0, degraded=0, recovering=0, invalid=0)
    for stamp in sorted(set(odom) & set(audits)):
        try:
            state = state_row(odom[stamp], audits[stamp])
            if not np.isfinite(state).all():
                raise ValueError('nonfinite posterior')
            if not truth or not truth[0][0] <= stamp <= truth[-1][0]:
                continue
            aligned.append((stamp, state))
            a = audits[stamp]
            gains = [a['scan_gain_' + str(i)] for i in range(3)]
            phase = 'invalid' if a['scan_geometry_valid'] < .5 else 'recovering' if any(1e-6 < g < 1 - 1e-6 for g in gains) else 'degraded' if min(gains) < .99 else 'normal'
            geometry[phase] += 1
            if phase == 'invalid':
                invalid.append(dict(topic=topics['audit'], stamp_ns=stamp, reason='geometry_invalid_requires_explicit_segment_review'))
        except (KeyError, ValueError) as error:
            invalid.append(dict(topic=topics['audit'], stamp_ns=stamp, reason='invalid_aligned_state: ' + str(error)))
    aligned_fraction = len(aligned) / max(1, len(timestamps['lidar']))
    localization_ok = all(statistics[k]['finite_and_frames_ok'] and statistics[k]['timeline_ok'] for k in ('odom', 'audit'))
    localization_ok = localization_ok and len(aligned) >= configuration['min_aligned_frames'] and aligned_fraction >= configuration['min_aligned_fraction'] and not execution.get('localization_events')
    last_scan_processed = bool(timestamps['lidar'] and timestamps['audit'] and timestamps['audit'][-1] >= timestamps['lidar'][-1])
    localization_ok = localization_ok and last_scan_processed
    if execution.get('interrupted'):
        motion_ok = False
    if execution.get('sensor_error'):
        sensor_ok = False
    # No accuracy threshold: a large finite error remains useful training data.
    rmse = None
    if aligned and len(truth) > 1 and not bad['truth']:
        base = truth[0][0]
        tt = np.array([(t - base) * 1e-9 for t, _ in truth])
        tp = np.array([v[:3] for _, v in truth])
        transform = np.array(spec['config']['truth_to_estimate']['translation_m'])
        errors_p = []
        for t, state in aligned:
            actual = np.array([np.interp((t - base) * 1e-9, tt, tp[:, i]) for i in range(3)]) + transform
            errors_p.append(np.array(state[:3]) - actual)
        rmse = float(np.sqrt(np.mean(np.sum(np.array(errors_p)**2, axis=1))))
        if not math.isfinite(rmse):
            rmse = None
    coverage_warnings=[]
    kind=spec['run']['scene']['kind']
    if kind!='pillars' and not geometry['degraded']:
        coverage_warnings.append('no_online_degraded_frames_detected')
    if kind in ('mixed','turn_mixed') and (not geometry['normal'] or not geometry['recovering']):
        coverage_warnings.append('normal_or_recovery_geometry_not_observed')
    result = dict(status=classify(sensor_ok, motion_ok, localization_ok), sensor_integrity_ok=sensor_ok,
                  motion_execution_ok=motion_ok, localization_complete=localization_ok,
                  training_eligible=sensor_ok and motion_ok and localization_ok and not invalid,
                  statistics=statistics, aligned_frames=len(aligned), aligned_fraction=aligned_fraction, last_scan_processed=last_scan_processed,
                  geometry_frames=geometry, invalid_segments=invalid, motion_errors=motion_errors, motion_status_errors=status_errors,
                  position_rmse_m_offline_only=rmse, errors=errors, execution=execution, coverage_warnings=coverage_warnings,
                  accuracy_used_for_rejection=False)
    write(directory / 'acceptance.json', result)
    return result
