"""Convert one bag into one trajectory; truth is read only by this offline path."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from ..common import new_directory, read_json, sha256, write_json
from .features import FEATURE_NAMES, build_window, validate_series
from .ros_messages import audit_values, imu_row, odom_row, state_row


def export(recording, output):
    import rosbag
    recording = Path(recording)
    manifest = read_json(recording / 'manifest.json')
    c = manifest['config']
    topics = c['topics']
    streams = {key: [] for key in ('imu', 'odom', 'audit', 'truth')}
    expected_frames = c['frames']
    bag_path = recording / 'sensors.bag'
    audits = []
    with rosbag.Bag(str(bag_path)) as bag:
        lookup = {topics[key]: key for key in streams}
        for topic, msg, _ in bag.read_messages(topics=list(lookup)):
            key = lookup[topic]
            stamp = msg.header.stamp.to_nsec()
            if key != 'audit' and msg.header.frame_id != expected_frames[key]:
                raise ValueError('Unexpected %s frame: %s' % (key, msg.header.frame_id))
            value = audit_values(msg) if key == 'audit' else imu_row(msg) if key == 'imu' else odom_row(msg)
            streams[key].append((stamp, value))
            if key == 'audit':
                audits.append({'stamp_ns': stamp, 'values': value})
    for key, stream in streams.items():
        if not stream or any(b[0] <= a[0] for a, b in zip(stream, stream[1:])):
            raise ValueError('Missing/duplicate/reversed stamps in ' + key)
    expected_imu = manifest.get('received_input_counts', {}).get('imu')
    if expected_imu is not None and len(streams['imu']) != expected_imu:
        raise ValueError('Exported IMU count differs from verified replay input')
    odom = dict(streams['odom'])
    paired = [(stamp, state_row(odom[stamp], values)) for stamp, values in streams['audit'] if stamp in odom]
    if not paired:
        raise ValueError('No exact scan-time audit/odometry pairs')
    origin_ns = min(streams['imu'][0][0], paired[0][0], streams['truth'][0][0])
    times = lambda stream: np.array([(t - origin_ns) * 1e-9 for t, _ in stream], dtype=np.float64)
    imu_t, state_t, truth_t = times(streams['imu']), times(paired), times(streams['truth'])
    imu = np.array([v for _, v in streams['imu']])
    state = np.array([v for _, v in paired])
    truth = np.array([v for _, v in streams['truth']])
    transform = c['truth_to_estimate']
    rotation = Rotation.from_quat(transform['rotation_xyzw']).as_matrix()
    truth[:, :3] = truth[:, :3] @ rotation.T + np.array(transform['translation_m'])
    truth[:, 3:7] = (Rotation.from_matrix(rotation) * Rotation.from_quat(truth[:, 3:7])).as_quat()
    truth[:, 7:10] = truth[:, 7:10] @ rotation.T
    directory = new_directory(output)
    np.savez_compressed(directory / 'streams.npz', imu_t=imu_t, imu=imu,
                        state_t=state_t, state=state, truth_t=truth_t, truth=truth)
    manifest.update(origin_ns=origin_ns, bag_sha256=sha256(bag_path),
                    paired_scans=len(paired), unpaired_audits=len(streams['audit']) - len(paired))
    write_json(directory / 'manifest.json', manifest)
    with (directory / 'audit.jsonl').open('w') as stream:
        import json
        for item in audits:
            stream.write(json.dumps(item, allow_nan=False) + '\n')


def prepare(trajectory, output):
    trajectory = Path(trajectory)
    manifest = read_json(trajectory / 'manifest.json')
    c = manifest['config']['window']
    if not isinstance(c['stride_scans'], int) or c['stride_scans'] < 1:
        raise ValueError('stride_scans must be a positive integer')
    with np.load(trajectory / 'streams.npz', allow_pickle=False) as data:
        d = {key: data[key] for key in data.files}
    for name in ('imu', 'state', 'truth'):
        validate_series(d[name + '_t'], d[name])
    records = {key: [] for key in ('x', 'y', 't', 'rotation', 'position', 'velocity',
                                  'truth_position', 'truth_velocity', 'weak_direction', 'geometry_valid', 'gain_min')}
    skipped = 0
    for index in range(0, len(d['state_t']), c['stride_scans']):
        t = d['state_t'][index]
        j = np.searchsorted(d['truth_t'], t)
        if j == 0 or j == len(d['truth_t']) or d['truth_t'][j] - d['truth_t'][j - 1] > c['max_truth_gap_s']:
            skipped += 1
            continue
        try:
            x, rotation = build_window(d['imu_t'], d['imu'], d['state_t'], d['state'], t, c)
        except ValueError:
            skipped += 1
            continue
        alpha = (t - d['truth_t'][j - 1]) / (d['truth_t'][j] - d['truth_t'][j - 1])
        truth = (1 - alpha) * d['truth'][j - 1] + alpha * d['truth'][j]
        state = d['state'][index]
        projector = state[19:28].reshape(3, 3)
        gains, axes = np.linalg.eigh((projector + projector.T) * .5)
        values = dict(x=x, y=rotation.T @ (truth[7:10] - state[7:10]), t=t,
                      rotation=rotation, position=state[:3], velocity=state[7:10],
                      truth_position=truth[:3], truth_velocity=truth[7:10],
                      weak_direction=axes[:, 0], geometry_valid=state[28], gain_min=gains[0])
        for key in records:
            records[key].append(values[key])
    if not records['x']:
        raise ValueError('No valid windows; check history, topic stamps, frames and tolerances')
    directory = new_directory(output)
    # Keep large windows memory-mappable; small labels/metrics stay compressed.
    np.save(directory / 'x.npy', np.asarray(records.pop('x')), allow_pickle=False)
    np.savez_compressed(directory / 'windows.npz', **{k: np.asarray(v) for k, v in records.items()})
    manifest.update(feature_names=FEATURE_NAMES, valid_windows=len(records['t']), skipped_windows=skipped,
                    streams_sha256=sha256(trajectory / 'streams.npz'))
    write_json(directory / 'manifest.json', manifest)
