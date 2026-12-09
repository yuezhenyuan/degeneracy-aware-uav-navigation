"""Explicit sensor recording only; does not launch or change a simulation."""
import signal
import subprocess
from pathlib import Path
from ..common import new_directory, read_json, sha256, write_json

CORE_FILES = [
    'src/FAST_LIO/include/degeneracy/geometry.hpp',
    'src/FAST_LIO/include/degeneracy/filter.hpp',
    'src/FAST_LIO/include/IKFoM_toolkit/esekfom/esekfom.hpp',
    'src/FAST_LIO/src/laserMapping.cpp',
    'src/FAST_LIO/src/IMU_Processing.hpp',
]


def fingerprint(workspace, config):
    workspace = Path(workspace).resolve()
    paths = list(dict.fromkeys(CORE_FILES + config['estimator']['files']))
    binary = config['estimator']['binary']
    return {'source_sha256': {p: sha256(workspace / p) for p in paths},
            'binary_sha256': sha256(workspace / binary), 'binary': binary}


def freeze(workspace, config_path, output):
    config = read_json(config_path)
    out = Path(output)
    if out.exists():
        raise FileExistsError(out)
    value = fingerprint(workspace, config)
    value['commit'] = subprocess.check_output(['git', '-C', str(workspace), 'rev-parse', 'HEAD'], text=True).strip()
    value['config_sha256'] = sha256(config_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, value)


def record(workspace, config_path, lock_path, metadata_path, output, seconds):
    config, lock, metadata = map(read_json, (config_path, lock_path, metadata_path))
    for key in ('trajectory_id', 'group_id', 'trajectory', 'sensor', 'seed', 'evaluation_axis_world'):
        if key not in metadata:
            raise ValueError('Missing trajectory metadata: ' + key)
    if seconds <= 0:
        raise ValueError('Recording duration must be positive')
    actual = fingerprint(workspace, config)
    if any(actual[k] != lock[k] for k in actual) or sha256(config_path) != lock['config_sha256']:
        raise ValueError('Frozen estimator/config changed; use a separate dataset version')
    # Snapshot actual live ROS parameters; verify requested parameters, not defaults.
    import rospy
    rospy.init_node('learning_data_record', anonymous=True, disable_signals=True)
    parameters = rospy.get_param('/')
    for name, expected in config['estimator']['required_ros_params'].items():
        if rospy.get_param(name) != expected:
            raise ValueError('Live estimator parameter differs: ' + name)
    sensor = rospy.get_param(config['sensor_ros_param'])
    if sensor['profile'] != metadata['sensor']['profile'] or sensor['seed'] != metadata['seed']:
        raise ValueError('Declared sensor profile/seed differs from live sensor')
    directory = new_directory(output)
    write_json(directory / 'manifest.json', dict(schema_version=1, metadata=metadata,
               estimator_lock=lock, config=config, actual_sensor=sensor,
               runtime_parameters=parameters))
    topics = list(dict.fromkeys(config['topics'].values()))
    command = ['rosbag', 'record', '--duration=' + str(seconds), '-O', str(directory / 'sensors.bag')] + topics
    process = subprocess.Popen(command)
    try:
        code = process.wait()
    except KeyboardInterrupt:
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
        process.wait()
        raise
    write_json(directory / 'recording_status.json', {'returncode': code})
    if code:
        raise RuntimeError('rosbag failed; inspect preserved output')
