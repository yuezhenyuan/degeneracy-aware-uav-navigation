"""Replay an existing sensor bag through the frozen estimator, without truth use.

Reuses the workspace's isolated ROS session and EOF-drain implementation.
Records a new combined bag so the regular export/prepare path stays unchanged.
"""
import io
import hashlib
import sys
from pathlib import Path
from ..common import new_directory, read_json, sha256, write_json
from .recording import fingerprint


def replay(workspace, config_path, lock_path, sensor_bag, metadata_path, output, port=11581, rate=.75):
    import rosbag
    workspace = Path(workspace).resolve()
    config, lock, original = map(read_json, (config_path, lock_path, metadata_path))
    actual = fingerprint(workspace, config)
    if any(actual[k] != lock[k] for k in actual) or sha256(config_path) != lock['config_sha256']:
        raise ValueError('Frozen estimator/config changed')
    if not 0 < rate <= 1:
        raise ValueError('Replay rate must be in (0, 1]')
    for key in ('/experiment/imu_model', '/experiment/trajectory'):
        if key not in original:
            raise ValueError('Historical sensor metadata missing ' + key)
    directory = new_directory(output)
    # Import only here: other data commands need neither roslaunch nor a master.
    sys.path.insert(0, str(workspace / 'src/lidar_nav_sim/scripts'))
    from experiments import Session, TOPICS
    session = Session(directory, port)
    expected_count = dict(imu=0, lidar=0)
    hashes = {key: hashlib.sha256() for key in expected_count}
    target = None
    with rosbag.Bag(str(sensor_bag)) as bag:
        clock_end = bag.get_end_time()
        for topic, message, _ in bag.read_messages(topics=[config['topics']['imu'], config['topics']['lidar']]):
            key = 'imu' if topic == config['topics']['imu'] else 'lidar'
            expected_count[key] += 1
            buffer = io.BytesIO()
            message.serialize(buffer)
            hashes[key].update(buffer.getvalue())
            if key == 'lidar':
                target = message.header.stamp.to_sec()
    if target is None or not expected_count['imu']:
        raise ValueError('Missing IMU or LiDAR')
    try:
        session.start_master()
        session.set_param('/use_sim_time', True)
        for key, value in original.items():
            session.set_param(key, value)
        for key, value in config['estimator']['required_ros_params'].items():
            session.set_param(key, value)
        command = ['roslaunch', 'lidar_nav_sim', 'sensing.xml', 'renderer:=analytic',
                   'adaptive_gate:=true', 'reliable_updates:=false', 'imu_init_seconds:=2',
                   'debug_log_dir:=' + str(directory)]
        session.launch('estimator', command)
        session.wait(lambda: session.subscribed('/laserMapping', ['/sim/imu', '/sim/lidar']))
        parameters = session.master.getParam('/learning_replay', '/')[2]
        for key, expected in config['estimator']['required_ros_params'].items():
            response = session.master.getParam('/learning_replay', key)
            if response[0] != 1 or response[2] != expected:
                raise ValueError('Replay parameter mismatch: ' + key)
        session.set_param('/ablation/independent_audit', False)
        session.set_param('/ablation/playback_done', False)
        session.set_param('/ablation/last_audit_stamp', 0.)
        collector = session.collector(playback=True)
        session.wait(lambda: session.subscribed('/ablation_collector', TOPICS + ['/fast_lio/update_audit']))
        topics = list(config['topics'].values())
        recorder = session.launch('recorder', ['rosbag', 'record', '-O', str(directory / 'sensors.bag'),
                                               '__name:=learning_recorder'] + topics)
        session.wait(lambda: session.subscribed('/learning_recorder', topics), recorder)
        player = session.launch('player', ['rosbag', 'play', '--clock', '--hz=200', '--delay=2',
                                           '-r', str(rate), str(sensor_bag)])
        player.wait(timeout=300)
        if player.returncode:
            raise RuntimeError('Sensor playback failed')
        clock_code = '''import sys,time,rospy
from rosgraph_msgs.msg import Clock
rospy.init_node('learning_drain_clock',anonymous=True,disable_signals=True)
pub=rospy.Publisher('/clock',Clock,queue_size=1)
begin=time.monotonic();base=float(sys.argv[1])
while not rospy.is_shutdown():
 pub.publish(Clock(rospy.Time.from_sec(base+time.monotonic()-begin)))
 time.sleep(.005)
'''
        drain = session.launch('drain_clock', [sys.executable, '-c', clock_code, str(clock_end)])
        session.children.remove(drain)
        session.children.insert(1, drain)
        session.wait(lambda: session.master.getParam('/learning_replay', '/ablation/last_audit_stamp')[2] >= target - 1e-5, timeout=120)
        session.set_param('/ablation/playback_done', True)
        collector.wait(timeout=20)
        if collector.returncode:
            raise RuntimeError('Input audit failed')
        session.stop(recorder)
        with rosbag.Bag(str(directory / 'sensors.bag')) as recorded:
            info = recorded.get_type_and_topic_info().topics
            for key, count in expected_count.items():
                if info[config['topics'][key]].message_count != count:
                    raise ValueError('Combined output bag lost ' + key + ' messages')
        summary = read_json(directory / 'summary.json')
        input_hashes = {key: digest.hexdigest() for key, digest in hashes.items()}
        if summary['input_sha256'] != input_hashes or summary['counts']['imu'] != expected_count['imu'] or summary['counts']['scans'] != expected_count['lidar']:
            raise ValueError('Estimator did not receive identical complete sensor input')
        metadata = dict(trajectory_id=Path(output).name, group_id=original['/learning/group_id'],
                        trajectory=original['/experiment/trajectory'], sensor=original['/experiment/imu_model'],
                        seed=original['/experiment/imu_model']['seed'], evaluation_axis_world=original['/learning/evaluation_axis_world'])
        write_json(directory / 'manifest.json', dict(schema_version=1, metadata=metadata,
                   config=config, estimator_lock=lock, runtime_parameters=parameters,
                   actual_sensor=original['/experiment/imu_model'], original_metadata=original,
                   source_sensor_bag=str(Path(sensor_bag).resolve()), source_bag_sha256=sha256(sensor_bag),
                   received_input_sha256=input_hashes, received_input_counts=expected_count,
                   last_scan_processed=True))
    finally:
        session.close()
