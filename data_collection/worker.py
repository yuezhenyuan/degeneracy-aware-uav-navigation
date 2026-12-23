"""One isolated attempt per Python process, so rospy never changes masters."""
import argparse
import math
import os
import signal
import socket
import sys
import threading
import time
import xmlrpc.client
from pathlib import Path
from .common import WORKSPACE, read, write, file_hash
from .processes import Processes, descendant_of


class Transport(xmlrpc.client.Transport):
    def make_connection(self, host):
        connection = super().make_connection(host)
        connection.timeout = 2
        return connection


def execute(spec_path, visualize=False):
    spec_path = Path(spec_path).resolve()
    directory, spec = spec_path.parent, read(spec_path)
    settings, config = spec['settings'], spec['config']
    policy = settings['runtime']
    from learning_compensation.data.recording import fingerprint
    if fingerprint(WORKSPACE, config) != spec['provenance']['estimator']:
        raise RuntimeError('Frozen algorithm changed before attempt')
    if any(file_hash(WORKSPACE/name)!=expected for name,expected in spec['provenance']['collection_source_sha256'].items()):
        raise RuntimeError('Collector/sensor source changed before attempt')
    port = policy['master_port']
    uri = 'http://127.0.0.1:%d' % port
    env = dict(os.environ, ROS_MASTER_URI=uri, ROS_IP='127.0.0.1', ROS_HOSTNAME='localhost', ROS_NAMESPACE='/',
               ROS_LOG_DIR=str(directory / 'roslog'), OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1',
               PYTHONPATH=str(WORKSPACE) + os.pathsep + os.environ.get('PYTHONPATH', ''))
    processes = Processes(directory, env)
    master = xmlrpc.client.ServerProxy(uri, transport=Transport(), allow_none=True)
    execution = dict(interrupted=False, localization_events=[])
    begin = time.monotonic()

    def interrupted(_signum, _frame):
        raise InterruptedError('Operator requested safe stop')

    def wait(condition, timeout):
        deadline = min(time.monotonic() + timeout, begin + policy['startup_timeout_s'])
        while time.monotonic() < deadline:
            processes.capture_descendants()
            try:
                if condition():
                    return
            except (OSError, xmlrpc.client.Error):
                pass
            for role, process in processes.children.items():
                if process.poll() is not None:
                    raise RuntimeError(role + ' exited during initialization')
            time.sleep(.1)
        raise TimeoutError('Readiness timeout')

    signal.signal(signal.SIGINT, interrupted)
    signal.signal(signal.SIGTERM, interrupted)
    try:
        # This is the only module that starts ROS, and only reached via run.
        with socket.socket() as sock:
            if sock.connect_ex(('127.0.0.1', port)) == 0:
                raise RuntimeError('ROS master port became occupied; no existing task was modified')
        own_master = processes.launch('master', ['roscore', '-p', str(port)])

        def owned_master_ready():
            response = master.getPid('/collection_worker')
            return response[0] == 1 and descendant_of(response[2], own_master.pid)

        wait(owned_master_ready, 20)
        master.setParam('/collection_worker', '/use_sim_time', False)
        for key, value in config['estimator']['required_ros_params'].items():
            master.setParam('/collection_worker', key, value)
        recorder_topics = list(config['topics'].values()) + ['/collection/status']
        processes.launch('recorder', ['rosbag', 'record', '--quiet', '--buffsize=256', '-O', str(directory / 'sensors.bag'), '__name:=collection_recorder'] + recorder_topics)

        def subscribed(node, topics):
            subscribers = dict(master.getSystemState('/collection_worker')[2][1])
            return all(node in subscribers.get(t, []) for t in topics)

        wait(lambda: subscribed('/collection_recorder', recorder_topics), 15)
        (directory / 'lio').mkdir()
        processes.launch('estimator', ['roslaunch', 'lidar_nav_sim', 'sensing.xml', 'renderer:=analytic',
                         'adaptive_gate:=true', 'reliable_updates:=false', 'imu_init_seconds:=2',
                         'debug_log_dir:=' + str(directory / 'lio')])
        wait(lambda: subscribed('/laserMapping', ['/sim/imu', '/sim/lidar']), 20)
        subscribers = dict(master.getSystemState('/collection_worker')[2][1])
        if any('/laserMapping' in subscribers.get(topic, []) for topic in ['/sim/ground_truth', '/collection/status', '/sim/global_cloud']):
            raise RuntimeError('Forbidden truth/reference input to estimator')
        for key, expected in config['estimator']['required_ros_params'].items():
            response = master.getParam('/collection_worker', key)
            if response[0] != 1 or response[2] != expected:
                raise RuntimeError('Estimator parameter mismatch: ' + key)
        # Set before importing rospy so this process binds only to our master.
        os.environ.update(ROS_MASTER_URI=uri, ROS_IP='127.0.0.1', ROS_HOSTNAME='localhost', ROS_NAMESPACE='/')
        import rospy
        from sensor_msgs.msg import Imu, PointCloud2
        from nav_msgs.msg import Odometry
        from diagnostic_msgs.msg import DiagnosticArray
        from std_msgs.msg import String
        from std_srvs.srv import Trigger
        from learning_compensation.data.ros_messages import audit_values
        rospy.init_node('collection_monitor', disable_signals=True)
        watch, watch_lock = {}, threading.Lock()

        def receive(key, msg):
            with watch_lock:
                item = watch.setdefault(key, dict(count=0))
                item.update(count=item['count'] + 1, received=time.monotonic())
                if key == 'status':
                    item['value'] = __import__('json').loads(msg.data)
                else:
                    item['stamp'] = msg.header.stamp.to_sec()
                if key == 'audit':
                    a = audit_values(msg)
                    item['finite'] = all(math.isfinite(a.get('post_position_' + str(i), float('nan'))) for i in range(3))

        subscriptions = []
        for key, kind in [('imu', Imu), ('lidar', PointCloud2), ('truth', Odometry), ('odom', Odometry), ('audit', DiagnosticArray)]:
            subscriptions.append(rospy.Subscriber(config['topics'][key], kind, lambda msg, k=key: receive(k, msg), queue_size=1000))
        subscriptions.append(rospy.Subscriber('/collection/status', String, lambda msg: receive('status', msg), queue_size=20))
        sensor_command = [sys.executable, '-m', 'data_collection.sensor_node', '--spec', str(spec_path)]
        if visualize:
            sensor_command.append('--visualize')
        processes.launch('sensor', sensor_command)
        if visualize:
            initial = [-v for v in config['truth_to_estimate']['translation_m']]
            processes.launch('frame', ['rosrun', 'tf2_ros', 'static_transform_publisher'] + [str(v) for v in initial] + ['0', '0', '0', 'world', 'camera_init'])
            processes.launch('viewer', ['roslaunch', 'lidar_nav_sim', 'corridor_visualization.launch', 'rviz:=true'])

        def ready():
            with watch_lock:
                return all(k in watch and time.monotonic() - watch[k]['received'] < 1 for k in ('imu', 'lidar', 'truth', 'odom', 'audit', 'status')) and watch['audit']['count'] >= policy['startup_ready_audits'] and watch['audit'].get('finite', False)

        wait(ready, policy['startup_timeout_s'])
        write(directory / 'runtime_parameters.json', master.getParam('/collection_worker', '/')[2])
        manifest = read(directory / 'manifest.json')
        manifest['actual_sensor'] = master.getParam('/collection_worker', '/experiment/imu_model')[2]
        manifest['runtime_parameters_file'] = 'runtime_parameters.json'
        write(directory / 'manifest.json', manifest)
        execution['ready_after_s'] = time.monotonic() - begin
        rospy.wait_for_service('/collection/start_motion', timeout=5)
        answer, event = [], threading.Event()

        def call_start():
            try:
                answer.append(rospy.ServiceProxy('/collection/start_motion', Trigger)())
            except Exception as error:
                answer.append(error)
            finally:
                event.set()

        threading.Thread(target=call_start, daemon=True).start()
        if not event.wait(5) or not answer or isinstance(answer[0], Exception) or not answer[0].success:
            raise RuntimeError('Motion start service failed')
        execution['motion_started'] = True
        m = spec['run']['motion']
        timeout = policy['startup_timeout_s'] + m['dwell_s'] + m['duration_s'] + m['post_dwell_s'] + policy['task_slack_s']
        state_lost = False
        last_process_capture = 0.
        while time.monotonic() - begin < timeout:
            if time.monotonic() - last_process_capture > 1:
                processes.capture_descendants()
                last_process_capture = time.monotonic()
            if processes.children['sensor'].poll() is not None or processes.children['recorder'].poll() is not None:
                execution['sensor_error'] = 'sensor_or_recorder_process_exited'
                raise RuntimeError(execution['sensor_error'])
            with watch_lock:
                if any(time.monotonic() - watch[k]['received'] > policy['stream_stall_s'] for k in ('imu', 'lidar', 'truth', 'status')):
                    execution['sensor_error'] = 'raw_sensor_stream_stalled'
                    raise RuntimeError(execution['sensor_error'])
                lost = processes.children['estimator'].poll() is not None or time.monotonic() - watch['audit']['received'] > policy['stream_stall_s'] or not watch['audit'].get('finite', False)
                if lost and not state_lost:
                    execution['localization_events'].append(dict(elapsed_wall_s=time.monotonic() - begin, reason='localization_exit_stall_or_nonfinite'))
                    state_lost = True
                if watch['status']['value'].get('done'):
                    break
            time.sleep(.1)
        else:
            raise TimeoutError('Per-trajectory wall timeout')
        processes.stop('sensor')
        # Wall clock remains live: permit the unchanged estimator to finish EOF.
        if not state_lost:
            target = watch['lidar']['stamp']
            deadline = time.monotonic() + policy['drain_timeout_s']
            while watch['audit']['stamp'] < target - 1e-6 and time.monotonic() < deadline:
                time.sleep(.1)
            if watch['audit']['stamp'] < target - 1e-6:
                execution['localization_events'].append(dict(reason='last_scan_not_processed'))
        processes.stop('recorder', timeout=policy['shutdown_grace_s'])
    except InterruptedError as error:
        execution.update(interrupted=True, error=str(error))
    except Exception as error:
        execution['error'] = type(error).__name__ + ': ' + str(error)
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if 'rospy' in locals():
            rospy.signal_shutdown('Collection monitor finished')
        processes.close()
    execution['wall_seconds'] = time.monotonic() - begin
    write(directory / 'execution.json', execution)
    from .acceptance import inspect
    result = inspect(directory, spec, execution)
    manifest = read(directory/'manifest.json')
    manifest['collection_quality'] = dict(status=result['status'], training_eligible=result['training_eligible'],
              invalid_segments=result['invalid_segments'], geometry_frames=result['geometry_frames'],
              coverage_warnings=result['coverage_warnings'])
    write(directory/'manifest.json', manifest)
    write(directory / 'result.json', result)
    if result['status'] in ('accepted', 'complete_localization_failed'):
        write(directory / 'complete.json', dict(run_id=spec['run']['run_id'], config_hash=spec['run']['config_hash'],
              provenance_id=spec['provenance']['id'], status=result['status'], training_eligible=result['training_eligible'],
              files={p: file_hash(directory / p) for p in ('sensors.bag', 'manifest.json', 'acceptance.json', 'result.json')}))
    return 130 if execution.get('interrupted') else 0 if result['status'] in ('accepted', 'complete_localization_failed') else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--spec', required=True)
    parser.add_argument('--visualize', action='store_true')
    args = parser.parse_args()
    sys.exit(execute(args.spec, args.visualize))
