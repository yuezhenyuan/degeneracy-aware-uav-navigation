"""Serial scheduler, frozen provenance, resumable acceptance and safe stop."""
import copy
import fcntl
import importlib.util
import math
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path
from .common import CONFIG, WORKSPACE, digest, file_hash, read, write
from .plan import load
from .processes import emergency_cleanup, start_ticks, same_process

COMPLETE = ('accepted', 'complete_localization_failed')


def accepted(directory, run, provenance_id):
    marker = Path(directory) / 'complete.json'
    if not marker.exists():
        return None
    try:
        value = read(marker)
        if value['run_id'] != run['run_id'] or value['config_hash'] != run['config_hash'] or value['provenance_id'] != provenance_id or value['status'] not in COMPLETE:
            return None
        if list(Path(directory).glob('*.bag.active')):
            return None
        if set(value['files']) != {'sensors.bag', 'manifest.json', 'acceptance.json', 'result.json'}:
            return None
        for name, expected in value['files'].items():
            if file_hash(Path(directory) / name) != expected:
                return None
        report = read(Path(directory) / 'acceptance.json')
        manifest = read(Path(directory) / 'manifest.json')
        if manifest['run_config_hash'] != run['config_hash'] or manifest['metadata']['split'] != run['split'] or manifest['metadata']['group_id'] != run['group_id']:
            return None
        if report['status'] != value['status'] or not report['sensor_integrity_ok'] or not report['motion_execution_ok']:
            return None
        return value
    except (OSError, ValueError, KeyError, TypeError):
        return None


def find_completed(root, run, provenance_id):
    for directory in sorted((Path(root) / 'runs' / run['run_id']).glob('attempt_*')):
        marker = accepted(directory, run, provenance_id)
        if marker:
            return directory, marker
    return None


def failures_used(folder):
    """Operator interruption is resumable and does not spend a failure retry."""
    count=0
    for attempt in Path(folder).glob('attempt_*'):
        path=attempt/'result.json'
        if not path.exists():
            count+=1
            continue
        result=read(path)
        interrupted=result.get('interrupted') or result.get('execution',{}).get('interrupted')
        count+=not interrupted
    return count


def provenance(settings, formal):
    from learning_compensation.data.recording import fingerprint
    base = read(WORKSPACE / 'learning_compensation/configs/corridor.json')
    sources = list((WORKSPACE / 'data_collection').glob('*.py'))
    sources += [WORKSPACE / 'src/lidar_nav_sim/scripts/corridor_sim.py', WORKSPACE / 'learning_compensation/data/prepare.py',
                WORKSPACE / 'learning_compensation/data/features.py', WORKSPACE / 'learning_compensation/data/ros_messages.py']
    value = dict(schema_version=1, master_manifest_hash=digest(formal), settings_hash=digest(settings),
                 estimator=fingerprint(WORKSPACE, base), base_config_sha256=file_hash(WORKSPACE / 'learning_compensation/configs/corridor.json'),
                 collection_source_sha256={str(p.relative_to(WORKSPACE)): file_hash(p) for p in sources})
    value['id'] = digest(value)
    # Commit/status are evidence, not the numerical identity of an acquisition.
    value['git_commit'] = subprocess.check_output(['git', '-C', str(WORKSPACE), 'rev-parse', 'HEAD'], text=True).strip()
    value['git_status'] = subprocess.check_output(['git', '-C', str(WORKSPACE), 'status', '--porcelain'], text=True)
    return value


def available_space(root, settings, remaining):
    directory = Path(root).resolve()
    while not directory.exists():
        directory = directory.parent
    policy = settings['runtime']
    seconds = sum(policy['startup_timeout_s'] + r['motion']['dwell_s'] + r['motion']['duration_s'] + r['motion']['post_dwell_s'] + policy['task_slack_s'] for r in remaining)
    needed = policy['reserve_free_gib'] * 1024**3 + seconds * policy['estimated_mib_per_second'] * 1024**2 * policy['max_attempts']
    free = shutil.disk_usage(directory).free
    if free < needed:
        raise RuntimeError('Insufficient free space: %.2fGiB available, %.2fGiB configured worst-case budget; adjust runtime policy explicitly before FIXING a new plan' % (free / 1024**3, needed / 1024**3))
    return dict(free_gib=free / 1024**3, required_gib=needed / 1024**3)


def preflight(root, settings, remaining, visualize=False):
    for command in ('roscore', 'roslaunch', 'rosbag'):
        if shutil.which(command) is None:
            raise RuntimeError('Missing command: ' + command + '; use collect.sh so ROS is sourced')
    for module in ('numpy', 'rospy', 'rosbag', 'sensor_msgs', 'nav_msgs', 'geometry_msgs', 'std_msgs', 'std_srvs', 'diagnostic_msgs', 'tf', 'tf2_ros'):
        if importlib.util.find_spec(module) is None:
            raise RuntimeError('Missing Python/ROS dependency: ' + module)
    binary = WORKSPACE / 'devel/lib/fast_lio/fastlio_mapping'
    if not os.access(str(binary), os.X_OK):
        raise RuntimeError('Build the existing workspace first: ./nav.sh build')
    # Check topic names against the actual frozen baseline configuration.
    c = read(WORKSPACE / 'learning_compensation/configs/corridor.json')
    expected = dict(imu='/sim/imu', lidar='/sim/lidar', truth='/sim/ground_truth', odom='/Odometry', audit='/fast_lio/update_audit')
    if c['topics'] != expected or c['estimator']['required_ros_params']['/common']['imu_topic'] != expected['imu']:
        raise RuntimeError('Baseline topic contract changed; review the acquisition adapter')
    if visualize and not os.environ.get('DISPLAY'):
        raise RuntimeError('--visualize requested without DISPLAY')
    with socket.socket() as sock:
        if sock.connect_ex(('127.0.0.1', settings['runtime']['master_port'])) == 0:
            raise RuntimeError('Acquisition ROS master port already occupied; refusing to touch existing tasks')
    return available_space(root, settings, remaining)


def build_manifest(run, config, version):
    m = run['motion']
    angle = math.radians(m['heading_degrees'])
    initial = [-math.sin(angle) * m['initial_lateral_m'], math.cos(angle) * m['initial_lateral_m'], m['initial_height_m']]
    configuration = copy.deepcopy(config)
    configuration['truth_to_estimate'] = dict(rotation_xyzw=[0, 0, 0, 1], translation_m=[-v for v in initial])
    lock = dict(version['estimator'], commit=version['git_commit'], config_sha256=version['base_config_sha256'])
    return dict(schema_version=1, metadata=dict(trajectory_id=run['run_id'], group_id=run['group_id'], split=run['split'],
                trajectory=m, sensor=run['noise'], seed=run['noise']['seed'], evaluation_axis_world=[math.cos(angle), math.sin(angle), 0]),
                config=configuration, estimator_lock=lock, actual_sensor=run['noise'],
                run_config_hash=run['config_hash'], master_manifest_hash=version['master_manifest_hash'],
                provenance_id=version['id'], run=run)


def run_batch(batch, root, resume=False, visualize=False, min_free_gib=None, disk_rate_mib_s=None):
    settings, formal, runs = load(batch)
    root = Path(root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'runner.lock').open('a+') as mutex:
        try:
            fcntl.flock(mutex, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another collector owns this dataset root')
        lock_path = root / 'dataset_lock.json'
        version = provenance(settings, formal)
        if lock_path.exists():
            if not resume:
                raise RuntimeError('Dataset already exists; pass --resume')
            stored = read(lock_path)
            if stored['id'] != version['id']:
                raise RuntimeError('Code, algorithm, configuration or fixed plan changed; refusing silent reuse')
            version = stored
        else:
            if resume:
                raise RuntimeError('No locked dataset exists to resume')
            write(lock_path, version)
            for name in ('manifest_120.json', 'manifest_12.json', 'settings.json', 'SHA256SUMS.json'):
                shutil.copy2(CONFIG / name, root / name)
            for name in version['collection_source_sha256']:
                destination = root / 'source_snapshot' / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(WORKSPACE / name, destination)
        # Disk policies do not change motion/noise/estimator identity. Any
        # override is explicit and logged; no sensor parameter can be overridden.
        settings=copy.deepcopy(settings)
        for key,value in [('reserve_free_gib',min_free_gib),('estimated_mib_per_second',disk_rate_mib_s)]:
            if value is not None:
                if not math.isfinite(value) or value<=0:
                    raise ValueError('Disk policy overrides must be positive finite numbers')
                settings['runtime'][key]=value
        # Full checksum verification once at resume/start, then cache completed
        # identities under our exclusive lock. Do not rehash tens of GB every 10s.
        completed = {r['run_id']: find_completed(root, r, version['id']) for r in runs}
        remaining = [r for r in runs if not completed[r['run_id']]]
        if not remaining:
            print('All selected records already verified; nothing to collect.', flush=True)
            return
        disk = preflight(root, settings, remaining, visualize)
        stop = {'requested': False}

        def request_stop(_signum, _frame):
            stop['requested'] = True

        previous = {s: signal.signal(s, request_stop) for s in (signal.SIGINT, signal.SIGTERM)}
        active = dict(pid=os.getpid(), start_ticks=start_ticks(os.getpid()), root=str(root), batch=batch,
                      token=uuid.uuid4().hex, running=True, started=time.time(), disk=disk, operating_policy=settings['runtime'])
        write(root / 'active_runner.json', active)
        write(root/'operations'/(active['token']+'.json'),active)
        begin = time.monotonic()
        try:
            for run in runs:
                if stop['requested']:
                    break
                if completed[run['run_id']]:
                    print('SKIP verified ' + run['run_id'], flush=True)
                    continue
                # One check per trajectory; no attempt starts near a full disk.
                available_space(root, settings, [run])
                folder = root / 'runs' / run['run_id']
                folder.mkdir(parents=True, exist_ok=True)
                attempts = sorted(folder.glob('attempt_*'))
                number=len(attempts)
                while failures_used(folder) < settings['runtime']['max_attempts']:
                    if stop['requested']:
                        break
                    if any(file_hash(WORKSPACE/name)!=expected for name,expected in version['collection_source_sha256'].items()):
                        raise RuntimeError('Collector source changed during batch; stopping before launching another attempt')
                    number+=1
                    directory = folder / ('attempt_%03d' % number)
                    directory.mkdir(exist_ok=False)
                    config = read(WORKSPACE / 'learning_compensation/configs/corridor.json')
                    manifest = build_manifest(run, config, version)
                    write(directory / 'manifest.json', manifest)
                    specification = dict(run=run, settings=settings, config=manifest['config'], provenance=version)
                    write(directory / 'spec.json', specification)
                    command = [sys.executable, '-m', 'data_collection.worker', '--spec', str(directory / 'spec.json')]
                    if visualize:
                        command.append('--visualize')
                    current = dict(run_id=run['run_id'], attempt=number, output=str(directory), elapsed_s=time.monotonic() - begin)
                    write(root / 'current.json', current)
                    print('RUN %s attempt=%d elapsed=%.1fs output=%s' % (run['run_id'], number, current['elapsed_s'], directory), flush=True)
                    with (directory / 'worker.log').open('w') as log:
                        worker = subprocess.Popen(command, cwd=str(WORKSPACE), stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                        identity = dict(pid=worker.pid, start_ticks=start_ticks(worker.pid))
                        write(directory / 'worker_identity.json', identity)
                        timeout = settings['runtime']['startup_timeout_s'] + run['motion']['duration_s'] + run['motion']['dwell_s'] + run['motion']['post_dwell_s'] + settings['runtime']['task_slack_s'] + settings['runtime']['shutdown_grace_s']
                        deadline, next_print, stopping_since = time.monotonic() + timeout, time.monotonic() + 10, None
                        while worker.poll() is None:
                            now = time.monotonic()
                            if (stop['requested'] or now > deadline) and stopping_since is None:
                                if same_process(identity):
                                    worker.send_signal(signal.SIGINT)
                                stopping_since = now
                            if stopping_since is not None and now - stopping_since > settings['runtime']['shutdown_grace_s']:
                                emergency_cleanup(directory)
                                if worker.poll() is None and same_process(identity):
                                    worker.kill()
                                worker.wait(timeout=10)
                                break
                            if now >= next_print:
                                print('PROGRESS completed=%d failed=%d current=%s attempt=%d elapsed=%.1fs output=%s' %
                                      (sum(v is not None for v in completed.values()),
                                       sum((root / 'runs' / r['run_id'] / 'failed.json').exists() and not completed[r['run_id']] for r in runs),
                                       run['run_id'], number, now - begin, directory), flush=True)
                                next_print = now + 10
                            time.sleep(.2)
                    # Worker crashes must never leave OUR node groups behind.
                    emergency_cleanup(directory)
                    completed[run['run_id']] = find_completed(root, run, version['id'])
                    if completed[run['run_id']]:
                        break
                    if not (directory / 'result.json').exists():
                        write(directory / 'result.json', dict(status='worker_failed_or_interrupted', returncode=worker.returncode, interrupted=stop['requested']))
                if not completed[run['run_id']]:
                    write(folder / 'failed.json', dict(run_id=run['run_id'], config_hash=run['config_hash'], interrupted=stop['requested'], attempts=len(list(folder.glob('attempt_*')))))
                summary = dict(completed=sum(v is not None for v in completed.values()),
                               training_eligible=sum(bool(v) and v[1]['training_eligible'] for v in completed.values()),
                               localization_failed_complete=sum(bool(v) and v[1]['status']=='complete_localization_failed' for v in completed.values()),
                               failed=sum((root/'runs'/r['run_id']/'failed.json').exists() and not completed[r['run_id']] for r in runs),
                               total=len(runs))
                write(root / 'progress.json', dict(batch=batch, **summary))
                print('SUMMARY ' + str(summary), flush=True)
        finally:
            active.update(running=False, stopped=time.time(), interrupted=stop['requested'])
            write(root / 'active_runner.json', active)
            for sig, handler in previous.items():
                signal.signal(sig, handler)


def stop(root):
    root = Path(root).expanduser().resolve()
    if not (root/'active_runner.json').exists():
        print('No collector has been started for this root; no signal sent.')
        return
    info = read(root / 'active_runner.json')
    if info.get('root') != str(root) or not info.get('running') or not same_process(info):
        print('No live owned collector for this root.')
        return
    # Check the live command, not just a PID read from a stale status file.
    command = Path('/proc/%d/cmdline' % info['pid']).read_bytes().replace(b'\0', b' ')
    if b'data_collection' not in command or b'run' not in command:
        raise RuntimeError('Live process identity mismatch; no signal sent')
    os.kill(info['pid'], signal.SIGINT)
    print('Safe stop requested. The current recorder will be flushed before exit.')


def make_split(root, prepared_root, output, batch):
    _, _, runs = load(batch)
    version = read(Path(root) / 'dataset_lock.json')
    result = {k: [] for k in ('train', 'validation', 'test')}
    for run in runs:
        completed = find_completed(root, run, version['id'])
        if not completed or not completed[1]['training_eligible']:
            raise ValueError('Trajectory not accepted for training: ' + run['run_id'])
        path = Path(prepared_root).resolve() / run['run_id'] / 'windows.npz'
        manifest = read(path.parent / 'manifest.json')
        metadata = manifest['metadata']
        if metadata['trajectory_id'] != run['run_id'] or metadata['group_id'] != run['group_id'] or metadata['split'] != run['split'] or manifest['run_config_hash'] != run['config_hash']:
            raise ValueError('Prepared data differs from the fixed plan')
        result[run['split']].append(dict(path=str(path), trajectory_id=run['run_id'], group_id=run['group_id'],
               sha256=file_hash(path), x_sha256=file_hash(path.parent / 'x.npy'), manifest_sha256=file_hash(path.parent / 'manifest.json')))
    if Path(output).exists():
        raise FileExistsError(output)
    write(output, dict(schema_version=1, seed=read(CONFIG / 'settings.json')['sampler_seed'], splits=result,
                       fixed_manifest_hash=version['master_manifest_hash']))
