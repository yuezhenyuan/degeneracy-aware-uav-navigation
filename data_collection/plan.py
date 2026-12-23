"""Fixed manifests and coverage checks. Importing this module starts NOTHING."""
import collections
import math
import random
from pathlib import Path
from .common import CONFIG, digest, file_hash, read, write
from .motion import sample, segments, validate


def motion_identity(run):
    labels = {'speed_tier', 'process', 'weak_duration_tier', 'weak_duration_target_s'}
    motion = {k: v for k, v in run['motion'].items() if k not in labels}
    scene = {k: v for k, v in run['scene'].items() if k != 'kind'}
    return digest({'scene': scene, 'motion': motion})


def generate(directory):
    """Explicit developer operation only; never called by run/resume."""
    directory = Path(directory)
    settings = read(directory / 'settings.json')
    if any((directory / n).exists() for n in ('manifest_120.json', 'manifest_12.json', 'SHA256SUMS.json')):
        raise FileExistsError('Refusing to regenerate an existing fixed manifest')
    rng = random.Random(settings['sampler_seed'])
    runs, seeds = [], set()

    def seed():
        while True:
            value = rng.randrange(1, 2**31 - 1)
            if value not in seeds:
                seeds.add(value)
                return value

    ordinal = 0
    for scene_index, (kind, allocations) in enumerate(settings['allocation'].items()):
        for split_index, (split, count) in enumerate(allocations.items()):
            for index in range(count):
                ms, bs, ns = seed(), seed(), seed()
                mr, br = random.Random(ms), random.Random(bs)
                tier = ('low', 'medium', 'high')[(index + scene_index + split_index) % 3]
                process = settings['motion']['processes'][(index + split_index) % 3]
                horizon = ('short', 'medium', 'long')[(index + 2 * split_index) % 3]
                speed = settings['motion']['speed_mps'][tier]
                motion = dict(speed_tier=tier, speed_mps=speed, process=process,
                              distance_m=mr.uniform(*settings['motion']['distance_by_weak_tier_m'][horizon]),
                              heading_degrees=settings['motion']['headings_degrees'][split][index % 5],
                              initial_lateral_m=mr.uniform(*settings['motion']['initial_lateral_m']),
                              initial_height_m=mr.uniform(*settings['motion']['initial_height_m']),
                              dwell_s=settings['motion']['dwell_s'], post_dwell_s=settings['motion']['post_dwell_s'])
                motion['segments'] = segments(process, speed, motion['distance_m'], settings['motion']['max_acceleration_mps2'])
                motion['duration_s'] = sum(s['duration_s'] for s in motion['segments'])
                motion['yaw'] = dict(degrees=(1 if ordinal % 2 else -1) * mr.uniform(*settings['motion']['yaw_degrees_abs']) if kind == 'turn_mixed' else 0.,
                                     start_s=motion['dwell_s'] + 3., duration_s=mr.uniform(*settings['motion']['yaw_duration_s']))
                scene = dict(settings['scene'], kind=kind, pillars=kind != 'smooth',
                             pillar_start=-1e9 if kind == 'pillars' else 1e9, pillar_end=1e9)
                target = settings['motion']['weak_time_target_s'][horizon]
                if kind in ('mixed', 'turn_mixed'):
                    # First pillar lattice point lies at or after this boundary.
                    # 15m lookahead is an approximation, NOT a degeneration label.
                    scene['pillar_start'] = sample(motion, motion['dwell_s'] + target)[0] + scene['lidar_range_m']
                motion['weak_duration_tier'] = horizon if kind != 'pillars' else 'none'
                motion['weak_duration_target_s'] = target if kind in ('mixed', 'turn_mixed') else None
                profile = 'ideal' if ordinal % 12 == 0 else ('low', 'current', 'high')[(ordinal + split_index) % 3]
                base = settings['sensor']['profiles'][profile]
                noise = {k: base[k] for k in ('acc_sigma', 'gyro_sigma', 'acc_rw', 'gyro_rw')}
                for bias in ('acc_bias', 'gyro_bias'):
                    noise[bias] = [(1 if (ordinal + axis) % 2 else -1) * br.uniform(*base[bias + '_abs']) for axis in range(3)]
                noise.update(profile=profile, seed=ns, bias_seed=bs)
                run = dict(run_id='%s_%s_%03d' % (kind, split, index + 1), split=split,
                           scene=scene, motion=motion, noise=noise, motion_seed=ms)
                run['group_id'] = motion_identity(run)
                run['config_hash'] = digest(run)
                runs.append(run)
                ordinal += 1
    full = dict(schema_version=1, plan_id=settings['plan_id'], sampler_seed=settings['sampler_seed'],
                settings_hash=digest(settings), runs=runs)
    validate_plan(full, settings)
    pilot = [next(r for r in runs if r['scene']['kind'] == scene and r['split'] == split)
             for scene in settings['allocation'] for split in ('train', 'validation', 'test')]
    small = dict(schema_version=1, plan_id=settings['plan_id'], settings_hash=digest(settings),
                 master_manifest_hash=digest(full), runs=pilot)
    write(directory / 'manifest_120.json', full)
    write(directory / 'manifest_12.json', small)
    write(directory / 'SHA256SUMS.json', {n: file_hash(directory / n) for n in ('settings.json', 'manifest_120.json', 'manifest_12.json')})


def validate_plan(manifest, settings):
    if manifest['settings_hash'] != digest(settings):
        raise ValueError('Settings changed after plan fixation')
    if settings['sensor']['imu_rate_hz']!=200 or settings['sensor']['lidar_rate_hz']!=10:
        raise ValueError('Shared simulator currently requires IMU 200Hz and LiDAR 10Hz')
    ids, groups, random_seeds = set(), {}, set()
    counts = collections.Counter()
    for run in manifest['runs']:
        if run['run_id'] in ids or not all(c.isalnum() or c in '_-' for c in run['run_id']):
            raise ValueError('Duplicate/unsafe run_id')
        ids.add(run['run_id'])
        check = dict(run)
        stored = check.pop('config_hash')
        if digest(check) != stored or motion_identity(run) != run['group_id']:
            raise ValueError('Run hash or motion group mismatch')
        if run['group_id'] in groups and groups[run['group_id']] != run['split']:
            raise ValueError('Repeated full motion configuration crosses splits')
        groups[run['group_id']] = run['split']
        for value in (run['motion_seed'], run['noise']['bias_seed'], run['noise']['seed']):
            if value in random_seeds:
                raise ValueError('Random seed conflict')
            random_seeds.add(value)
        validate(run['motion'], settings['motion'])
        noise = run['noise']
        base = settings['sensor']['profiles'][noise['profile']]
        for k in ('acc_sigma', 'gyro_sigma', 'acc_rw', 'gyro_rw'):
            if noise[k] != base[k] or not math.isfinite(noise[k]) or noise[k] < 0:
                raise ValueError('Noise outside the configured existing-model envelope')
        for k in ('acc_bias', 'gyro_bias'):
            if len(noise[k]) != 3 or any(not math.isfinite(v) or not base[k+'_abs'][0] <= abs(v) <= base[k+'_abs'][1] for v in noise[k]):
                raise ValueError('Initial bias outside the fixed sampling stratum')
        scene, m = run['scene'], run['motion']
        if scene['length'] != 120 or scene['width'] != 6 or scene['height'] != 4 or scene['lidar_range_m'] != 15:
            raise ValueError('This adapter reuses the existing 4m-high, 15m-range renderer')
        # Closed end walls remain outside the LiDAR range along the whole path.
        if scene['length'] / 2 - m['distance_m'] <= scene['lidar_range_m'] + 2:
            raise ValueError('Unintended axial end-wall reference')
        if abs(m['initial_lateral_m']) + scene['body_radius_m'] >= scene['width'] / 2 - .65 - .3:
            raise ValueError('Insufficient column clearance')
        if not scene['body_radius_m'] < m['initial_height_m'] < scene['height'] - scene['body_radius_m']:
            raise ValueError('Height outside navigable space')
        if m['heading_degrees'] not in settings['motion']['headings_degrees'][run['split']]:
            raise ValueError('Heading outside configured stratum')
        counts[(scene['kind'], run['split'])] += 1
    expected = {(s, split): n for s, allocation in settings['allocation'].items() for split, n in allocation.items()}
    if counts != expected:
        raise ValueError('Formal allocation is not exactly the required 120 trajectories')
    if sum(counts.values()) != 120 or sum(n for (s, split), n in counts.items() if split=='train') != 80:
        raise ValueError('Expected exactly 120 runs, including 80 training runs')


def load(batch='pilot', directory=CONFIG):
    directory = Path(directory)
    checksums = read(directory / 'SHA256SUMS.json')
    for name, expected in checksums.items():
        if file_hash(directory / name) != expected:
            raise ValueError('Fixed file changed: ' + name)
    settings, formal = read(directory / 'settings.json'), read(directory / 'manifest_120.json')
    validate_plan(formal, settings)
    if batch == 'formal':
        return settings, formal, formal['runs']
    if batch != 'pilot':
        raise ValueError('Unknown batch')
    small = read(directory / 'manifest_12.json')
    if small['master_manifest_hash'] != digest(formal) or len(small['runs']) != 12:
        raise ValueError('Pilot manifest mismatch')
    master = {r['run_id']: r for r in formal['runs']}
    if any(r != master.get(r['run_id']) for r in small['runs']):
        raise ValueError('Pilot is not an exact subset of formal')
    return settings, formal, small['runs']


def describe(batch, root, directory=CONFIG):
    settings, formal, runs = load(batch, directory)
    counts = collections.Counter((r['scene']['kind'], r['split']) for r in runs)
    coverage = {}
    for field in ('speed_tier', 'process', 'heading_degrees', 'weak_duration_tier'):
        coverage[field] = dict(collections.Counter(str(r['motion'][field]) for r in runs))
    coverage['noise'] = dict(collections.Counter(r['noise']['profile'] for r in runs))
    return dict(batch=batch, plan_id=formal['plan_id'], master_manifest_hash=digest(formal), root=str(Path(root).resolve()),
                count=len(runs), allocation={'%s/%s' % k: n for k, n in counts.items()}, coverage=coverage,
                estimated_single_attempt_gib=sum(r['motion']['duration_s'] + r['motion']['dwell_s'] + r['motion']['post_dwell_s'] + settings['runtime']['startup_timeout_s'] for r in runs) * settings['runtime']['estimated_mib_per_second'] / 1024,
                configured_worst_case_required_gib=settings['runtime']['reserve_free_gib'] + sum(r['motion']['duration_s']+r['motion']['dwell_s']+r['motion']['post_dwell_s']+settings['runtime']['startup_timeout_s']+settings['runtime']['task_slack_s'] for r in runs)*settings['runtime']['estimated_mib_per_second']*settings['runtime']['max_attempts']/1024,
                tasks=[dict(run_id=r['run_id'], split=r['split'], scene=r['scene']['kind'], config_hash=r['config_hash'],
                            motion=r['motion'], noise=r['noise'], directory=str(Path(root).resolve() / 'runs' / r['run_id'])) for r in runs])
