"""Small, reproducible diffusion-only end-to-end run on historical sensor bags.

This checks plumbing, not statistical generalization or closed-loop navigation.
All generated files are placed in one NEW output directory.
"""
import contextlib
import math
from pathlib import Path
from .common import new_directory, read_json, sha256, write_json


def run(workspace, sensor_root, output, epochs=30, device='cpu', port=11581, resume=False):
    from .data.recording import freeze, fingerprint
    from .data.replay import replay
    from .data.prepare import export, prepare
    from .data.split import split
    from .training.train import train
    from .evaluation.evaluate import evaluate
    workspace, sensor_root = Path(workspace).resolve(), Path(sensor_root).resolve()
    cases = ('smooth_0', 'smooth_90', 'mixed_45', 'pillars_0', 'turn_mixed_45')
    for case in cases:
        for name in ('smooth.bag', 'metadata.json'):
            if not (sensor_root / case / name).is_file():
                raise FileNotFoundError(sensor_root / case / name)
    directory = Path(output).resolve() if resume else new_directory(output)
    config = workspace / 'learning_compensation/configs/corridor.json'
    lock = directory / 'estimator_lock.json'
    if resume:
        saved = read_json(lock)
        actual = fingerprint(workspace, read_json(config))
        if any(actual[k] != saved[k] for k in actual) or saved['config_sha256'] != sha256(config):
            raise ValueError('Cannot resume with a changed estimator/config')
    else:
        freeze(workspace, config, lock)
    settings = read_json(workspace / 'learning_compensation/configs/diffusion.json')
    settings.update(epochs=epochs, device=device)
    train_config = directory / 'diffusion.json'
    write_json(train_config, settings)
    for case in cases:
        original = read_json(sensor_root / case / 'metadata.json')
        angle = math.radians(original['/experiment/trajectory']['heading_degrees'])
        original['/learning/group_id'] = case
        original['/learning/evaluation_axis_world'] = [math.cos(angle), math.sin(angle), 0]
        metadata = directory / (case + '_metadata.json')
        write_json(metadata, original)
        raw = directory / 'raw' / case
        if resume and (raw / 'manifest.json').exists():
            existing = read_json(raw / 'manifest.json')
            if existing['source_bag_sha256'] != sha256(sensor_root / case / 'smooth.bag') or existing['estimator_lock'] != read_json(lock):
                raise ValueError('Recorded data provenance changed: ' + case)
            print('REUSE verified replay ' + case, flush=True)
        else:
            print('REPLAY ' + case, flush=True)
            replay(workspace, config, lock, sensor_root / case / 'smooth.bag', metadata, raw, port)
        streams = directory / 'streams' / case
        if not (resume and (streams / 'manifest.json').exists()):
            export(raw, streams)
        prepared = directory / 'prepared' / case
        if not (resume and (prepared / 'manifest.json').exists()):
            print('PREPARE ' + case, flush=True)
            prepare(streams, prepared)
    split_path = directory / 'split.json'
    if not (resume and split_path.exists()):
        split(directory / 'prepared', split_path, seed=7, held_out_groups=['smooth_90'])
    training_dir = directory / 'diffusion'
    attempt = 1
    while training_dir.exists():
        attempt += 1
        training_dir = directory / ('diffusion_%03d' % attempt)
    print('TRAIN diffusion', flush=True)
    with (directory / (training_dir.name + '_training.log')).open('w') as log, contextlib.redirect_stdout(log):
        train(split_path, train_config, training_dir)
    print('EVALUATE held-out smooth_90', flush=True)
    evaluation_dir = directory / ('evaluation' if attempt == 1 else 'evaluation_%03d' % attempt)
    evaluate(split_path, training_dir / 'best.pt', evaluation_dir, device=device)
    write_json(directory / 'completion.json', dict(completed=True, model='conditional_diffusion_x0',
               cases=list(cases), test_groups=['smooth_90'], epochs=epochs,
               checkpoint=str(training_dir / 'best.pt'), evaluation=str(evaluation_dir),
               limitations='Five historical noisy trajectories, one seed, held-out whole heading90 trajectory; pipeline smoke test, not navigation or robustness validation'))
    print('DONE ' + str(directory), flush=True)
