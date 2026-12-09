"""Group trajectories before training; repeats of one route share group_id."""
import random
from pathlib import Path
from ..common import read_json, sha256, write_json


def split(root, output, seed, held_out_groups=()):
    entries = []
    for path in sorted(Path(root).glob('*/windows.npz')):
        manifest = read_json(path.parent / 'manifest.json')
        meta = manifest['metadata']
        entries.append(dict(path=str(path.resolve()), trajectory_id=meta['trajectory_id'],
                            group_id=meta['group_id'], sha256=sha256(path),
                            x_sha256=sha256(path.parent / 'x.npy'),
                            manifest_sha256=sha256(path.parent / 'manifest.json')))
    ids = [e['trajectory_id'] for e in entries]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate trajectory IDs')
    groups = sorted({e['group_id'] for e in entries})
    held = set(held_out_groups)
    if not held.issubset(groups):
        raise ValueError('Unknown held-out groups')
    remaining = [g for g in groups if g not in held]
    random.Random(seed).shuffle(remaining)
    if len(remaining) < (2 if held else 3):
        raise ValueError('Need distinct trajectory groups for nonempty train/validation/test')
    ntest = 0 if held else max(1, round(.15 * len(remaining)))
    nval = max(1, round(.15 * len(remaining)))
    test = held | set(remaining[:ntest])
    val = set(remaining[ntest:ntest + nval])
    result = {name: [] for name in ('train', 'validation', 'test')}
    for entry in entries:
        name = 'test' if entry['group_id'] in test else 'validation' if entry['group_id'] in val else 'train'
        result[name].append(entry)
    if Path(output).exists():
        raise FileExistsError(output)
    write_json(output, dict(schema_version=1, seed=seed, splits=result))
