"""Memory-mapped windows; normalization is fitted exclusively to training data."""
from pathlib import Path
import numpy as np
from torch.utils.data import Dataset
from ..common import read_json, sha256
from .features import FEATURE_NAMES


def load_split(path, names=('train', 'validation', 'test')):
    splits = read_json(path)['splits']
    seen_ids, seen_groups = set(), set()
    reference = None
    for name in names:
        entries = splits[name]
        if not entries:
            raise ValueError('Empty split: ' + name)
        ids, groups = set(), set()
        for entry in entries:
            p = Path(entry['path'])
            for f, expected in [(p, entry['sha256']), (p.parent / 'x.npy', entry['x_sha256']),
                                (p.parent / 'manifest.json', entry['manifest_sha256'])]:
                if sha256(f) != expected:
                    raise ValueError('Dataset changed after splitting: ' + str(f))
            manifest = read_json(p.parent / 'manifest.json')
            if manifest['metadata']['trajectory_id'] != entry['trajectory_id'] or manifest['metadata']['group_id'] != entry['group_id']:
                raise ValueError('Split/manifest identity mismatch')
            lock = manifest['estimator_lock']
            signature = (lock['source_sha256'], lock['binary_sha256'], manifest['config']['window'],
                         manifest['config']['estimator']['required_ros_params'], manifest['feature_names'])
            if reference is None:
                reference = signature
            if signature != reference or manifest['feature_names'] != FEATURE_NAMES:
                raise ValueError('Mixed estimator versions or feature contracts')
            if entry['trajectory_id'] in ids:
                raise ValueError('Duplicate trajectory within split')
            ids.add(entry['trajectory_id'])
            groups.add(entry['group_id'])
        if seen_ids & ids or seen_groups & groups:
            raise ValueError('Trajectory/group leakage across splits')
        seen_ids |= ids
        seen_groups |= groups
    return splits


class Windows(Dataset):
    def __init__(self, entries, normalization=None):
        self.parts, self.ends = [], []
        count = 0
        for entry in entries:
            path = Path(entry['path'])
            x = np.load(path.parent / 'x.npy', mmap_mode='r', allow_pickle=False)
            with np.load(path, allow_pickle=False) as data:
                y = data['y'].astype(np.float32)
            if len(x) != len(y) or x.shape[-1] != len(FEATURE_NAMES):
                raise ValueError('Invalid prepared data shapes')
            self.parts.append((x, y))
            count += len(x)
            self.ends.append(count)
        self.normalization = normalization

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        part = int(np.searchsorted(self.ends, index, side='right'))
        local = index - (self.ends[part - 1] if part else 0)
        x, y = self.parts[part]
        x, y = np.array(x[local]), y[local].copy()
        if self.normalization:
            n = self.normalization
            x = ((x - n['x_mean']) / n['x_std']).astype(np.float32)
            y = ((y - n['y_mean']) / n['y_std']).astype(np.float32)
        return x, y

    def fit_normalization(self):
        # Chunked float64 accumulation: do not materialize the whole training set.
        sx = np.zeros(len(FEATURE_NAMES))
        sxx = sx.copy()
        sy = np.zeros(3)
        syy = sy.copy()
        nx = ny = 0
        for x, y in self.parts:
            for begin in range(0, len(x), 128):
                a = np.asarray(x[begin:begin + 128], dtype=np.float64).reshape(-1, len(FEATURE_NAMES))
                b = y[begin:begin + 128].astype(np.float64)
                if not np.isfinite(a).all() or not np.isfinite(b).all():
                    raise ValueError('Nonfinite training data')
                sx += a.sum(0)
                sxx += (a * a).sum(0)
                nx += len(a)
                sy += b.sum(0)
                syy += (b * b).sum(0)
                ny += len(b)
        return dict(x_mean=sx / nx, x_std=np.sqrt(np.maximum(sxx / nx - (sx / nx) ** 2, 1e-8)),
                    y_mean=sy / ny, y_std=np.sqrt(np.maximum(syy / ny - (sy / ny) ** 2, 1e-8)))
