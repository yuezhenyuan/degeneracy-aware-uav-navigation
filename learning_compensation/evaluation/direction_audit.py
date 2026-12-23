"""Stage 1 only: frozen weights, identical input/time/origin, raw vs weak output.

Truth is used by metrics below; direction decisions use only endpoint features.
Training/validation trajectories are optional labelled diagnostics, never tests.
"""
import csv
import os
from pathlib import Path
import numpy as np
from ..common import new_directory, read_json, sha256, write_json
from ..data.dataset import load_split
from ..data.features import build_window
from ..runtime.direction import geometry, restrict_body_residual
from ..runtime.predictor import Predictor
from .evaluate import integrate_residual


def intervals(t, mask):
    indices = np.flatnonzero(mask)
    if not len(indices):
        return []
    groups = np.split(indices, np.where(np.diff(indices) != 1)[0] + 1)
    return [[float(t[g[0]]), float(t[g[-1]])] for g in groups]


def compare_metrics(p, v, d, weak_matrix, weak_mask):
    pe, ve = p - d['truth_position'], v - d['truth_velocity']
    weak_error = np.einsum('nij,nj->ni', weak_matrix, pe)
    return dict(position_rmse_3d_m=float(np.sqrt(np.mean(np.sum(pe * pe, axis=1)))),
                position_rmse_weak_m=float(np.sqrt(np.mean(np.sum(weak_error[weak_mask] ** 2, axis=1)))) if weak_mask.any() else None,
                endpoint_error_3d_m=float(np.linalg.norm(pe[-1])),
                velocity_rmse_3d_mps=float(np.sqrt(np.mean(np.sum(ve * ve, axis=1)))))


def audit_inputs(path, d, x):
    """Independently match each endpoint against the original state/IMU stream."""
    manifest = read_json(path.parent / 'manifest.json')
    streams_path = path.parent.parent.parent / 'streams' / path.parent.name / 'streams.npz'
    if sha256(streams_path) != manifest['streams_sha256']:
        raise ValueError('Source streams changed')
    with np.load(streams_path, allow_pickle=False) as data:
        streams = {k: data[k] for k in data.files}
    rows = np.searchsorted(streams['state_t'], d['t'])
    np.testing.assert_array_equal(streams['state_t'][rows], d['t'])
    max_projection_error = 0.
    for i, t in enumerate(d['t']):
        features, rotation = build_window(streams['imu_t'], streams['imu'], streams['state_t'], streams['state'], t, manifest['config']['window'])
        np.testing.assert_array_equal(features, x[i])
        np.testing.assert_allclose(rotation, d['rotation'][i], atol=1e-14)
        body_projection = x[i, -1, 27:36].reshape(3, 3)
        expected = streams['state'][rows[i], 19:28].reshape(3, 3)
        max_projection_error = max(max_projection_error, float(np.max(np.abs(rotation @ body_projection @ rotation.T - expected))))
    expected_label = np.einsum('nji,nj->ni', d['rotation'], d['truth_velocity'] - d['velocity'])
    np.testing.assert_allclose(expected_label, d['y'], atol=1e-14)
    if max_projection_error > 1e-6:
        raise ValueError('Body/world geometry transform mismatch')
    return dict(endpoint_timestamps_exact=True, causal_features_rebuilt_exactly=True,
                label_sign='truth_velocity - estimate_velocity', label_frame='endpoint estimated IMU/body',
                max_world_projection_roundtrip_error=max_projection_error)


def run(split_path, checkpoint, baseline_evaluation, output, device='cpu', include_diagnostics=False):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch
    torch.use_deterministic_algorithms(True)
    splits = load_split(split_path)
    predictor = Predictor(checkpoint, device)
    if predictor.checkpoint['split_sha256'] != sha256(split_path):
        raise ValueError('Checkpoint/split mismatch')
    old = read_json(Path(baseline_evaluation) / 'report.json')
    if old['checkpoint_sha256'] != sha256(checkpoint) or old['split_sha256'] != sha256(split_path):
        raise ValueError('Historical evaluation provenance mismatch')
    directory = new_directory(output)
    entries = [('test', e) for e in splits['test']]
    if include_diagnostics:
        entries += [('validation_diagnostic', e) for e in splits['validation']]
        entries += [('training_diagnostic', e) for e in splits['train']]
    reports, table = [], []
    for role, entry in entries:
        path = Path(entry['path'])
        with np.load(path, allow_pickle=False) as source:
            d = {k: source[k] for k in source.files}
        x = np.load(path.parent / 'x.npy', mmap_mode='r', allow_pickle=False)
        checks = audit_inputs(path, d, x)
        raw_body = np.concatenate([predictor.predict(np.array(x[i:i + 128])) for i in range(0, len(x), 128)])
        if role == 'test':
            index = [e['trajectory_id'] for e in splits['test']].index(entry['trajectory_id']) + 1
            with np.load(Path(baseline_evaluation) / ('%04d_predictions.npz' % index), allow_pickle=False) as previous:
                np.testing.assert_array_equal(previous['t'], d['t'])
                difference = float(np.max(np.abs(previous['residual_body'] - raw_body)))
                np.testing.assert_allclose(raw_body, previous['residual_body'], rtol=1e-5, atol=1e-7)
                checks['raw_prediction_max_difference_from_original_mps'] = difference
                # Use precisely the preserved raw output for both interventions.
                raw_body = previous['residual_body'].copy()
                previous_position = previous['compensated_position'].copy()
        last = np.asarray(x[:, -1, :])
        limited_body = restrict_body_residual(raw_body, last)
        gains, basis, valid = geometry(last)
        r = d['rotation']
        # Hard weak SUBSPACE for metrics; soft gains must not shrink error scores.
        weak_axes = (gains < .99) & valid[:, None]
        weak_body = (basis * weak_axes[:, None, :]) @ basis.transpose(0, 2, 1)
        weak_matrix = r @ weak_body @ r.transpose(0, 2, 1)
        weak_mask = weak_axes.any(axis=1)
        raw_world = np.einsum('nij,nj->ni', r, raw_body)
        limited_world = np.einsum('nij,nj->ni', r, limited_body)
        results = {'baseline': (d['position'], d['velocity'])}
        for name, residual in [('raw', raw_world), ('direction_limited', limited_world)]:
            results[name] = (d['position'] + integrate_residual(d['t'], residual, .3), d['velocity'] + residual)
        if role == 'test':
            np.testing.assert_allclose(results['raw'][0], previous_position, atol=1e-12)
            checks['raw_position_reproduces_original'] = True
        scores = {name: compare_metrics(p, v, d, weak_matrix, weak_mask) for name, (p, v) in results.items()}
        for name, score in scores.items():
            table.append(dict(trajectory=entry['trajectory_id'], role=role, variant=name, **score))
        error = {name: np.linalg.norm(p - d['truth_position'], axis=1) for name, (p, _) in results.items()}
        changes = {}
        for reference in ('baseline', 'raw'):
            difference = error['direction_limited'] - error[reference]
            changes[reference] = dict(improved=intervals(d['t'], difference < -1e-6),
                                      worsened=intervals(d['t'], difference > 1e-6))
        report = dict(trajectory=entry['trajectory_id'], role=role, samples=len(x),
                      interval_s=[float(d['t'][0]), float(d['t'][-1])], metrics=scores,
                      checks=checks, weak_frames=int(weak_mask.sum()), normal_frames=int((valid & ~weak_mask).sum()),
                      invalid_frames=int((~valid).sum()), improvement_intervals_s=changes,
                      recovery_gain_intervals_s=intervals(d['t'], valid & ((gains > 1e-6) & (gains < 1 - 1e-6)).any(axis=1)))
        reports.append(report)
        prefix = '%02d_%s' % (len(reports), role)
        np.savez_compressed(directory / (prefix + '.npz'), t=d['t'], raw_residual_world=raw_world,
                            limited_residual_world=limited_world, gain=gains, valid=valid, weak_matrix=weak_matrix,
                            **{name + '_position': p for name, (p, _) in results.items()},
                            **{name + '_velocity': v for name, (_, v) in results.items()})
        plot(directory / (prefix + '.png'), entry['trajectory_id'], role, d, results, weak_matrix, weak_mask, gains)
    with (directory / 'comparison.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(table)
    write_json(directory / 'report.json', dict(stage=1, checkpoint_sha256=sha256(checkpoint),
               split_sha256=sha256(split_path), retrained=False, reports=reports,
               intervention='delta_v_world = R (I-P_body) delta_v_body; invalid geometry -> zero; recovery reuses existing gains',
               weak_metric='RMSE of position error projected into online detected weak subspace, only at valid weak frames',
               limitations='offline output overlay, not filter fusion, ROS execution or closed-loop navigation; diagnostic training/validation cases are not held-out tests'))


def plot(path, title, role, data, results, weak_matrix, weak_mask, gains):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(5, 1, figsize=(11, 12), sharex=True)
    errors = {}
    for name, (p, v) in results.items():
        pe = p - data['truth_position']
        errors[name] = np.linalg.norm(pe, axis=1)
        axes[0].plot(data['t'], errors[name], label=name)
        w = np.linalg.norm(np.einsum('nij,nj->ni', weak_matrix, pe), axis=1)
        axes[1].plot(data['t'], np.where(weak_mask, w, np.nan), label=name)
        axes[2].plot(data['t'], np.linalg.norm(v - data['truth_velocity'], axis=1), label=name)
    for reference in ('baseline', 'raw'):
        axes[3].plot(data['t'], errors['direction_limited'] - errors[reference], label='limited minus ' + reference)
    axes[3].axhline(0, color='black', linewidth=.7)
    axes[4].plot(data['t'], gains.min(axis=1), label='minimum reliable LiDAR gain')
    axes[4].plot(data['t'], (1 - gains.min(axis=1)) * (data['geometry_valid'] > .5), label='weak compensation weight', linestyle='--')
    axes[4].set_ylim(-.05, 1.05)
    axes[0].set_title(title + ' / ' + role)
    for axis, label in zip(axes, ('3D position error (m)', 'Weak position error (m)', '3D velocity error (m/s)', 'Position error difference (m)', 'Geometry gain')):
        axis.set_ylabel(label)
        axis.grid(True)
        axis.legend(fontsize=8)
    axes[-1].set_xlabel('Seconds from original stream origin; difference < 0 means improvement')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
