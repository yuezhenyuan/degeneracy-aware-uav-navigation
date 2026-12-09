import csv
import time
from pathlib import Path
import numpy as np
import torch
from ..common import new_directory, read_json, sha256, write_json
from ..data.dataset import load_split
from ..runtime.predictor import Predictor


def integrate_residual(t, residual, max_gap):
    dt = np.diff(t)
    if len(t) < 2 or np.any(dt <= 0) or np.any(dt > max_gap):
        raise ValueError('Position evaluation requires continuous windows; do not integrate across gaps')
    correction = np.zeros_like(residual)
    correction[1:] = np.cumsum(.5 * (residual[1:] + residual[:-1]) * dt[:, None], axis=0)
    return correction


def metrics(position, velocity, truth_p, truth_v, axis):
    pe, ve = position - truth_p, velocity - truth_v
    return dict(position_rmse_3d_m=float(np.sqrt(np.mean(np.sum(pe ** 2, axis=1)))),
                position_rmse_axial_m=float(np.sqrt(np.mean((pe @ axis) ** 2))),
                endpoint_error_3d_m=float(np.linalg.norm(pe[-1])),
                endpoint_error_axial_m=float(abs(pe[-1] @ axis)),
                velocity_rmse_3d_mps=float(np.sqrt(np.mean(np.sum(ve ** 2, axis=1)))),
                velocity_rmse_axial_mps=float(np.sqrt(np.mean((ve @ axis) ** 2))))


def evaluate(split_path, checkpoint, output, batch_size=128, device='cpu', max_gap=.3):
    if batch_size < 1 or max_gap <= 0:
        raise ValueError('Invalid evaluation batch size or gap tolerance')
    splits = load_split(split_path)
    predictor = Predictor(checkpoint, device)
    if predictor.checkpoint['split_sha256'] != sha256(split_path):
        raise ValueError('Checkpoint and evaluation split differ')
    directory = new_directory(output)
    rows = []
    # Warm up the model separately; record latency after device synchronization.
    warmed = False
    for entry in splits['test']:
        path = Path(entry['path'])
        manifest = read_json(path.parent / 'manifest.json')
        with np.load(path, allow_pickle=False) as source:
            d = {k: source[k] for k in source.files}
        x = np.load(path.parent / 'x.npy', mmap_mode='r', allow_pickle=False)
        if not warmed:
            predictor.predict(np.array(x[:1]))
            warmed = True
        predictions, elapsed = [], 0.
        for begin in range(0, len(x), batch_size):
            batch = np.array(x[begin:begin + batch_size])
            if predictor.device.type == 'cuda':
                torch.cuda.synchronize(predictor.device)
            start = time.perf_counter()
            predictions.append(predictor.predict(batch))
            if predictor.device.type == 'cuda':
                torch.cuda.synchronize(predictor.device)
            elapsed += time.perf_counter() - start
        residual_body = np.concatenate(predictions)
        residual_world = np.einsum('nij,nj->ni', d['rotation'], residual_body)
        correction = integrate_residual(d['t'], residual_world, max_gap)
        compensated_p = d['position'] + correction
        compensated_v = d['velocity'] + residual_world
        transform = manifest['config']['truth_to_estimate']
        from scipy.spatial.transform import Rotation
        axis = Rotation.from_quat(transform['rotation_xyzw']).apply(manifest['metadata']['evaluation_axis_world'])
        if np.linalg.norm(axis) < 1e-6:
            raise ValueError('Invalid offline evaluation axis')
        axis = axis / np.linalg.norm(axis)
        weak = (d['geometry_valid'] > .5) & (d['gain_min'] < .99)
        recovered = np.zeros(len(weak), dtype=bool)
        for i in np.where(weak[:-1] & ~weak[1:])[0] + 1:
            recovered |= (d['t'] >= d['t'][i]) & (d['t'] <= d['t'][i] + 1.) & ~weak
        row = dict(trajectory_id=entry['trajectory_id'], group_id=entry['group_id'],
                   samples=len(x), evaluated_start_s=float(d['t'][0]), evaluated_end_s=float(d['t'][-1]),
                   batched_inference_ms_per_window=1000 * elapsed / len(x))
        for variant, p, v in [('baseline', d['position'], d['velocity']), ('compensated', compensated_p, compensated_v)]:
            for phase, mask in [('all', np.ones(len(x), dtype=bool)), ('degraded', weak),
                                ('normal', (d['geometry_valid'] > .5) & ~weak), ('recovery_1s', recovered)]:
                if mask.any():
                    for key, value in metrics(p[mask], v[mask], d['truth_position'][mask], d['truth_velocity'][mask], axis).items():
                        row[variant + '_' + phase + '_' + key] = value
        rows.append(row)
        # IDs are labels, never filenames supplied by a dataset.
        number = '%04d' % len(rows)
        np.savez_compressed(directory / (number + '_predictions.npz'), t=d['t'],
                            residual_body=residual_body, compensated_position=compensated_p,
                            compensated_velocity=compensated_v)
        plot(directory / (number + '.png'), entry['trajectory_id'], d, compensated_p, compensated_v)
    fields = sorted(set().union(*(row.keys() for row in rows)))
    with (directory / 'comparison.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    write_json(directory / 'report.json', dict(checkpoint_sha256=sha256(checkpoint),
               split_sha256=sha256(split_path), rows=rows,
               position_definition='baseline position + trapezoidal integral of world-frame residual; starts at baseline position after window warmup',
               limitations='offline velocity overlay, not filter fusion or navigation success; batched latency excludes ROS/preprocessing'))


def plot(path, title, data, position, velocity):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for label, p, v in [('baseline', data['position'], data['velocity']), ('compensated', position, velocity)]:
        axes[0].plot(data['t'], np.linalg.norm(p - data['truth_position'], axis=1), label=label)
        axes[1].plot(data['t'], np.linalg.norm(v - data['truth_velocity'], axis=1), label=label)
    axes[0].set_ylabel('Position error (m)'); axes[1].set_ylabel('Velocity error (m/s)')
    axes[1].set_xlabel('Time from stream origin (s)'); axes[0].set_title(title)
    for axis in axes:
        axis.grid(True); axis.legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
