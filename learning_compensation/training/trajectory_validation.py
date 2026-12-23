"""Offline validation only: each trajectory has its own integration origin.

Truth is used exclusively in metrics; geometry restriction sees endpoint features.
Primary metrics are pooled over validation endpoints; endpoint error is a mean
across trajectories. Raw and weak share precisely the same model predictions.
"""
from pathlib import Path
import numpy as np
import torch
from ..runtime.direction import geometry, restrict_body_residual
from ..evaluation.evaluate import integrate_residual


def trajectory_scores(data, position, velocity, weak_matrix, weak_mask):
    pe = position - data['truth_position']
    ve = velocity - data['truth_velocity']
    weak_error = np.einsum('nij,nj->ni', weak_matrix, pe)
    count = len(pe)
    ps = float(np.sum(pe * pe))
    vs = float(np.sum(ve * ve))
    ws = float(np.sum(weak_error[weak_mask] ** 2))
    return dict(samples=count, position_sse=ps, velocity_sse=vs,
                weak_position_sse=ws, weak_samples=int(weak_mask.sum()),
                position_rmse_3d_m=float(np.sqrt(ps / count)),
                velocity_rmse_3d_mps=float(np.sqrt(vs / count)),
                position_rmse_weak_m=float(np.sqrt(ws / weak_mask.sum())) if weak_mask.any() else None,
                endpoint_error_3d_m=float(np.linalg.norm(pe[-1])))


def aggregate_scores(rows):
    n = sum(r['samples'] for r in rows)
    nw = sum(r['weak_samples'] for r in rows)
    if not n:
        raise ValueError('No validation samples')
    return dict(samples=n, trajectories=len(rows),
                position_rmse_3d_m=float(np.sqrt(sum(r['position_sse'] for r in rows) / n)),
                velocity_rmse_3d_mps=float(np.sqrt(sum(r['velocity_sse'] for r in rows) / n)),
                position_rmse_weak_m=float(np.sqrt(sum(r['weak_position_sse'] for r in rows) / nw)) if nw else None,
                weak_samples=nw,
                endpoint_error_mean_m=float(np.mean([r['endpoint_error_3d_m'] for r in rows])),
                endpoint_error_rmse_m=float(np.sqrt(np.mean([r['endpoint_error_3d_m'] ** 2 for r in rows]))),
                trajectory_position_rmse_mean_m=float(np.mean([r['position_rmse_3d_m'] for r in rows])))


class TrajectoryValidation:
    def __init__(self, entries, max_gap=.3):
        self.parts = []
        self.max_gap = max_gap
        for entry in entries:
            p = Path(entry['path'])
            x = np.load(p.parent / 'x.npy', mmap_mode='r', allow_pickle=False)
            with np.load(p, allow_pickle=False) as z:
                d = {k: z[k] for k in z.files}
            # Fail explicitly rather than bridging a missing interval.
            integrate_residual(d['t'], np.zeros((len(x), 3)), max_gap)
            last = np.asarray(x[:, -1, :])
            gains, basis, valid = geometry(last)
            weak_axes = (gains < .99) & valid[:, None]
            hard_body = (basis * weak_axes[:, None, :]) @ basis.transpose(0, 2, 1)
            weak_world = d['rotation'] @ hard_body @ d['rotation'].transpose(0, 2, 1)
            self.parts.append((entry['trajectory_id'], x, d, last, gains,
                               weak_world, weak_axes.any(axis=1)))

    def evaluate(self, model, normalization, device, batch_size, seed, output=None, progress=None):
        model.eval()
        # Match the existing runtime Predictor's float32 normalization/denormalization.
        norm = {k: np.asarray(v, dtype=np.float32) for k, v in normalization.items()}
        grouped = {k: [] for k in ('baseline', 'raw', 'weak')}
        rows = []
        if output:
            output = Path(output)
            output.mkdir(parents=True, exist_ok=False)
        with torch.inference_mode():
            for index, (name, x, d, last, gains, weak_world, weak_mask) in enumerate(self.parts):
                predicted = []
                for begin in range(0, len(x), batch_size):
                    raw_x = np.array(x[begin:begin + batch_size])
                    features = torch.as_tensor((raw_x - norm['x_mean']) / norm['x_std'], device=device)
                    z = model.predict(features, seed=seed).cpu().numpy()
                    predicted.append(z * norm['y_std'] + norm['y_mean'])
                raw_body = np.concatenate(predicted)
                if not np.isfinite(raw_body).all():
                    raise FloatingPointError('Nonfinite validation residual')
                weak_body = restrict_body_residual(raw_body, last)
                raw_world = np.einsum('nij,nj->ni', d['rotation'], raw_body)
                limited_world = np.einsum('nij,nj->ni', d['rotation'], weak_body)
                variants = dict(baseline=(d['position'], d['velocity']))
                for variant, dv in [('raw', raw_world), ('weak', limited_world)]:
                    # Starts at BASELINE position for EACH trajectory, no GT reset.
                    variants[variant] = (d['position'] + integrate_residual(d['t'], dv, self.max_gap),
                                         d['velocity'] + dv)
                scores = {}
                for variant, (p, v) in variants.items():
                    scores[variant] = trajectory_scores(d, p, v, weak_world, weak_mask)
                    grouped[variant].append(scores[variant])
                rows.append(dict(trajectory_id=name, start_s=float(d['t'][0]), end_s=float(d['t'][-1]),
                                 samples=len(x), metrics=scores))
                if output:
                    np.savez_compressed(output / ('%02d.npz' % index), t=d['t'],
                        truth_position=d['truth_position'], truth_velocity=d['truth_velocity'],
                        baseline_position=d['position'], baseline_velocity=d['velocity'],
                        raw_position=variants['raw'][0], weak_position=variants['weak'][0],
                        raw_velocity=variants['raw'][1], weak_velocity=variants['weak'][1],
                        raw_residual_world=raw_world, weak_residual_world=limited_world,
                        gain=gains, weak_mask=weak_mask)
                if progress:
                    progress(index + 1, len(self.parts), name)
        return dict(metrics={k: aggregate_scores(v) for k, v in grouped.items()}, trajectories=rows,
                    primary_mode='weak', aggregation='pooled endpoint SSE / endpoint count; mean trajectory endpoint norm',
                    position_origin='independent original baseline position at first valid window of each trajectory',
                    max_integration_gap_s=self.max_gap, truth_role='offline metrics only')
