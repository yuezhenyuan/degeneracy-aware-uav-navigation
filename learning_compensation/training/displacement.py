"""Training-only temporal regularizer. Never samples shuffled/cross-run endpoints.

Inference uses the original model.predict and existing weak projector. Backprop
passes through that same deterministic DDIM, denormalization and integration.
"""
from pathlib import Path
import numpy as np
import torch
from ..runtime.direction import geometry


def integrated_loss(predicted_body, target_body, rotations, weak_body, dt, variance):
    """[S,K,3] physical m/s -> per-sequence integrated errors in world metres.

    Both label and prediction are restricted to the same online weak subspace.
    The label is a velocity residual integral, NOT truth-minus-estimate position
    (which also contains discrete LiDAR position updates).
    """
    difference = torch.einsum('skij,skj->ski', weak_body, predicted_body - target_body)
    world = torch.einsum('skij,skj->ski', rotations, difference)
    displacement = (.5 * (world[:, 1:] + world[:, :-1]) * dt[..., None]).sum(1)
    duration = dt.sum(1)
    return (displacement.square().mean(1) / (duration.square() * variance)).mean()


class SequenceDisplacement:
    def __init__(self, entries, normalization, config, seed, inference_seed, device):
        self.device = device
        self.seed, self.inference_seed = seed, inference_seed
        self.count = int(config['endpoints'])
        self.batch = int(config['sequence_batch_size'])
        if self.count < 2 or self.batch < 1:
            raise ValueError('Invalid sequence dimensions')
        self.parts, self.ends = [], []
        total = 0
        for entry in entries:
            p = Path(entry['path'])
            x = np.load(p.parent / 'x.npy', mmap_mode='r', allow_pickle=False)
            with np.load(p, allow_pickle=False) as z:
                d = {k: z[k] for k in ('t', 'y', 'rotation')}
            gains, basis, valid = geometry(np.asarray(x[:, -1, :]))
            weak = (basis * ((1 - gains) * valid[:, None])[:, None, :]) @ basis.transpose(0, 2, 1)
            starts = []
            for start in range(len(x) - self.count + 1):
                t = d['t'][start:start + self.count]
                dt = np.diff(t)
                if (np.isfinite(dt).all() and (dt > 0).all() and
                        (dt <= config['max_gap_s']).all() and
                        config['min_duration_s'] <= t[-1]-t[0] <= config['max_duration_s']):
                    starts.append(start)
            total += len(starts)
            self.parts.append((x, d, weak, np.asarray(starts, dtype=np.int64)))
            self.ends.append(total)
        if not total:
            raise ValueError('No continuous training sequences')
        self.norm = {k: np.asarray(v, dtype=np.float32) for k, v in normalization.items()}
        self.ymean = torch.as_tensor(self.norm['y_mean'], device=device)
        self.ystd = torch.as_tensor(self.norm['y_std'], device=device)
        self.variance = float(np.mean(np.square(self.norm['y_std'])))
        self.contract = dict(training_trajectories=len(entries), continuous_sequence_candidates=total,
            endpoints=self.count, sequence_batch_size=self.batch, config=config,
            normalization_variance_m2ps2=self.variance,
            target='integral R_est @ (I-P_body) @ (predicted_body - label_body), trapezoid with actual dt',
            differentiation='original deterministic DDIM 10-step prediction; no detach',
            seed_sampling='stateless NumPy seed + optimizer step; independent of shuffled loader',
            no_test_files=True)

    def sample(self, step):
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, step, 1597]))
        samples = []
        for index in rng.integers(self.ends[-1], size=self.batch):
            part = int(np.searchsorted(self.ends, index, side='right'))
            x, d, weak, starts = self.parts[part]
            local = int(index) - (self.ends[part-1] if part else 0)
            start = int(starts[local]);s = slice(start, start+self.count)
            samples.append((((np.array(x[s])-self.norm['x_mean'])/self.norm['x_std']).astype('float32'),
                            d['y'][s].astype('float32'), d['rotation'][s].astype('float32'),
                            weak[s].astype('float32'), np.diff(d['t'][s]).astype('float32')))
        return tuple(torch.as_tensor(np.stack([r[k] for r in samples]), device=self.device) for k in range(5))

    def loss(self, model, step):
        x, y, rotations, weak, dt = self.sample(step)
        # model.predict has no no_grad decorator: full differentiable DDIM.
        prediction = model.predict(x.flatten(0, 1), seed=self.inference_seed)
        physical = (prediction*self.ystd+self.ymean).reshape(self.batch, self.count, 3)
        return integrated_loss(physical, y, rotations, weak, dt, self.variance)
