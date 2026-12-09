"""Conditional DDPM training and deterministic DDIM residual sampling.

GRU encodes the recent sensor/state window. A small MLP denoises a 3D velocity
residual conditioned on that encoding and sinusoidal timestep embeddings.
One fixed latent is used per prediction; it is NOT an uncertainty estimate.
"""
import math
import torch
from torch import nn


class ConditionalDiffusion(nn.Module):
    def __init__(self, input_dim, hidden_dim, steps, sampling_steps):
        super().__init__()
        if not 2 <= sampling_steps <= steps:
            raise ValueError('Require 2 <= sampling_steps <= diffusion_steps')
        self.steps, self.sampling_steps = steps, sampling_steps
        self.encoder = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.denoiser = nn.Sequential(nn.Linear(hidden_dim + 3 + 16, hidden_dim), nn.SiLU(),
                                     nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 3))
        # Cosine schedule reaches near-zero terminal signal even with few steps.
        time = torch.linspace(0, steps, steps + 1, dtype=torch.float64) / steps
        curve = torch.cos((time + .008) / 1.008 * math.pi / 2) ** 2
        beta = (1 - curve[1:] / curve[:-1]).clamp(1e-5, .999)
        self.register_buffer('alpha_bar', torch.cumprod(1 - beta, dim=0).float())
        self.register_buffer('frequencies', torch.exp(-math.log(10000) * torch.arange(8).float() / 7))

    def clean_prediction(self, noisy, step, context):
        angle = step.float()[:, None] * self.frequencies[None, :]
        embedding = torch.cat((angle.sin(), angle.cos()), dim=-1)
        return self.denoiser(torch.cat((noisy, context, embedding), dim=-1))

    def loss(self, x, target):
        _, hidden = self.encoder(x)
        step = torch.randint(self.steps, (len(x),), device=x.device)
        alpha = self.alpha_bar[step, None]
        noise = torch.randn_like(target)
        noisy = alpha.sqrt() * target + (1 - alpha).sqrt() * noise
        # x0 parameterization avoids amplifying prediction error by dividing by
        # near-zero terminal signal; the target is the normalized clean residual.
        predicted = self.clean_prediction(noisy, step, hidden[-1])
        return nn.functional.mse_loss(predicted, target)

    def predict(self, x, seed=0):
        _, hidden = self.encoder(x)
        generator = torch.Generator(device=x.device).manual_seed(seed)
        # Same latent for each endpoint: output independent of evaluation batching.
        noisy = torch.randn((1, 3), generator=generator, device=x.device).expand(len(x), -1).clone()
        indices = torch.linspace(self.steps - 1, 0, self.sampling_steps).long().tolist()
        for index, step in enumerate(indices):
            a = self.alpha_bar[step]
            ts = torch.full((len(x),), step, device=x.device, dtype=torch.long)
            clean = self.clean_prediction(noisy, ts, hidden[-1])
            noise = (noisy - a.sqrt() * clean) / (1 - a).sqrt()
            if index == len(indices) - 1:
                return clean
            previous = self.alpha_bar[indices[index + 1]]
            noisy = previous.sqrt() * clean + (1 - previous).sqrt() * noise
