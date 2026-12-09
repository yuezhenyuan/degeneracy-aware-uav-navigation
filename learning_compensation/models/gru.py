"""Small deterministic velocity-residual baseline."""
import torch
from torch import nn


class GRUResidual(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.encoder = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 3))

    def predict(self, x, seed=0):
        _, hidden = self.encoder(x)
        return self.head(hidden[-1])

    def loss(self, x, target):
        return torch.nn.functional.mse_loss(self.predict(x), target)
