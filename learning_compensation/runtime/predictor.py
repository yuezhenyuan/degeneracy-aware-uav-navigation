import numpy as np
import torch
from ..data.features import FEATURE_NAMES
from ..models import make_model


class Predictor:
    def __init__(self, checkpoint, device='cpu'):
        self.device = torch.device(device)
        # Only tensor/basic-container checkpoints produced by this package.
        self.checkpoint = torch.load(checkpoint, map_location=self.device, weights_only=True)
        c = self.checkpoint
        if c['schema_version'] != 1 or c['feature_names'] != FEATURE_NAMES:
            raise ValueError('Unsupported checkpoint feature contract')
        self.model = make_model(c['model_config'], len(FEATURE_NAMES)).to(self.device)
        self.model.load_state_dict(c['state_dict'], strict=True)
        self.model.eval()
        self.norm = {k: np.array(v, dtype=np.float32) for k, v in c['normalization'].items()}

    def predict(self, windows):
        values = np.asarray(windows, dtype=np.float32)
        expected = (self.checkpoint['window']['samples'], len(FEATURE_NAMES))
        if values.ndim != 3 or values.shape[1:] != expected or not np.isfinite(values).all():
            raise ValueError('Invalid inference window')
        n = self.norm
        x = torch.as_tensor((values - n['x_mean']) / n['x_std'], device=self.device)
        with torch.inference_mode():
            result = self.model.predict(x, seed=self.checkpoint['inference_seed']).cpu().numpy()
        result = result * n['y_std'] + n['y_mean']
        if not np.isfinite(result).all():
            raise FloatingPointError('Nonfinite predicted residual')
        return result
