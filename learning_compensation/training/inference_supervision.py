"""Supervise deployment DDIM output on the ordinary shuffled training batch.

No label is ever passed to model.predict. Targets enter ONLY the final loss.
All endpoints, rather than a few continuous fragments, receive this supervision.
"""
import numpy as np
import torch
from ..runtime.direction import geometry


class InferenceSupervision:
    def __init__(self, normalization, inference_seed, device):
        self.norm = {k: np.asarray(v, dtype=np.float32) for k,v in normalization.items()}
        self.seed = inference_seed
        self.device = device
        self.mean = torch.as_tensor(self.norm['y_mean'], device=device)
        self.std = torch.as_tensor(self.norm['y_std'], device=device)
        self.variance = float(np.mean(np.square(self.norm['y_std'])))

    def loss(self, model, normalized_x, normalized_y):
        # Recover geometry from conditioning, never from labels/truth.
        last = normalized_x[:, -1].detach().cpu().numpy()*self.norm['x_std']+self.norm['x_mean']
        gains,basis,valid = geometry(last)
        weak=(basis*((1-gains)*valid[:,None])[:,None,:])@basis.transpose(0,2,1)
        weak=torch.as_tensor(weak,dtype=normalized_x.dtype,device=self.device)
        # Pure deployment latent, same fixed seed and ten steps as inference.
        # No noisy target, no target-dependent initial sample, no detach here.
        prediction=model.predict(normalized_x,seed=self.seed)*self.std+self.mean
        target=normalized_y*self.std+self.mean
        error=torch.einsum('bij,bj->bi',weak,prediction-target)
        return error.square().mean()/self.variance
