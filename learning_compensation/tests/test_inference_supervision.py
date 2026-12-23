"""Deployment output supervision must not feed labels into the sampler."""
import unittest
import numpy as np
import torch
from learning_compensation.training.inference_supervision import InferenceSupervision
from learning_compensation.models.diffusion import ConditionalDiffusion


class InferenceSupervisionTests(unittest.TestCase):
    def test_sampler_input_label_independence_and_reliable_axis_protection(self):
        class Recorder(torch.nn.Module):
            def __init__(self):
                super().__init__();self.output=torch.nn.Parameter(torch.tensor([2.,8.,0.]));self.calls=[]
            def predict(self,x,seed):
                self.calls.append((x.clone(),seed));return self.output.expand(len(x),-1)
        norm=dict(x_mean=np.zeros(38),x_std=np.ones(38),y_mean=np.zeros(3),y_std=np.ones(3))
        x=torch.zeros(2,200,38);x[:,:,-11:-2]=torch.diag(torch.tensor([0.,1.,1.])).flatten();x[:,:,-2]=1
        helper=InferenceSupervision(norm,17,'cpu');model=Recorder()
        loss=helper.loss(model,x,torch.zeros(2,3));loss.backward()
        self.assertAlmostEqual(loss.item(),4/3,places=6)
        self.assertGreater(model.output.grad[0].item(),0.)
        self.assertEqual(model.output.grad[1:].abs().sum().item(),0.)
        helper.loss(model,x,torch.ones(2,3))
        torch.testing.assert_close(model.calls[0][0],model.calls[1][0],rtol=0,atol=0)
        self.assertEqual(model.calls[0][1],17)

    def test_full_ddim_backward_finite_and_rng_unchanged(self):
        norm=dict(x_mean=np.zeros(38),x_std=np.ones(38),y_mean=np.zeros(3),y_std=np.ones(3))
        x=torch.zeros(4,200,38);x[:,:,27:36]=torch.diag(torch.tensor([0.,1.,1.])).flatten();x[:,:,36]=1
        model=ConditionalDiffusion(38,8,100,10);state=torch.get_rng_state().clone()
        loss=InferenceSupervision(norm,17,'cpu').loss(model,x,torch.ones(4,3))
        loss.backward();self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()for p in model.parameters()))
        torch.testing.assert_close(torch.get_rng_state(),state,rtol=0,atol=0)


if __name__=='__main__':unittest.main()
