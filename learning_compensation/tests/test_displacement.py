"""Synthetic checks only; no simulation or real test split access."""
import tempfile
import json
import unittest
from pathlib import Path
import numpy as np
import torch
from learning_compensation.training.displacement import integrated_loss, SequenceDisplacement
from learning_compensation.tests.test_formal_training import fixture
from learning_compensation.models.diffusion import ConditionalDiffusion
from learning_compensation.training.formal import train


class DisplacementTests(unittest.TestCase):
    def test_irregular_dt_rotation_projection_and_signed_gradient(self):
        # Two intervals: 0.1 and 0.3 seconds. Body x -> world y.
        prediction = torch.tensor([[[2., 9., 0.]]*3], requires_grad=True)
        target = torch.tensor([[[1., 0., 0.]]*3])
        rotation = torch.tensor([[[[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]]]*3])
        weak = torch.diag(torch.tensor([1.,0.,0.])).expand(1,3,3,3)
        loss = integrated_loss(prediction,target,rotation,weak,torch.tensor([[.1,.3]]),1.)
        self.assertAlmostEqual(loss.item(),1/3,places=6)
        loss.backward()
        self.assertTrue((prediction.grad[...,0]>0).all())
        self.assertEqual(prediction.grad[...,1:].abs().max().item(),0.)

    def test_sequences_never_cross_trajectories_and_ddim_gradients_finite(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, splits = fixture(Path(tmp), n=8)
            norm=dict(x_mean=np.zeros(38), x_std=np.ones(38),y_mean=np.zeros(3),y_std=np.ones(3))
            config=dict(endpoints=4,sequence_batch_size=2,max_gap_s=.3,min_duration_s=.29,max_duration_s=.31)
            seq=SequenceDisplacement(splits['train']+splits['validation'],norm,config,7,17,'cpu')
            self.assertEqual(seq.ends[-1],10)
            a=seq.sample(3);b=seq.sample(3)
            for x,y in zip(a,b):torch.testing.assert_close(x,y,rtol=0,atol=0)
            self.assertEqual(a[0].shape,(2,4,200,38))
            torch.testing.assert_close(a[-1],torch.full((2,3),.1))
            model=ConditionalDiffusion(38,8,10,3)
            state=torch.get_rng_state().clone()
            loss=seq.loss(model,3);loss.backward()
            torch.testing.assert_close(torch.get_rng_state(),state,rtol=0,atol=0)
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.parameters()),0.)

    def test_discontinuities_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, splits = fixture(Path(tmp),n=4)
            p=Path(splits['train'][0]['path'])
            with np.load(p) as z:d={k:z[k]for k in z.files}
            d['t']=np.array([0.,.1,10.,10.1]);np.savez(p,**d)
            norm=dict(x_mean=np.zeros(38),x_std=np.ones(38),y_mean=np.zeros(3),y_std=np.ones(3))
            with self.assertRaisesRegex(ValueError,'No continuous'):
                SequenceDisplacement(splits['train'],norm,dict(endpoints=3,sequence_batch_size=1,
                    max_gap_s=.3,min_duration_s=.1,max_duration_s=12),7,17,'cpu')

    def test_actual_trainer_auxiliary_and_no_test_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);split,splits=fixture(root,n=5)
            # Test data deliberately inaccessible: training must not touch it.
            splits['test'][0]['path']='/does/not/exist/windows.npz'
            split.write_text(json.dumps(dict(splits=splits)))
            c=dict(seed=7,inference_seed=17,device='cpu',epochs=1,batch_size=4,
                learning_rate=.001,weight_decay=.01,gradient_clip=1.,cpu_threads=1,
                train_validation_only=True,model=dict(kind='diffusion',hidden_dim=8,diffusion_steps=10,sampling_steps=3),
                displacement=dict(weight=1.,endpoints=3,sequence_batch_size=1,max_gap_s=.3,min_duration_s=.19,max_duration_s=.21))
            config=root/'config.json';config.write_text(json.dumps(c))
            history=train(split,config,root/'result',finalize=False)
            self.assertGreater(history[0]['training_displacement_mse'],0.)
            self.assertAlmostEqual(history[0]['training_loss'],history[0]['training_reconstruction_mse']+history[0]['training_displacement_mse'],places=6)


if __name__ == '__main__':unittest.main()
