"""Numerical integration and exact epoch-resume regression; CPU, no simulation."""
import json
import random
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from learning_compensation.common import sha256
from learning_compensation.data.features import FEATURE_NAMES
from learning_compensation.training.formal import train
from learning_compensation.training.checkpoints import capture_rng, restore_rng
from learning_compensation.training.trajectory_validation import TrajectoryValidation, aggregate_scores


def fixture(root, n=4):
    splits={k:[] for k in ('train','validation','test')}
    for index,split in enumerate(splits):
        p=root/split;p.mkdir()
        rng=np.random.RandomState(index)
        x=rng.normal(0,.01,(n,200,38)).astype('float32')
        x[:,:,27:36]=np.diag([0.,1.,1.]).reshape(9);x[:,:,36:]=[1.,.001]
        r=np.broadcast_to(np.eye(3),(n,3,3)).copy();t=np.arange(n)*.1
        truth_v=np.tile([.01,0,0],(n,1));p0=np.tile([2.,0,0],(n,1))
        np.save(p/'x.npy',x)
        np.savez(p/'windows.npz',t=t,y=truth_v,rotation=r,position=p0,velocity=np.zeros((n,3)),
                 truth_position=p0+t[:,None]*truth_v,truth_velocity=truth_v,
                 weak_direction=np.tile([1,0,0],(n,1)),geometry_valid=np.ones(n),gain_min=np.zeros(n))
        manifest=dict(metadata=dict(trajectory_id=split,group_id=split),feature_names=FEATURE_NAMES,
            estimator_lock=dict(source_sha256={'fixture':'unchanged'},binary_sha256='fixture'),
            config=dict(window=dict(samples=200,rate_hz=100),estimator=dict(required_ros_params={})),valid_windows=n)
        (p/'manifest.json').write_text(json.dumps(manifest))
        splits[split]=[dict(path=str(p/'windows.npz'),trajectory_id=split,group_id=split,
            sha256=sha256(p/'windows.npz'),x_sha256=sha256(p/'x.npy'),manifest_sha256=sha256(p/'manifest.json'))]
    path=root/'split.json';path.write_text(json.dumps(dict(splits=splits)));return path,splits


class FormalTraining(unittest.TestCase):
    def test_rng_restores_python_numpy_torch_and_loader(self):
        generator=torch.Generator().manual_seed(3);s=capture_rng(generator)
        first=(random.random(),np.random.rand(),torch.rand(3),torch.rand(3,generator=generator))
        restore_rng(s,generator)
        second=(random.random(),np.random.rand(),torch.rand(3),torch.rand(3,generator=generator))
        self.assertEqual(first[0],second[0]);self.assertEqual(first[1],second[1])
        torch.testing.assert_close(first[2],second[2],rtol=0,atol=0)
        torch.testing.assert_close(first[3],second[3],rtol=0,atol=0)

    def test_independent_origins_and_raw_weak_same_prediction(self):
        class Constant:
            def eval(self):return self
            def predict(self,x,seed):return torch.tensor([.01,1.,0.]).expand(len(x),-1)
        with tempfile.TemporaryDirectory() as tmp:
            _,splits=fixture(Path(tmp))
            norm=dict(x_mean=np.zeros(38),x_std=np.ones(38),y_mean=np.zeros(3),y_std=np.ones(3))
            validator=TrajectoryValidation(splits['train']+splits['validation'])
            report=validator.evaluate(Constant(),norm,torch.device('cpu'),3,17)
            self.assertLess(report['metrics']['weak']['position_rmse_3d_m'],1e-9)
            self.assertGreater(report['metrics']['raw']['position_rmse_3d_m'],.1)
            self.assertEqual(report['metrics']['weak']['trajectories'],2)

    def test_epoch_resume_matches_uninterrupted_training_exactly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);split,_=fixture(root)
            c=dict(seed=7,inference_seed=17,device='cpu',epochs=2,batch_size=3,learning_rate=.001,
                weight_decay=.01,gradient_clip=1.,cpu_threads=1,precision='fp32',
                model=dict(kind='diffusion',hidden_dim=8,diffusion_steps=10,sampling_steps=3))
            config=root/'config.json';config.write_text(json.dumps(c))
            train(split,config,root/'full',finalize=False)
            train(split,config,root/'resumed',stop_after_epoch=1,finalize=False)
            train(split,config,root/'resumed',resume=True,finalize=False)
            a=torch.load(root/'full/last.pt',weights_only=True)
            b=torch.load(root/'resumed/last.pt',weights_only=True)
            self.assertEqual(a['epoch'],2);self.assertEqual(a['global_step'],b['global_step'])
            self.assertEqual(len(b['history']),2)
            for key in a['state_dict']:
                torch.testing.assert_close(a['state_dict'][key],b['state_dict'][key],rtol=0,atol=0)
            self.assertEqual(a['history'][-1]['training_loss'],b['history'][-1]['training_loss'])
            self.assertEqual(a['best'],b['best'])
