"""Lightweight mathematical/causal-prefix tests, no simulation."""
import unittest
import numpy as np
import torch
from .models import CrossTransformer,ResidualMLP
from .training import batch,fit_normalization,metrics
from .data import HISTORY_DIM,RECOVERY_DIM,CONTEXT_DIM

class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7);torch.set_num_threads(2)
        rng=np.random.RandomState(7)
        self.es=[]
        for h,r in [(15,8),(8,3)]:
            self.es.append(dict(history=rng.randn(h,HISTORY_DIM).astype('float32'),recovery=rng.randn(r,RECOVERY_DIM).astype('float32'),context=rng.randn(CONTEXT_DIM).astype('float32'),history_time=np.arange(h,dtype='float32')*.1,recovery_time=2+np.arange(r,dtype='float32')*.1))
        self.stats=fit_normalization(self.es)
    def test_padding_and_gradients(self):
        for cls in [CrossTransformer,ResidualMLP]:
            m=cls();m.eval();b=batch(self.es,self.stats,'cpu')
            p=m(b);q=m(batch(self.es[1:],self.stats,'cpu'))
            self.assertTrue(torch.allclose(p[1:],q,atol=2e-6))
            for key in ('history','recovery'):
                b[key][b[key+'_mask']]=12345
            self.assertTrue(torch.allclose(p,m(b),atol=2e-6))
            fresh=m(batch(self.es,self.stats,'cpu'))
            loss=torch.nn.functional.huber_loss(fresh,torch.ones_like(fresh));loss.backward()
            self.assertTrue(all(torch.isfinite(x.grad).all() for x in m.parameters() if x.grad is not None))
    def test_causal_extraction_and_angle_unit(self):
        from .data import extract_inputs
        import copy
        rows=[]
        for i in range(65):
            row=dict(stamp=i*.1,scan_geometry_valid=1.)
            for prefix in ('pre_position_','post_position_','pre_velocity_','post_velocity_',
                           'post_gyro_bias_','post_acc_bias_','post_gravity_','post_euler_',
                           'scan_weak_world_','scan_gain_','scan_eigenvalue_'):
                for j in range(3):row[prefix+str(j)]=0.
            row['scan_weak_world_0']=1.
            row['post_euler_2']=i*.01*57.3
            for j in range(3):
                row['scan_gain_'+str(j)]=0. if i<30 and j==0 else 1.
                row['scan_eigenvalue_'+str(j)]=float(j+1)
                for k in range(3):row['world_projection_%d_%d'%(j,k)]=float(j==k)
            rows.append(row)
        it=np.arange(-.1,6.6,.005);imu=np.ones((len(it),6))
        e=extract_inputs(rows,it,imu)[0][0]
        changed=copy.deepcopy(rows)
        for row in changed[50:]:
            row['post_position_0']=1e6;row['post_velocity_0']=-1e6
        changed_imu=imu.copy();changed_imu[it>4.9]=1e6
        f=extract_inputs(changed,it,changed_imu)[0][0]
        for key in ('history','recovery','context'):
            self.assertTrue(np.allclose(e[key],f[key]))
        self.assertAlmostEqual(float(e['history'][1,11]),.01,places=6)

    def test_correction_sign(self):
        e=dict(errors=np.tile([2.,0.,0.],(10,1)),trigger=3,recovery_index=2,direction=np.array([1.,0.,0.]))
        self.assertLess(metrics(e,-2.)['full_rmse'],metrics(e,0.)['full_rmse'])
        self.assertGreater(metrics(e,2.)['full_rmse'],metrics(e,0.)['full_rmse'])

if __name__=='__main__':unittest.main()
