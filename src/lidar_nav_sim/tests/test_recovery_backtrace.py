import importlib.util,unittest
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parents[1]/'scripts/collaboration/recovery_backtrace.py'
s=importlib.util.spec_from_file_location('backtrace',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
class BacktraceTests(unittest.TestCase):
 def test_constant_bias_sign_and_existing_position_update(self):
  z=np.zeros((10,3));post=z.copy();post[:,0]=.01;pos=z.copy();pos[:,0]=.01
  a=m.backtrace(10,[1,0,0],z,post,z,pos)
  self.assertAlmostEqual(a['delta_v_mps'],.1);self.assertAlmostEqual(a['extra_position_correction_m'],.4)
 def test_real_braking_is_not_a_measurement_correction(self):
  v=np.zeros((10,3));v[:,0]=np.linspace(1,0,10);z=np.zeros_like(v)
  self.assertEqual(m.backtrace(10,[1,0,0],v,v,z,z)['extra_position_correction_m'],0)
 def test_rotated_axis_and_eigenvector_sign(self):
  u=np.array([1,1,0])/np.sqrt(2);z=np.zeros((5,3));post=np.tile(.02*u,(5,1))
  a=m.backtrace(10,u,z,post,z,z);b=m.backtrace(10,-u,z,post,z,z)
  np.testing.assert_allclose(a['correction_vector'],b['correction_vector']);np.testing.assert_allclose(a['correction_vector'],.5*u)
 def test_episode_is_detected_from_health_and_handles_sign_flips(self):
  states=[1]*4+[2]*12+[3]*4+[1]*12;t=np.arange(len(states))*.1;u=np.tile([0,1,0],(len(t),1));u[::2]*=-1
  episodes,_=m.detect_episodes(t,states,np.ones(len(t)),u)
  self.assertEqual(episodes[0]['start'],4);self.assertEqual(episodes[0]['recovery'],16);self.assertAlmostEqual(episodes[0]['T'],1.2)
  np.testing.assert_allclose(episodes[0]['direction'],[0,1,0])
 def test_unrecovered_segment_is_rejected(self):
  t=np.arange(15)*.1;e,r=m.detect_episodes(t,[2]*15,[True]*15,np.tile([1,0,0],(15,1)))
  self.assertEqual(e,[]);self.assertEqual(len(r),1)
if __name__=='__main__':unittest.main()
