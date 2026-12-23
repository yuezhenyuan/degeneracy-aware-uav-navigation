#!/usr/bin/env python3
import importlib.util,unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
p=Path(__file__).resolve().parents[1]/'scripts/collaboration/recovery_coordinator.py'
spec=importlib.util.spec_from_file_location('recovery_coordinator',p);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
class RecoveryTests(unittest.TestCase):
 def setUp(self):
  self.now=100.;self.calls=[];self.events=[];self.c=module.Coordinator.__new__(module.Coordinator)
  self.c.phase='IDLE';self.c.msg=None;self.c.weak_frames=0;self.c.healthy_frames=0;self.c.request=False;self.c.settled=None;self.c.once=False
  self.c.pause=lambda value:self.calls.append(('pause',value)) or NS(success=True,message='ok')
  self.c.reset=lambda:self.calls.append(('reset',)) or NS(success=True,message='{}')
  self.c.ready=lambda:NS(success=False,message='{}')
  self.c.event=lambda *a,**kw:self.events.append((a,kw))
  self.patch=patch.object(module.rospy.Time,'now',side_effect=lambda:NS(to_sec=lambda:self.now));self.patch.start()
 def tearDown(self):self.patch.stop()
 def status(self,state,speed=0.,valid=True):
  m=NS(state=state,geometry_valid=valid,DEGRADED=2,RECOVERING=3,HEALTHY=1,header=NS(stamp=NS(to_sec=lambda:self.now)),odometry=NS(twist=NS(twist=NS(linear=NS(x=speed,y=0.,z=0.)))))
  self.c.status(m)
 def recovering(self):
  for _ in range(10):self.status(2)
  self.status(3,.7);self.c.tick(None)
 def test_healthy_start_does_not_clear(self):
  for _ in range(30):self.status(1);self.c.tick(None)
  self.assertEqual(self.calls,[])
 def test_invalid_geometry_does_not_trigger(self):
  for _ in range(10):self.status(2)
  self.status(1,valid=False);self.c.tick(None);self.assertEqual(self.calls,[])
 def test_brake_precedes_clear_and_observation_precedes_resume(self):
  self.recovering();self.assertEqual(self.calls,[('pause',True)])
  for _ in range(6):self.status(1,.2);self.c.tick(None)
  self.assertEqual(self.calls,[('pause',True)])
  self.status(1);self.c.tick(None);self.now+=.6;self.status(1);self.c.tick(None)
  self.assertEqual(self.calls[-1],('reset',));self.assertEqual(self.c.phase,'OBSERVE')
  self.c.tick(None);self.assertNotIn(('pause',False),self.calls)
  self.c.ready=lambda:NS(success=True,message='{"frames":10,"unknown_blocked":true}')
  self.c.tick(None);self.assertEqual(self.calls[-1],('pause',False));self.assertEqual(self.c.phase,'RESUMED')
 def test_pause_failure_never_resumes(self):
  self.c.pause=lambda value:NS(success=False,message='no odom');self.recovering();self.c.tick(None)
  self.assertEqual(self.c.phase,'FAILED');self.assertEqual(self.calls,[])
if __name__=='__main__':unittest.main()
