"""Lightweight tests only. No ROS master, simulator, recorder or model runs."""
import ast
import contextlib
import copy
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from data_collection.common import CONFIG, WORKSPACE, digest, file_hash, write
from data_collection.plan import describe, generate, load, motion_identity, validate_plan
from data_collection.motion import sample, segment, yaw_state
from data_collection.acceptance import classify, inspect, timeline
from data_collection.runner import accepted, build_manifest, failures_used
from data_collection.processes import Processes, start_ticks, same_process


class Plans(unittest.TestCase):
    def test_exact_allocation_and_pilot_identity(self):
        settings, formal, full = load('formal')
        _, _, small = load('pilot')
        self.assertEqual(len(full), 120)
        self.assertEqual(len(small), 12)
        self.assertEqual([sum(r['split']==s for r in full) for s in ('train','validation','test')], [80,20,20])
        self.assertEqual({r['scene']['kind'] for r in small}, {'smooth','mixed','turn_mixed','pillars'})
        self.assertTrue(all(r in full for r in small))
        self.assertEqual(len({r['group_id'] for r in full}), 120)
        self.assertTrue(all(r['motion']['distance_m'] > 8 for r in full))
        self.assertEqual({r['noise']['profile'] for r in small}, {'ideal','low','current','high'})

    def test_explicit_generation_is_repeatable_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory=Path(temporary)
            (directory/'settings.json').write_bytes((CONFIG/'settings.json').read_bytes())
            generate(directory)
            self.assertEqual((directory/'manifest_120.json').read_bytes(), (CONFIG/'manifest_120.json').read_bytes())
            with self.assertRaises(FileExistsError):generate(directory)

    def test_group_noise_versions_cannot_cross_splits(self):
        settings, formal, _ = load('formal')
        bad=copy.deepcopy(formal)
        source=bad['runs'][0]
        target=next(r for r in bad['runs'] if r['split']=='test')
        target['motion']=copy.deepcopy(source['motion'])
        target['scene']=copy.deepcopy(source['scene'])
        target['group_id']=motion_identity(target)
        value=dict(target);value.pop('config_hash');target['config_hash']=digest(value)
        with self.assertRaisesRegex(ValueError,'crosses splits'):validate_plan(bad,settings)

    def test_seed_collision_and_tampering_rejected(self):
        settings, formal, _ = load('formal')
        bad=copy.deepcopy(formal)
        r=bad['runs'][1];r['noise']['seed']=bad['runs'][0]['noise']['seed']
        value=dict(r);value.pop('config_hash');r['config_hash']=digest(value)
        with self.assertRaisesRegex(ValueError,'seed conflict'):validate_plan(bad,settings)
        bad['runs'][2]['motion']['distance_m']+=1
        with self.assertRaises(ValueError):validate_plan(bad,settings)

    def test_plan_entry_cannot_launch_subprocess_or_ros(self):
        from data_collection.__main__ import main
        with patch('subprocess.Popen',side_effect=AssertionError('dry run launched a process')):
            with patch.object(sys,'argv',['collect','plan','--batch','pilot']),contextlib.redirect_stdout(io.StringIO()) as output:
                main()
        self.assertIn('DRY RUN ONLY',output.getvalue())


class Motion(unittest.TestCase):
    def test_analytic_derivatives_and_every_boundary(self):
        _,_,runs=load('formal')
        for run in runs:
            m=run['motion']
            for s in m['segments']:
                dt=s['duration_s']
                for fraction in (.1,.5,.9):
                    t=dt*fraction;epsilon=1e-4
                    p,v,a=segment(t,dt,s['v0_mps'],s['v1_mps'])
                    left=segment(t-epsilon,dt,s['v0_mps'],s['v1_mps'])
                    right=segment(t+epsilon,dt,s['v0_mps'],s['v1_mps'])
                    self.assertAlmostEqual((right[0]-left[0])/(2*epsilon),v,places=6)
                    self.assertAlmostEqual((right[1]-left[1])/(2*epsilon),a,places=6)
                self.assertAlmostEqual(segment(dt,dt,s['v0_mps'],s['v1_mps'])[1],s['v1_mps'])
            end=sample(m,m['dwell_s']+m['duration_s']+1)
            np.testing.assert_allclose(end,[m['distance_m'],0,0],atol=1e-9)

    def test_reused_yaw_force_and_noise_equations_without_importing_ros(self):
        # Read just the original pure functions/class from the existing source.
        tree=ast.parse((WORKSPACE/'src/lidar_nav_sim/scripts/corridor_sim.py').read_text())
        names={'profile','yaw_profile','body_specific_force','ImuErrorModel'}
        selected=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names or isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='IMU_PROFILES' for t in n.targets)]
        namespace={'np':np}
        exec(compile(ast.Module(body=selected,type_ignores=[]),'<existing simulator pure helpers>','exec'),namespace)
        _,_,runs=load('formal')
        for run in runs:
            m=run['motion'];y=m['yaw'];t=y['start_s']+.4*y['duration_s']
            angle,rate=yaw_state(m,t)
            expected=namespace['yaw_profile'](t,y['degrees'],y['start_s'],y['duration_s'])
            np.testing.assert_allclose([angle,rate],expected,atol=1e-12)
            epsilon=1e-4
            derivative=(yaw_state(m,t+epsilon)[0]-yaw_state(m,t-epsilon)[0])/(2*epsilon)
            self.assertAlmostEqual(derivative,rate,places=8)
            force=namespace['body_specific_force'](.1,angle,math.radians(m['heading_degrees']))
            rotation=np.array([[math.cos(angle),-math.sin(angle),0],[math.sin(angle),math.cos(angle),0],[0,0,1]])
            np.testing.assert_allclose(rotation@force-[0,0,9.81],[.1*math.cos(math.radians(m['heading_degrees'])),.1*math.sin(math.radians(m['heading_degrees'])),0],atol=1e-12)
        a=namespace['ImuErrorModel']('noisy_bias',7);b=namespace['ImuErrorModel']('noisy_bias',7)
        for dt in (.005,.007,.004):
            np.testing.assert_array_equal(a.measure([0,0,9.81],[0,0,0],dt),b.measure([0,0,9.81],[0,0,0],dt))


class Integrity(unittest.TestCase):
    def test_operator_stop_does_not_spend_retry_budget(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            write(root/'attempt_001/result.json',dict(execution=dict(interrupted=True)))
            write(root/'attempt_002/result.json',dict(status='collection_damaged'))
            self.assertEqual(failures_used(root),1)

    def test_cleanup_covers_owned_descendant_with_separate_session(self):
        with tempfile.TemporaryDirectory() as temporary:
            manager=Processes(temporary,dict(os.environ))
            code="import subprocess,sys,time; p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(15)'],start_new_session=True);print(p.pid,flush=True);time.sleep(15)"
            manager.launch('sensor',[sys.executable,'-c',code])
            log=Path(temporary)/'sensor.log'
            deadline=time.monotonic()+3
            while not log.read_text().strip() and time.monotonic()<deadline:time.sleep(.01)
            child_pid=int(log.read_text().splitlines()[0])
            identity=dict(pid=child_pid,start_ticks=start_ticks(child_pid))
            manager.capture_descendants()
            try:
                self.assertTrue(any(r['pid']==child_pid for r in manager.records))
            finally:
                manager.close()
            self.assertFalse(same_process(identity))

    def test_mock_bag_acceptance_preserves_large_error_and_distinguishes_failure(self):
        # In-memory ROS-shaped fixtures: NO rosbag writer, ROS node or simulator.
        ns=types.SimpleNamespace
        vector=lambda a:ns(x=float(a[0]),y=float(a[1]),z=float(a[2]))
        def header(stamp,frame):return ns(stamp=ns(to_nsec=lambda stamp=stamp:stamp),frame_id=frame)
        _,_,runs=load('formal')
        run=copy.deepcopy(runs[0])
        run['motion'].update(initial_lateral_m=0.,initial_height_m=1.5,dwell_s=.1,duration_s=.4,post_dwell_s=.2,distance_m=.02,
            yaw=dict(degrees=0.,start_s=.1,duration_s=16.),segments=[dict(duration_s=.2,v0_mps=0.,v1_mps=.1),dict(duration_s=.2,v0_mps=.1,v1_mps=0.)])
        settings=json.loads((CONFIG/'settings.json').read_text());settings['acceptance']['min_aligned_frames']=2
        config=json.loads((WORKSPACE/'learning_compensation/configs/corridor.json').read_text())
        records=[]
        for i in range(161):
            stamp=1000000000+i*5000000
            p,v,a=sample(run['motion'],i*.005)
            imu=ns(header=header(stamp,'sim_probe'),angular_velocity=vector([0,0,0]),linear_acceleration=vector([a,0,9.81]))
            gt=ns(header=header(stamp,'world'),pose=ns(pose=ns(position=vector([p,0,1.5]),orientation=ns(x=0.,y=0.,z=0.,w=1.))),twist=ns(twist=ns(linear=vector([v,0,0]),angular=vector([0,0,0]))))
            records.extend([('/sim/imu',imu,None),('/sim/ground_truth',gt,None)])
            if i%20==0:
                lidar=ns(header=header(stamp,'sim_lidar'),height=1,width=1,point_step=16,is_bigendian=False,fields=[ns(name=k,offset=j*4) for j,k in enumerate(('x','y','z','intensity'))],data=np.array([[1,2,3,1]],dtype='<f4').tobytes())
                odom=copy.deepcopy(gt);odom.header=header(stamp,'camera_init');odom.pose.pose.position=vector([p+50,0,0])
                values={}
                for key,xyz in [('position',[p+50,0,0]),('velocity',[v,0,0]),('gyro_bias',[0,0,0]),('acc_bias',[0,0,0]),('gravity',[0,0,-9.81])]:
                    for j,value in enumerate(xyz):values['post_%s_%d'%(key,j)]=value
                values.update({'world_projection_%d_%d'%(j,k):float(j==k) for j in range(3) for k in range(3)})
                values.update(scan_geometry_valid=1.,scan_ratio=1.,**{'scan_gain_'+str(j):1. for j in range(3)})
                audit=ns(header=header(stamp,''),status=[ns(name='fast_lio/update_audit',values=[ns(key=k,value=str(v)) for k,v in values.items()])])
                records.extend([('/sim/lidar',lidar,None),('/Odometry',odom,None),('/fast_lio/update_audit',audit,None)])
        records.append(('/collection/status',ns(data=json.dumps(dict(motion_start_stamp_ns=1000000000,done=True))),None))
        class FakeBag:
            def __init__(self,*args,**kwargs):pass
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def read_messages(self):return iter(active_records)
        module=ns(Bag=FakeBag)
        spec=dict(run=run,settings=settings,config=config)
        with tempfile.TemporaryDirectory() as temporary,patch.dict(sys.modules,{'rosbag':module}):
            active_records=records
            accepted_result=inspect(temporary,spec,{})
            self.assertEqual(accepted_result['status'],'accepted')
            self.assertAlmostEqual(accepted_result['position_rmse_m_offline_only'],50)
            self.assertTrue(accepted_result['training_eligible'])
            active_records=[item for item in records if item[0] not in ('/Odometry','/fast_lio/update_audit')]
            failed=inspect(temporary,spec,{})
            self.assertEqual(failed['status'],'complete_localization_failed')
            self.assertFalse(failed['training_eligible'])
            active_records=records
            Path(temporary,'sensors.bag.active').write_bytes(b'fixture')
            self.assertEqual(inspect(temporary,spec,{})['status'],'collection_damaged')

    def test_classification_never_uses_large_position_error(self):
        self.assertEqual(classify(True,True,True),'accepted')
        self.assertEqual(classify(True,True,False),'complete_localization_failed')
        self.assertEqual(classify(False,True,True),'collection_damaged')
        self.assertEqual(classify(True,False,True),'motion_execution_failed')
        self.assertEqual(timeline([1,2,4],1),[dict(start_ns=2,end_ns=4,reason='timestamp_gap')])

    def test_resume_requires_seal_hashes_and_exact_configuration(self):
        _,_,runs=load('formal');run=runs[0]
        with tempfile.TemporaryDirectory() as temporary:
            p=Path(temporary)
            self.assertIsNone(accepted(p,run,'version'))
            (p/'sensors.bag').write_bytes(b'fixture, not a real ROS recording')
            write(p/'manifest.json',dict(run_config_hash=run['config_hash'],metadata=dict(split=run['split'],group_id=run['group_id'])))
            report=dict(status='accepted',sensor_integrity_ok=True,motion_execution_ok=True)
            write(p/'acceptance.json',report);write(p/'result.json',report)
            write(p/'complete.json',dict(run_id=run['run_id'],config_hash=run['config_hash'],provenance_id='version',status='accepted',
                  files={n:file_hash(p/n) for n in ('sensors.bag','manifest.json','acceptance.json','result.json')}))
            self.assertIsNotNone(accepted(p,run,'version'))
            self.assertIsNone(accepted(p,run,'other_version'))
            (p/'sensors.bag').write_bytes(b'corrupted')
            self.assertIsNone(accepted(p,run,'version'))

    def test_initial_offset_uses_same_label_frame_contract(self):
        _,_,runs=load('formal')
        config=json.loads((WORKSPACE/'learning_compensation/configs/corridor.json').read_text())
        version=dict(estimator={},git_commit='fixture',base_config_sha256='fixture',master_manifest_hash='fixture',id='fixture')
        for run in runs:
            m=build_manifest(run,config,version)
            t=np.array(m['config']['truth_to_estimate']['translation_m'])
            self.assertAlmostEqual(np.linalg.norm(t[:2]),abs(run['motion']['initial_lateral_m']))
            self.assertEqual(t[2],-run['motion']['initial_height_m'])
            self.assertEqual(m['metadata']['split'],run['split'])

    def test_owned_process_cleanup_preserves_unrelated_process(self):
        # Harmless short-lived Python processes; no ROS/simulation is involved.
        with tempfile.TemporaryDirectory() as temporary:
            unrelated=subprocess.Popen([sys.executable,'-c','import time;time.sleep(15)'])
            try:
                manager=Processes(temporary,dict(os.environ))
                child=manager.launch('sensor',[sys.executable,'-c','import time;time.sleep(15)'])
                self.assertTrue(same_process(dict(pid=child.pid,start_ticks=start_ticks(child.pid))))
                manager.close()
                self.assertIsNotNone(child.poll())
                self.assertIsNone(unrelated.poll())
            finally:
                unrelated.terminate();unrelated.wait(timeout=5)


if __name__=='__main__':unittest.main()
