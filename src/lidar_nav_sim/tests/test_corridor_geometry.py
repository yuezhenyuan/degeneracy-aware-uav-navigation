#!/usr/bin/env python3
"""Physical invariants for the analytic probe sensor; no ROS master required."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
from corridor_sim import cast_rays, ImuErrorModel, IMU_PROFILES
from corridor_sim import column_centres
from corridor_sim import profile, yaw_profile, body_specific_force
from diagnostics import integrate_imu
from diagnostics import geometry


class ImuErrors(unittest.TestCase):
    def test_ideal_sensor_preserves_input_and_seeded_errors_repeat(self):
        f=np.array([.2,-.1,9.81]);w=np.array([.01,.02,.03])
        ideal=ImuErrorModel();a,b=ideal.measure(f,w,.005)
        np.testing.assert_array_equal(a,f);np.testing.assert_array_equal(b,w)
        one=ImuErrorModel('noisy_bias',13);two=ImuErrorModel('noisy_bias',13)
        for dt in [.005,.01,.002]*20:
            a,b=one.measure(f,w,dt);c,d=two.measure(f,w,dt)
            np.testing.assert_array_equal(a,c);np.testing.assert_array_equal(b,d)
        with self.assertRaises(ValueError):one.measure(f,w,-.01)

    def test_signed_biases_are_sensor_side_and_turn_duration_is_physical(self):
        for sign,name in [(1,'bias_positive'),(-1,'bias_negative')]:
            model=ImuErrorModel(name,7)
            f,w=model.measure([0.,0.,9.81],[0.,0.,.02],.005)
            np.testing.assert_allclose(f-[0.,0.,9.81],sign*np.array([.01,.008,.005]))
            np.testing.assert_allclose(w-[0.,0.,.02],sign*np.array([.0005,.0004,.0003]))
        t=np.linspace(5.,21.,3201)
        angles,rates=np.array([yaw_profile(x,30.,duration=16.) for x in t]).T
        self.assertAlmostEqual(float(np.trapz(rates,t)),np.pi/6,places=9)
        self.assertLess(max(rates),.062)

    def test_noise_statistics_and_random_walk_scale(self):
        model=ImuErrorModel('noisy_bias',32);forces=[];rates=[]
        for _ in range(15000):
            a,b=model.measure(np.zeros(3),np.zeros(3),0.)
            forces.append(a);rates.append(b)
        np.testing.assert_allclose(np.mean(forces,axis=0),IMU_PROFILES['noisy_bias']['acc_bias'],atol=.0007)
        np.testing.assert_allclose(np.std(forces,axis=0),.02,rtol=.03)
        np.testing.assert_allclose(np.std(rates,axis=0),.0005,rtol=.03)
        initial=np.array(IMU_PROFILES['noisy_bias']['acc_bias'])
        changes=[]
        for seed in range(1500):
            model=ImuErrorModel('noisy_bias',seed);model.measure(np.zeros(3),np.zeros(3),4.)
            changes.append(model.acc_bias-initial)
        np.testing.assert_allclose(np.std(changes,axis=0),.0002*np.sqrt(4.),rtol=.07)

    def test_bag_augmentation_changes_only_imu_and_is_reproducible(self):
        import tempfile,json,io
        import rosbag,rospy
        from sensor_msgs.msg import Imu
        from std_msgs.msg import Float64
        from experiments import augment_imu_bag
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);source=root/'source';source.mkdir()
            (source/'metadata.json').write_text(json.dumps({'/experiment/probe_start':1.}))
            with rosbag.Bag(str(source/'smooth.bag'),'w') as bag:
                for i in range(5):
                    stamp=rospy.Time.from_sec(1.+i*.005);msg=Imu();msg.header.stamp=stamp;msg.linear_acceleration.z=9.81
                    bag.write('/sim/imu',msg,stamp);bag.write('/sim/probe_elapsed',Float64(i*.005),stamp)
            settings=dict(distance=8.,duration=20.,heading=0.)
            def messages(path):
                with rosbag.Bag(str(path)) as bag:
                    result=[]
                    for topic,msg,stamp in bag.read_messages():
                        data=io.BytesIO();msg.serialize(data);result.append((topic,stamp.to_nsec(),data.getvalue()))
                    return result
            original=messages(source/'smooth.bag');outputs=[]
            for name in ['one','two']:
                out=root/name;out.mkdir();augment_imu_bag(source,out,'noisy_bias',7,settings);outputs.append(messages(out/'smooth.bag'))
            self.assertEqual(outputs[0],outputs[1])
            self.assertEqual([(x[0],x[1]) for x in original],[(x[0],x[1]) for x in outputs[0]])
            self.assertEqual([x for x in original if x[0]!='/sim/imu'],[x for x in outputs[0] if x[0]!='/sim/imu'])
            self.assertNotEqual([x for x in original if x[0]=='/sim/imu'],[x for x in outputs[0] if x[0]=='/sim/imu'])

    def test_full_three_axis_integrator_uses_roll_rate(self):
        stamps=np.arange(0.,1.0001,.005)
        imu=np.zeros(len(stamps),dtype=[(k,float) for k in ('stamp','ax','ay','az','wx','wy','wz')])
        imu['stamp']=stamps;imu['az']=9.81;imu['wx']=.02
        integrated=integrate_imu(imu)
        self.assertLess(integrated[-1,2],-.03)
        self.assertLess(integrated[-1,5],-.09)


class RayGeometry(unittest.TestCase):
    def test_independent_imu_integration_recovers_eight_metre_motion(self):
        stamps=np.arange(0,26.001,.005)
        for turn in (False,True):
            imu=np.zeros(len(stamps),dtype=[(k,float) for k in ('stamp','ax','ay','az','wz')])
            imu['stamp']=stamps
            for i,t in enumerate(stamps):
                _,_,a=profile(t)
                yaw,rate=yaw_profile(t) if turn else (0.,0.)
                imu['ax'][i],imu['ay'][i],imu['az'][i]=body_specific_force(a,yaw)
                imu['wz'][i]=rate
            result=integrate_imu(imu)
            np.testing.assert_allclose(result[-1,1:4],[8.,0.,0.],atol=1e-5)
            np.testing.assert_allclose(result[-1,4:7],[0.,0.,0.],atol=1e-6)

    def test_turn_gyro_and_body_force_are_consistent(self):
        self.assertEqual(yaw_profile(4.), (0.,0.))
        yaw, rate=yaw_profile(10.)
        self.assertAlmostEqual(yaw,np.pi/2); self.assertEqual(rate,0.)
        t=np.linspace(5.,9.,4001)
        angles,rates=np.array([yaw_profile(x) for x in t]).T
        self.assertAlmostEqual(float(np.trapz(rates,t)),np.pi/2,places=9)
        np.testing.assert_allclose(np.gradient(angles,t)[1:-1],rates[1:-1],atol=3e-7)
        for angle in np.linspace(0,np.pi/2,17):
            c,s=np.cos(angle),np.sin(angle)
            rotation=np.array([[c,-s,0],[s,c,0],[0,0,1.]])
            np.testing.assert_allclose(rotation.dot(body_specific_force(.4,angle)),[.4,0,9.81],atol=1e-14)

    def test_rotated_corridor_changes_from_unconstrained_to_supported(self):
        az,el=np.meshgrid(np.deg2rad(np.arange(-180,180,1.)),np.deg2rad(np.arange(-45,46,2.)))
        rays=np.column_stack((np.cos(el.ravel())*np.cos(az.ravel()),np.cos(el.ravel())*np.sin(az.ravel()),np.sin(el.ravel())))
        angle=np.deg2rad(45.);c,s=np.cos(angle),np.sin(angle)
        rotation=np.array([[c,-s,0],[s,c,0],[0,0,1.]])
        columns=column_centres(120,6,4,18.)
        self.assertTrue(all(x>=18 for x,y in columns))
        d0,v0=cast_rays(np.array([0.,0.,1.5]),rays.dot(rotation),120,6,4,columns)
        empty,ev=cast_rays(np.array([0.,0.,1.5]),rays.dot(rotation),120,6,4,[])
        np.testing.assert_array_equal(v0,ev)
        np.testing.assert_allclose(d0[v0],empty[ev],atol=1e-12)
        weak=geometry(rays[v0]*d0[v0,None])
        self.assertLess(weak['translation_ratio'],.001)
        direction=np.array([weak['weak_direction_'+str(i)] for i in range(3)])
        self.assertGreater(abs(direction.dot([c,s,0.])),.999)
        d1,v1=cast_rays(np.array([24.,0.,1.5]),rays.dot(rotation),120,6,4,columns)
        rich=geometry(rays[v1]*d1[v1,None])
        self.assertGreater(rich['translation_ratio'],.01)

    def test_imu_recovers_motion_along_rotated_corridor(self):
        stamps=np.arange(0,26.001,.005);axis=np.deg2rad(37.)
        imu=np.zeros(len(stamps),dtype=[(k,float) for k in ('stamp','ax','ay','az','wz')]);imu['stamp']=stamps
        for i,t in enumerate(stamps):
            _,_,acceleration=profile(t);yaw,rate=yaw_profile(t)
            imu['ax'][i],imu['ay'][i],imu['az'][i]=body_specific_force(acceleration,yaw,axis)
            imu['wz'][i]=rate
        integrated=integrate_imu(imu)
        np.testing.assert_allclose(integrated[-1,1:4],8*np.array([np.cos(axis),np.sin(axis),0.]),atol=1e-5)

    def test_wall_floor_ceiling_and_range(self):
        rays=np.vstack((np.eye(3),-np.eye(3)))
        distance,valid=cast_rays(np.array([0.,0.,1.5]),rays,80,6,4,[])
        np.testing.assert_allclose(distance,[40,3,2.5,40,3,1.5])
        np.testing.assert_array_equal(valid,[False,True,True,False,True,True])

    def test_cylinder_occludes_wall(self):
        distance,valid=cast_rays(np.array([0.,0.,1.5]),np.array([[1.,0.,0.]]),80,6,4,[(3,0),(6,0)])
        self.assertTrue(valid[0]); self.assertAlmostEqual(distance[0],2.7)

    def test_smooth_corridor_scans_are_axially_invariant(self):
        rng=np.random.RandomState(12)
        rays=rng.normal(size=(2000,3)); rays/=np.linalg.norm(rays,axis=1)[:,None]
        d0,v0=cast_rays(np.array([0.,0.,1.5]),rays,80,6,4,[])
        d1,v1=cast_rays(np.array([8.,0.,1.5]),rays,80,6,4,[])
        np.testing.assert_array_equal(v0,v1)
        np.testing.assert_allclose(d0[v0],d1[v1],atol=1e-12)

    def test_scan_metric_recovers_longitudinal_constraint_with_columns(self):
        yaw,el=np.meshgrid(np.deg2rad(np.arange(-180,180,1.)),np.deg2rad(np.arange(-45,46,2.)))
        rays=np.column_stack((np.cos(el.ravel())*np.cos(yaw.ravel()),np.cos(el.ravel())*np.sin(yaw.ravel()),np.sin(el.ravel())))
        metrics=[]
        for columns in [[],column_centres(80,6,4)]:
            distance,valid=cast_rays(np.array([0.,0.,1.5]),rays,80,6,4,columns)
            metrics.append(geometry(rays[valid]*distance[valid,None]))
        smooth,rich=metrics
        self.assertGreater(abs(smooth['weak_direction_0']),.999)
        self.assertLess(smooth['translation_ratio'],.001)
        self.assertGreater(rich['axis_information_0'],100*smooth['axis_information_0'])


if __name__=='__main__' : unittest.main()
