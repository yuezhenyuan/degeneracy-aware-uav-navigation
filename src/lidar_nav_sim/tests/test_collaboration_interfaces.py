#!/usr/bin/env python3
"""Interface regression checks, no ROS master or simulation needed."""
import sys,unittest,subprocess,tempfile,threading,csv
from pathlib import Path
import numpy as np
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu
from diagnostic_msgs.msg import DiagnosticArray,DiagnosticStatus,KeyValue
import rospy
SCRIPTS=Path(__file__).resolve().parents[1]/'scripts'
sys.path.insert(0,str(SCRIPTS/'navigation'));sys.path.insert(0,str(SCRIPTS/'collaboration'))
from lio_predictor import Predictor
from status_bridge import convert
from transition_geometry import Geometry
from recorder import Recorder

class Interfaces(unittest.TestCase):
    def test_recorder_close_race(self):
        with tempfile.TemporaryDirectory()as tmp:
            p=Path(tmp)/'a.csv';f=p.open('w');r=Recorder.__new__(Recorder)
            r.lock=threading.RLock();r.closed=False;r.files=[f];r.w={'a':csv.writer(f)}
            r.timer=type('Timer',(),{'shutdown':lambda self:None})()
            r.emit('a',[1]);r.flush();r.close();r.flush();r.emit('a',[2]);r.close()
            self.assertEqual(p.read_text().strip(),'1')
    def test_bias_and_gravity_prediction(self):
        p=Predictor.__new__(Predictor);p.bg=np.array([.01,0,0]);p.ba=np.array([.1,0,0]);p.gravity=np.array([0,0,-9.81]);p.p=np.zeros(3);p.v=np.zeros(3);p.q=np.array([0.,0,0,1]);p.t=10.
        for i in range(1,21):
            m=Imu();m.header.stamp=rospy.Time.from_sec(10+i*.005);m.angular_velocity.x=.01;m.linear_acceleration.x=.1;m.linear_acceleration.z=9.81;p.integrate(m)
        np.testing.assert_allclose(p.p,0,atol=1e-12);np.testing.assert_allclose(p.v,0,atol=1e-12);np.testing.assert_allclose(p.q,[0,0,0,1],atol=1e-12)
    def test_status_states_and_covariance(self):
        o=Odometry();o.header.stamp=rospy.Time.from_sec(1.);c=np.diag([1.,2,3,4,5,6]);o.pose.covariance=c.ravel().tolist()
        d={k+str(i):0. for k in ['post_gyro_bias_','post_acc_bias_','post_gravity_']for i in range(3)}
        d.update(scan_geometry_valid=1,scan_ratio=.01)
        for i in range(3):d['scan_weak_'+str(i)]=0.;d['scan_gain_'+str(i)]=1.
        def msg():
            a=DiagnosticArray();a.header=o.header;a.status=[DiagnosticStatus(values=[KeyValue(k,str(v))for k,v in d.items()])];return convert(o,a)
        self.assertEqual(msg().state,msg().HEALTHY);np.testing.assert_allclose(msg().position_covariance,np.diag([1,2,3]).ravel())
        d['scan_gain_0']=.4;self.assertEqual(msg().state,msg().RECOVERING)
        d['scan_weak_0']=1.;self.assertEqual(msg().state,msg().DEGRADED)
        d['scan_geometry_valid']=0.;self.assertEqual(msg().state,msg().INVALID)
    def test_new_scene_connected(self):
        for variant in ['smooth','structured']:
            g=Geometry(variant,SCRIPTS.parent/'config/collaboration.yaml');v=g.validate();self.assertTrue(v['connected_with_body_plus_inflation']);self.assertTrue(all(v['open_joins'].values()))
    def test_covariance_state_order_and_frame(self):
        header=SCRIPTS.parents[1]/'FAST_LIO/include'
        code='''#include "navigation_covariance.hpp"
#include <cassert>
#include <Eigen/Geometry>
int main(){Eigen::Matrix<double,23,23>P=Eigen::Matrix<double,23,23>::Identity();P.diagonal().head<6>()<<1,2,3,10,20,30;P(0,3)=P(3,0)=.2;
Eigen::Matrix3d R=Eigen::AngleAxisd(1.5707963267948966,Eigen::Vector3d::UnitZ()).toRotationMatrix();auto C=navigation_pose_covariance(P,R);assert((C.block<3,3>(0,0)-P.block<3,3>(0,0)).norm()<1e-12);assert(std::abs(C(3,3)-20)<1e-12);assert(std::abs(C(4,4)-10)<1e-12);assert(std::abs(C(0,4)-.2)<1e-12);assert((C-C.transpose()).norm()<1e-12);}'''
        with tempfile.TemporaryDirectory()as tmp:
            f=Path(tmp)/'test.cpp';f.write_text(code);exe=Path(tmp)/'test'
            subprocess.run(['g++','-std=c++14','-O1','-I/usr/include/eigen3','-I'+str(header),str(f),'-o',str(exe)],check=True)
            subprocess.run([str(exe)],check=True)

if __name__=='__main__':unittest.main()
