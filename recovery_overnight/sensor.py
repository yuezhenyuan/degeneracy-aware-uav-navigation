"""Reuses corridor renderer and existing stochastic IMU; truth is not estimator input."""
import argparse,json,sys,threading,time
import numpy as np
from .kinematics import pose
from .common import read

def run(path):
    import rospy
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Imu
    from std_msgs.msg import Float64,String
    from std_srvs.srv import Trigger,TriggerResponse
    from data_collection.common import WORKSPACE
    sys.path.insert(0,str(WORKSPACE/'src/lidar_nav_sim/scripts'))
    from corridor_sim import Lidar,ImuErrorModel
    spec=read(path);run=spec['run'];m=run['motion'];scene=run['scene'];noise=run['noise']
    rospy.init_node('collection_sensor')
    for k in ('length','width','spacing','pillars','pillar_start','pillar_end'):rospy.set_param('~'+k,scene[k])
    rospy.set_param('~heading_degrees',m['heading_degrees']);rospy.set_param('/experiment/scene',scene)
    rospy.set_param('/experiment/trajectory',m);rospy.set_param('/experiment/yaw',m['yaw'])
    model=ImuErrorModel('noisy_bias',noise['seed']);model.settings.update(noise)
    model.acc_bias=np.array(noise['acc_bias']);model.gyro_bias=np.array(noise['gyro_bias'])
    rospy.set_param('/experiment/imu_model',model.settings)
    gt_pub=rospy.Publisher('/sim/ground_truth',Odometry,queue_size=100)
    imu_pub=rospy.Publisher('/sim/imu',Imu,queue_size=1000)
    status_pub=rospy.Publisher('/collection/status',String,queue_size=20,latch=True)
    elapsed_pub=rospy.Publisher('/sim/probe_elapsed',Float64,queue_size=5)
    lock=threading.Lock();state=dict(start=None,last=None,status=0)
    def start(_):
        with lock:
            if state['start']is not None:return TriggerResponse(False,'Already started')
            state['start']=rospy.Time.now();return TriggerResponse(True,'Ready: motion started')
    rospy.Service('/collection/start_motion',Trigger,start);renderer=Lidar()
    def tick(_):
        with lock:
            now=rospy.Time.now();t=-1. if state['start']is None else(now-state['start']).to_sec()
            p,v,a,rot,omega,force=pose(m,t);dt=.005 if state['last']is None else(now-state['last']).to_sec()
            if dt<0:raise RuntimeError('Clock reversed')
            measured,w=model.measure(force,omega,dt);state['last']=now
            gt=Odometry();gt.header.stamp=now;gt.header.frame_id='world';gt.child_frame_id='sim_probe'
            gt.pose.pose.position.x,gt.pose.pose.position.y,gt.pose.pose.position.z=map(float,p)
            gt.pose.pose.orientation.x,gt.pose.pose.orientation.y,gt.pose.pose.orientation.z,gt.pose.pose.orientation.w=map(float,rot.as_quat())
            gt.twist.twist.linear.x,gt.twist.twist.linear.y,gt.twist.twist.linear.z=map(float,v)
            gt.twist.twist.angular.x,gt.twist.twist.angular.y,gt.twist.twist.angular.z=map(float,omega)
            im=Imu();im.header.stamp=now;im.header.frame_id='sim_probe';im.orientation.w=1;im.orientation_covariance=[-1.]+[0.]*8
            im.angular_velocity.x,im.angular_velocity.y,im.angular_velocity.z=map(float,w)
            im.linear_acceleration.x,im.linear_acceleration.y,im.linear_acceleration.z=map(float,measured)
            im.angular_velocity_covariance=(np.eye(3)*noise['gyro_sigma']**2).ravel().tolist();im.linear_acceleration_covariance=(np.eye(3)*noise['acc_sigma']**2).ravel().tolist()
            gt_pub.publish(gt);imu_pub.publish(im);elapsed_pub.publish(Float64(t))
            if now.to_sec()-state['status']>=.2:
                status_pub.publish(String(json.dumps(dict(run_id=run['run_id'],stamp_ns=now.to_nsec(),motion_start_stamp_ns=None if state['start']is None else state['start'].to_nsec(),elapsed_s=t,done=t>=m['dwell_s']+m['duration_s']+m['post_dwell_s'],true_acc_bias=model.acc_bias.tolist(),true_gyro_bias=model.gyro_bias.tolist()))));state['status']=now.to_sec()
    rospy.Timer(rospy.Duration(.005),tick);rospy.spin()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--spec',required=True);a=p.parse_args();run(a.spec)
