#!/usr/bin/env python3
"""Corridor simulator: scene geometry, prescribed motion, configurable IMU and LiDAR.

Truth feeds sensor generation, evaluation and display only. This node does not
implement a flight controller; FAST-LIO never subscribes to reference poses.
"""
import sys
from pathlib import Path
import threading
import numpy as np
import rospy
import tf2_ros
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2, PointField, Imu
from sensor_msgs import point_cloud2
from std_msgs.msg import Header, Float64
from tf.transformations import quaternion_matrix


# ==========================================================================
# 1. Scene surfaces and optional column zone
# ==========================================================================

def column_centres(length, width, spacing, pillar_start=-1e9, pillar_end=1e9):
    return [(float(cx + (0.7 if side == 1 else 0)), float(side*(width/2-.65)))
            for cx in np.arange(-length/2+spacing,length/2,spacing) for side in (-1,1) if pillar_start <= cx + (0.7 if side == 1 else 0) <= pillar_end]

def make_corridor(length=80., width=6., height=4., spacing=4., pillars=False, step=.1, pillar_start=-1e9, pillar_end=1e9, heading_degrees=0.):
    if min(length,width,height,step) <= 0 or (pillars and spacing <= 0):
        raise ValueError('Dimensions, resolution, and enabled pillar spacing must be positive')
    points=[]
    def plane(axis, value, a, b):
        u,v=np.meshgrid(a,b)
        xyz=np.zeros((u.size,3),dtype=np.float32)
        other=[i for i in range(3) if i!=axis]
        xyz[:,axis]=value; xyz[:,other[0]]=u.ravel(); xyz[:,other[1]]=v.ravel()
        points.append(xyz)
    x=np.arange(-length/2,length/2+step*.5,step)
    y=np.arange(-width/2,width/2+step*.5,step)
    z=np.arange(0,height+step*.5,step)
    for zz in (0,height): plane(2,zz,x,y)
    for yy in (-width/2,width/2): plane(1,yy,x,z)
    for xx in (-length/2,length/2): plane(0,xx,y,z)
    if pillars:
        radius=.3
        for cx,cy in column_centres(length,width,spacing,pillar_start,pillar_end):
            angle,zz=np.meshgrid(np.arange(0,2*np.pi,step/radius),z)
            points.append(np.column_stack((cx+radius*np.cos(angle.ravel()),cy+radius*np.sin(angle.ravel()),zz.ravel())))
    yaw=np.deg2rad(heading_degrees);c,s=np.cos(yaw),np.sin(yaw)
    rotation=np.array([[c,-s,0],[s,c,0],[0,0,1.]])
    return np.vstack(points).dot(rotation.T).astype(np.float32)

class Scene:
    def __init__(self):
        settings={k:rospy.get_param('~'+k,v) for k,v in dict(length=80.,width=6.,height=4.,spacing=4.,pillars=False,step=.1,pillar_start=-1e9,pillar_end=1e9,heading_degrees=0.).items()}
        xyz=make_corridor(**settings)
        rospy.set_param('/experiment/scene',settings)
        fields=[PointField(name=n,offset=i*4,datatype=PointField.FLOAT32,count=1) for i,n in enumerate(('x','y','z','intensity'))]
        cloud=point_cloud2.create_cloud(Header(frame_id='world'),fields,np.column_stack((xyz,np.ones(len(xyz)))))
        pub=rospy.Publisher('/sim/global_cloud',PointCloud2,queue_size=1,latch=True)
        rospy.loginfo('Corridor: %s; points=%d',settings,len(xyz))

        def publish(event):
            cloud.header.stamp=rospy.Time.now()
            pub.publish(cloud)
        publish(None)
        self.timer=rospy.Timer(rospy.Duration(2.),publish)


# ==========================================================================
# 2. Shared motion profile, body specific force and IMU/reference publisher
# ==========================================================================

def profile(elapsed, distance=8., duration=20., dwell=3.):
    if elapsed < dwell: return 0.,0.,0.
    if elapsed >= dwell+duration: return distance,0.,0.
    u=(elapsed-dwell)/duration
    p=distance*(10*u**3-15*u**4+6*u**5)
    v=distance/duration*(30*u**2-60*u**3+30*u**4)
    a=distance/duration**2*(60*u-180*u**2+120*u**3)
    return p,v,a

def yaw_profile(elapsed, degrees=90., start=5., duration=4.):
    """Smooth turn; radians and body yaw rate in radians/second."""
    angle, rate, _ = profile(elapsed, np.deg2rad(degrees), duration, start)
    return angle, rate

def body_specific_force(acceleration, yaw, axis_yaw=0.):
    return np.array([acceleration*np.cos(axis_yaw-yaw), acceleration*np.sin(axis_yaw-yaw), 9.81])

# Per-sample white-noise standard deviation (not continuous noise density).
# Bias random walk uses units /sqrt(s). These are explicit synthetic test
# settings, not a calibration of any particular physical IMU.
IMU_PROFILES={
    'ideal':dict(acc_sigma=0.,gyro_sigma=0.,acc_bias=[0.,0.,0.],gyro_bias=[0.,0.,0.],acc_rw=0.,gyro_rw=0.),
    'bias_positive':dict(acc_sigma=0.,gyro_sigma=0.,acc_bias=[.01,.008,.005],gyro_bias=[.0005,.0004,.0003],acc_rw=0.,gyro_rw=0.),
    'bias_negative':dict(acc_sigma=0.,gyro_sigma=0.,acc_bias=[-.01,-.008,-.005],gyro_bias=[-.0005,-.0004,-.0003],acc_rw=0.,gyro_rw=0.),
    'noisy_bias':dict(acc_sigma=.02,gyro_sigma=.0005,acc_bias=[.01,-.008,.005],gyro_bias=[.0005,-.0004,.0003],acc_rw=.0002,gyro_rw=.00001),
    'stress':dict(acc_sigma=.05,gyro_sigma=.002,acc_bias=[.04,-.03,.02],gyro_bias=[.002,-.0015,.001],acc_rw=.001,gyro_rw=.00005),
}

class ImuErrorModel:
    """Sensor-side errors only. Bias truth is never passed into FAST-LIO."""
    def __init__(self,profile='ideal',seed=7):
        if profile not in IMU_PROFILES:raise ValueError('Unknown IMU profile: '+profile)
        self.settings=dict(IMU_PROFILES[profile],profile=profile,seed=int(seed),noise_units='per_sample_std',bias_random_walk_units='per_sqrt_second',nominal_sample_rate_hz=200.,acc_units='m/s^2',gyro_units='rad/s',random_walk_discretization='bias += density * sqrt(actual_dt_seconds) * N(0,1)')
        self.rng=np.random.RandomState(seed)
        self.acc_bias=np.array(self.settings['acc_bias'],dtype=float)
        self.gyro_bias=np.array(self.settings['gyro_bias'],dtype=float)

    def measure(self,force,omega,dt):
        if not np.isfinite(dt) or dt<0:raise ValueError('IMU dt must be finite and nonnegative')
        self.acc_bias+=self.settings['acc_rw']*np.sqrt(dt)*self.rng.normal(size=3)
        self.gyro_bias+=self.settings['gyro_rw']*np.sqrt(dt)*self.rng.normal(size=3)
        measured_force=np.asarray(force)+self.acc_bias+self.settings['acc_sigma']*self.rng.normal(size=3)
        measured_omega=np.asarray(omega)+self.gyro_bias+self.settings['gyro_sigma']*self.rng.normal(size=3)
        return measured_force,measured_omega

class Probe:
    def __init__(self):
        self.start=None
        self.lock=threading.Lock()
        self.height=rospy.get_param('~initial_height',1.5)
        self.distance=rospy.get_param('~distance',8.)
        self.duration=rospy.get_param('~duration',20.)
        self.axis_yaw=np.deg2rad(rospy.get_param('~heading_degrees',0.))
        rospy.set_param('/experiment/trajectory',dict(distance=self.distance,duration=self.duration,dwell=3.,heading_degrees=float(np.rad2deg(self.axis_yaw))))
        self.yaw_mode=rospy.get_param('~yaw_mode','none')
        if self.yaw_mode not in ('none','turn'): raise ValueError('yaw_mode must be none or turn')
        self.yaw_degrees=rospy.get_param('~yaw_degrees',90.)
        self.yaw_duration=rospy.get_param('~yaw_duration',4.)
        rospy.set_param('/experiment/yaw',dict(mode=self.yaw_mode,degrees=self.yaw_degrees,start_s=5.,duration_s=self.yaw_duration))
        self.imu_errors=ImuErrorModel(rospy.get_param('~imu_profile','ideal'),rospy.get_param('~imu_seed',7))
        self.imu_last_stamp=None
        self.acc_measurement_covariance=(np.eye(3)*self.imu_errors.settings['acc_sigma']**2).ravel().tolist()
        self.gyro_measurement_covariance=(np.eye(3)*self.imu_errors.settings['gyro_sigma']**2).ravel().tolist()
        rospy.set_param('/experiment/imu_model',self.imu_errors.settings)
        self.acc_bias=rospy.get_param('~acc_bias_x',0.)
        rospy.set_param('/experiment/acc_bias_x',self.acc_bias)
        self.gt=rospy.Publisher('/sim/ground_truth',Odometry,queue_size=20)
        self.imu=rospy.Publisher('/sim/imu',Imu,queue_size=100)
        self.elapsed=rospy.Publisher('/sim/probe_elapsed',Float64,queue_size=1)
        rospy.Subscriber('/Odometry',Odometry,self.ready,queue_size=1)
        rospy.Timer(rospy.Duration(.005),self.tick)

    def ready(self,msg):
        with self.lock:
            if self.start is None:
                self.start=rospy.Time.now().to_sec()
                rospy.set_param('/experiment/probe_start',self.start)
                rospy.loginfo('LIO initialized; starting identical fixed-trajectory probe')

    def tick(self,event):
        now=rospy.Time.now()
        t=-1. if self.start is None else now.to_sec()-self.start
        p,v,a=profile(t,self.distance,self.duration)
        yaw,rate=yaw_profile(t,self.yaw_degrees,duration=self.yaw_duration) if self.yaw_mode=='turn' else (0.,0.)
        force=body_specific_force(a,yaw,self.axis_yaw); force[0]+=self.acc_bias
        odom=Odometry(); odom.header.stamp=now; odom.header.frame_id='world'; odom.child_frame_id='sim_probe'
        odom.pose.pose.position.x=p*np.cos(self.axis_yaw); odom.pose.pose.position.y=p*np.sin(self.axis_yaw); odom.pose.pose.position.z=self.height; odom.pose.pose.orientation.z=np.sin(yaw/2); odom.pose.pose.orientation.w=np.cos(yaw/2)
        odom.twist.twist.linear.x=v*np.cos(self.axis_yaw); odom.twist.twist.linear.y=v*np.sin(self.axis_yaw)
        dt=.005 if self.imu_last_stamp is None else max(0.,now.to_sec()-self.imu_last_stamp)
        self.imu_last_stamp=now.to_sec()
        force,omega=self.imu_errors.measure(force,[0.,0.,rate],dt)
        imu=Imu(); imu.header.stamp=now; imu.header.frame_id='sim_probe'
        imu.orientation.w=1.;imu.orientation_covariance=[-1.]+[0.]*8 # No truth attitude in sensor data.
        imu.angular_velocity.x,imu.angular_velocity.y,imu.angular_velocity.z=omega
        imu.linear_acceleration_covariance=self.acc_measurement_covariance
        imu.angular_velocity_covariance=self.gyro_measurement_covariance
        odom.twist.twist.angular.z=rate
        imu.linear_acceleration.x=force[0]; imu.linear_acceleration.y=force[1]; imu.linear_acceleration.z=force[2]
        self.gt.publish(odom); self.imu.publish(imu); self.elapsed.publish(Float64(t))

# ==========================================================================
# 3. Analytic ray casting and LiDAR publisher
# ==========================================================================

def cast_rays(origin, directions, length, width, height, columns, min_range=.3, max_range=15.):
    # All origins are inside the box; its first positive plane intersection
    # is the box exit. Cylinders can only replace it with a closer hit.
    hit=np.full(len(directions),np.inf)
    for axis,lo,hi in [(0,-length/2,length/2),(1,-width/2,width/2),(2,0,height)]:
        d=directions[:,axis]
        bound=np.where(d>0,hi,lo)
        t=np.divide(bound-origin[axis],d,out=np.full(len(d),np.inf),where=abs(d)>1e-10)
        hit=np.minimum(hit,np.where(t>0,t,np.inf))
    aa=directions[:,0]**2+directions[:,1]**2
    for cx,cy in columns:
        ox,oy=origin[0]-cx,origin[1]-cy
        bb=2*(directions[:,0]*ox+directions[:,1]*oy)
        cc=ox*ox+oy*oy-.3**2
        disc=bb*bb-4*aa*cc
        t=np.divide(-bb-np.sqrt(np.maximum(disc,0)),2*aa,out=np.full(len(aa),np.inf),where=aa>1e-10)
        zz=origin[2]+t*directions[:,2]
        valid=(disc>=0)&(t>0)&(zz>=0)&(zz<=height)
        hit=np.minimum(hit,np.where(valid,t,np.inf))
    valid=(hit>=min_range)&(hit<=max_range)
    return hit,valid

class Lidar:
    def __init__(self):
        self.odom=None
        self.tf=tf2_ros.TransformBroadcaster()
        self.length=rospy.get_param('~length',80.); self.width=rospy.get_param('~width',6.); self.height=4.
        spacing=rospy.get_param('~spacing',4.)
        angle=np.deg2rad(rospy.get_param('~heading_degrees',0.));c,s=np.cos(angle),np.sin(angle)
        self.corridor_rotation=np.array([[c,-s,0],[s,c,0],[0,0,1.]])
        self.columns=column_centres(self.length,self.width,spacing,rospy.get_param('~pillar_start',-1e9),rospy.get_param('~pillar_end',1e9)) if rospy.get_param('~pillars',False) else []
        yaw,elevation=np.meshgrid(np.deg2rad(np.arange(-180,180,1.)),np.deg2rad(np.arange(-45,46,2.)))
        self.rays=np.column_stack((np.cos(elevation.ravel())*np.cos(yaw.ravel()),np.cos(elevation.ravel())*np.sin(yaw.ravel()),np.sin(elevation.ravel())))
        self.pub=rospy.Publisher('/sim/lidar',PointCloud2,queue_size=2)
        rospy.set_param('/experiment/renderer','analytic_ray_plane_cylinder')
        rospy.Subscriber('/sim/ground_truth',Odometry,lambda m:setattr(self,'odom',m),queue_size=1)
        rospy.Timer(rospy.Duration(.1),self.tick)

    def tick(self,event):
        msg=self.odom
        if msg is None: return
        p,q=msg.pose.pose.position,msg.pose.pose.orientation
        origin=np.array([p.x,p.y,p.z]); rot=quaternion_matrix([q.x,q.y,q.z,q.w])[:3,:3]
        directions=self.rays.dot(rot.T).dot(self.corridor_rotation)
        local_origin=self.corridor_rotation.T.dot(origin)
        hit,valid=cast_rays(local_origin,directions,self.length,self.width,self.height,self.columns)
        points=self.rays[valid]*hit[valid,None]
        # Pack directly as float32 to avoid Python per-point serialization cost.
        data=np.column_stack((points,np.ones(len(points)))).astype('<f4')
        cloud=PointCloud2(header=Header(stamp=msg.header.stamp,frame_id='sim_lidar'),height=1,width=len(data),is_bigendian=False,point_step=16,row_step=len(data)*16,is_dense=True)
        cloud.fields=[PointField(name=n,offset=i*4,datatype=PointField.FLOAT32,count=1) for i,n in enumerate(('x','y','z','intensity'))]
        transform=TransformStamped(); transform.header.stamp=msg.header.stamp
        transform.header.frame_id='world'; transform.child_frame_id='sim_lidar'
        transform.transform.translation.x=p.x; transform.transform.translation.y=p.y; transform.transform.translation.z=p.z
        transform.transform.rotation=q
        self.tf.sendTransform(transform)
        cloud.data=data.tobytes(); self.pub.publish(cloud)

def main():
    # Legacy executable aliases start just their original component.
    role={'corridor_scene.py':'scene','corridor_probe.py':'probe',
          'corridor_lidar.py':'lidar'}.get(Path(sys.argv[0]).name)
    rospy.init_node('corridor_'+role if role else 'corridor_sim')
    components=[]
    if role in (None,'scene'):components.append(Scene())
    if role in (None,'probe'):components.append(Probe())
    if role=='lidar' or (role is None and rospy.get_param('~renderer','analytic')=='analytic'):components.append(Lidar())
    rospy.spin()


if __name__=='__main__':main()
