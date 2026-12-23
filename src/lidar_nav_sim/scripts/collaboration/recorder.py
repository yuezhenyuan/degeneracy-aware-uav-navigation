#!/usr/bin/env python3
"""Read-only navigation telemetry. Truth is never published to algorithm topics."""
from pathlib import Path
import csv,threading
import numpy as np
import rospy
from nav_msgs.msg import Odometry,Path as RosPath
from lidar_nav_sim.msg import LocalizationStatus
from quadrotor_msgs.msg import PositionCommand
from ego_planner.msg import Bspline

def xyz(v):return [v.x,v.y,v.z]

class Recorder:
    def __init__(self):
        p=Path(rospy.get_param('~output_dir'))/'telemetry';p.mkdir(parents=True,exist_ok=False)
        self.files=[];self.w={}
        self.lock=threading.RLock();self.closed=False
        def file(name,fields):
            f=(p/(name+'.csv')).open('w');self.files.append(f);w=csv.writer(f);w.writerow(fields);self.w[name]=w
        fields=['stamp','x','y','z','qx','qy','qz','qw','vx','vy','vz']
        for name in ['truth','lio','predicted']:file(name,fields)
        file('status',['stamp','state','valid','ratio']+['gain_'+str(i)for i in range(3)]+['projection_'+str(i)for i in range(9)]+['position_covariance_'+str(i)for i in range(9)]+['covariance_min_eigenvalue','covariance_symmetry_error'])
        file('command',['stamp','x','y','z','vx','vy','vz'])
        file('planning',['stamp','trajectory_id','start_time','control_points'])
        file('goals',['stamp','x','y','z'])
        for topic,name in [('/sim/ground_truth','truth'),('/Odometry','lio'),('/lio/odom','predicted')]:
            rospy.Subscriber(topic,Odometry,lambda m,k=name:self.pose(k,m),queue_size=2000)
        rospy.Subscriber('/localization/status',LocalizationStatus,self.status,queue_size=100)
        rospy.Subscriber('/planning/pos_cmd',PositionCommand,lambda m:self.emit('command',[m.header.stamp.to_sec(),*xyz(m.position),*xyz(m.velocity)]),queue_size=1000)
        rospy.Subscriber('/planning/bspline',Bspline,lambda m:self.emit('planning',[rospy.Time.now().to_sec(),m.traj_id,m.start_time.to_sec(),len(m.pos_pts)]),queue_size=100)
        rospy.Subscriber('/waypoint_generator/waypoints',RosPath,self.goal,queue_size=10)
        self.timer=rospy.Timer(rospy.Duration(1),self.flush)
        rospy.on_shutdown(self.close)
    def emit(self,name,row):
        with self.lock:
            if not self.closed:self.w[name].writerow(row)
    def flush(self,event=None):
        with self.lock:
            if not self.closed:
                for f in self.files:f.flush()
    def close(self):
        with self.lock:
            if self.closed:return
            self.closed=True;self.timer.shutdown()
            for f in self.files:f.close()
    def pose(self,name,m):
        q=m.pose.pose.orientation
        self.emit(name,[m.header.stamp.to_sec(),*xyz(m.pose.pose.position),q.x,q.y,q.z,q.w,*xyz(m.twist.twist.linear)])
    def status(self,m):
        c=np.array(m.position_covariance).reshape(3,3)
        self.emit('status',[m.header.stamp.to_sec(),m.state,int(m.geometry_valid),m.geometry_ratio,*m.gains,*m.reliable_projection,*m.position_covariance,float(np.linalg.eigvalsh((c+c.T)/2).min()),float(np.linalg.norm(c-c.T))])
    def goal(self,m):
        if m.poses:self.emit('goals',[m.header.stamp.to_sec(),*xyz(m.poses[-1].pose.position)])

if __name__=='__main__':
    rospy.init_node('collaboration_recorder');Recorder();rospy.spin()
