#!/usr/bin/env python3
"""EXPERIMENT ONLY: exact odometry, optionally accurate registration of raw scans.
No reference-map input. Normal navigation never launches this node.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import copy,sys
from collections import OrderedDict
import numpy as np
import rospy
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2
from tf.transformations import quaternion_matrix
rospy.init_node('diagnostic_accurate_odometry')
pub=rospy.Publisher('/control_test/odom',Odometry,queue_size=20)
scan_pub=rospy.Publisher('/control_test/cloud_registered',PointCloud2,queue_size=2)
history=OrderedDict()
def callback(msg):
 history[msg.header.stamp.to_nsec()]=msg
 if len(history)>2000:history.popitem(last=False)
 m=copy.deepcopy(msg);m.header.frame_id='camera_init';m.child_frame_id='diagnostic_body'
 m.pose.pose.position.x-=2.;m.pose.pose.position.z-=1.2
 pub.publish(m)
def scan(msg):
 gt=history.get(msg.header.stamp.to_nsec())
 if gt is None:
  rospy.logerr('Missing EXACT timestamp for scan registration');return
 q=gt.pose.pose.orientation;p=gt.pose.pose.position
 fields={f.name:f.offset for f in msg.fields};data=bytearray(msg.data)
 points=np.ndarray((msg.width,3),dtype='<f4',buffer=data,strides=(msg.point_step,4))
 assert [fields[n] for n in ['x','y','z']]==[0,4,8]
 rot=quaternion_matrix([q.x,q.y,q.z,q.w])[:3,:3]
 points[:]=points@rot.T+np.array([p.x-2.,p.y,p.z-1.2])
 out=copy.copy(msg);out.header=copy.copy(msg.header);out.header.frame_id='camera_init';out.data=bytes(data);scan_pub.publish(out)
rospy.Subscriber('/sim/ground_truth',Odometry,callback,queue_size=200,tcp_nodelay=True)
if '--register' in sys.argv:rospy.Subscriber('/sim/lidar',PointCloud2,scan,queue_size=2,tcp_nodelay=True)
rospy.spin()
