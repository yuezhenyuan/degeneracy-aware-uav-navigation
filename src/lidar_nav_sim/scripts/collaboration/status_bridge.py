#!/usr/bin/env python3
"""Typed navigation health from exact-stamp estimator outputs; no truth input."""
import numpy as np
import rospy,message_filters
from nav_msgs.msg import Odometry
from diagnostic_msgs.msg import DiagnosticArray
from lidar_nav_sim.msg import LocalizationStatus

def convert(odom,audit):
    d={v.key:float(v.value)for s in audit.status for v in s.values}
    m=LocalizationStatus();m.header=odom.header;m.odometry=odom
    m.geometry_valid=bool(d.get('scan_geometry_valid',0))
    m.gains=[d.get('scan_gain_'+str(i),0.)for i in range(3)]
    m.eigenvalues=[d.get('scan_eigenvalue_'+str(i),0.)for i in range(3)]
    m.geometry_ratio=d.get('scan_ratio',0.)
    m.reliable_projection=[d.get('world_projection_%d_%d'%(i,j),0.)for i in range(3)for j in range(3)]
    m.position_covariance=np.asarray(odom.pose.covariance).reshape(6,6)[:3,:3].ravel().tolist()
    m.state=(m.INVALID if not m.geometry_valid else m.DEGRADED if any(d.get('scan_weak_'+str(i),1)>0 for i in range(3)) else m.RECOVERING if min(m.gains)<.999999 else m.HEALTHY)
    for obj,prefix in [(m.gyro_bias_body,'post_gyro_bias_'),(m.acc_bias_body,'post_acc_bias_'),(m.gravity_world,'post_gravity_')]:
        obj.x,obj.y,obj.z=[d[prefix+str(i)]for i in range(3)]
    return m

if __name__=='__main__':
    rospy.init_node('localization_status')
    pub=rospy.Publisher('/localization/status',LocalizationStatus,queue_size=20)
    odom=message_filters.Subscriber('/Odometry',Odometry)
    audit=message_filters.Subscriber('/fast_lio/update_audit',DiagnosticArray)
    sync=message_filters.TimeSynchronizer([odom,audit],40)
    sync.registerCallback(lambda o,a:pub.publish(convert(o,a)))
    rospy.spin()
