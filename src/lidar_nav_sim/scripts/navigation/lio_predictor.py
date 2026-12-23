#!/usr/bin/env python3
"""Propagate LiDAR-rate LIO corrections with IMU for the controller.

No ground-truth subscription. Linear twist follows EGO's world-frame convention.
Noise/bias-free baseline IMU; bias compensation is needed for noisy experiments.
"""
import copy
import threading
from collections import deque
import numpy as np
import rospy
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu
from tf.transformations import quaternion_multiply, quaternion_matrix


class Predictor:
    def __init__(self):
        self.lock = threading.RLock()
        self.history = deque(maxlen=2000)
        self.state = None
        self.last_correction = 0.0
        self.bg=np.zeros(3);self.ba=np.zeros(3);self.gravity=np.array([0.,0.,-9.81])
        self.pub = rospy.Publisher('/lio/odom', Odometry, queue_size=20)
        rospy.Subscriber('/sim/imu', Imu, self.imu_cb, queue_size=1000, tcp_nodelay=True)
        if rospy.get_param('~use_navigation_status',False):
            from lidar_nav_sim.msg import LocalizationStatus
            rospy.Subscriber('/localization/status',LocalizationStatus,self.status_cb,queue_size=20,tcp_nodelay=True)
        else:
            rospy.Subscriber('/Odometry', Odometry, self.lio_cb, queue_size=10, tcp_nodelay=True)

    def status_cb(self,msg):
        with self.lock:
            self.bg=np.array([msg.gyro_bias_body.x,msg.gyro_bias_body.y,msg.gyro_bias_body.z])
            self.ba=np.array([msg.acc_bias_body.x,msg.acc_bias_body.y,msg.acc_bias_body.z])
            self.gravity=np.array([msg.gravity_world.x,msg.gravity_world.y,msg.gravity_world.z])
            self.lio_cb(msg.odometry)

    def integrate(self, imu):
        t = imu.header.stamp.to_sec()
        dt = t - self.t
        if dt <= 0: return
        if dt > .1:
            rospy.logwarn_throttle(2, 'IMU gap exceeds 0.1s; waiting for next LIO correction')
            return
        w = np.array([imu.angular_velocity.x, imu.angular_velocity.y, imu.angular_velocity.z])-self.bg
        acc = np.array([imu.linear_acceleration.x, imu.linear_acceleration.y, imu.linear_acceleration.z])-self.ba
        angle = np.linalg.norm(w)*dt
        dq = np.r_[w*dt*.5, 1.] if angle < 1e-8 else np.r_[w/np.linalg.norm(w)*np.sin(angle/2), np.cos(angle/2)]
        q_next = quaternion_multiply(self.q, dq)
        q_next /= np.linalg.norm(q_next)
        a0 = quaternion_matrix(self.q)[:3,:3].dot(acc)
        a1 = quaternion_matrix(q_next)[:3,:3].dot(acc)
        a = (a0+a1)*.5 + self.gravity
        self.p += self.v*dt + .5*a*dt*dt
        self.v += a*dt
        self.q, self.t, self.w = q_next, t, w

    def publish(self):
        if self.t - self.last_correction > .3:
            rospy.logwarn_throttle(2, 'LIO correction stale; withholding controller odometry')
            return
        msg = copy.deepcopy(self.state)
        # Covariance is held from the last scan; only /localization/status at its
        # original timestamp is the covariance/risk interface in this stage.
        msg.header.stamp = rospy.Time.from_sec(self.t)
        for obj, values in ((msg.pose.pose.position, self.p), (msg.twist.twist.linear, self.v), (msg.twist.twist.angular, self.w)):
            obj.x, obj.y, obj.z = map(float, values)
        msg.pose.pose.orientation.x, msg.pose.pose.orientation.y, msg.pose.pose.orientation.z, msg.pose.pose.orientation.w = map(float, self.q)
        self.pub.publish(msg)

    def lio_cb(self, msg):
        with self.lock:
            self.state = msg
            self.t = self.last_correction = msg.header.stamp.to_sec()
            p, q, v = msg.pose.pose.position, msg.pose.pose.orientation, msg.twist.twist.linear
            self.p = np.array([p.x,p.y,p.z]); self.v = np.array([v.x,v.y,v.z])
            self.q = np.array([q.x,q.y,q.z,q.w]); self.w = np.zeros(3)
            for imu in self.history:
                if imu.header.stamp.to_sec() > self.t: self.integrate(imu)
            self.publish()

    def imu_cb(self, msg):
        with self.lock:
            self.history.append(msg)
            if self.state is not None:
                self.integrate(msg)
                self.publish()


if __name__ == '__main__':
    rospy.init_node('lio_predictor')
    Predictor()
    rospy.spin()
