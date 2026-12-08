#!/usr/bin/env python3
"""Exercise an actual LIO/plan/control flight and report time-aligned GT metrics."""
import argparse
import json
import math
import os
import time
from collections import deque
import numpy as np
import rospy
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import PointCloud2, Imu
from quadrotor_msgs.msg import PositionCommand


def xyz(p): return np.array([p.x, p.y, p.z])


class Check:
    def __init__(self):
        self.gt = deque(maxlen=6000)
        self.errors, self.positions = [], []
        self.count = dict(gt=0, lio=0, predicted=0, cloud=0, imu=0, command=0)
        self.clearance = float('inf')
        self.last = {}
        self.latest_gt = None
        self.goal = np.array([7., 0., 1.])
        self.first_lio = None
        self.latest_lio = None
        self.lio_gap_max = 0.
        self.prev_lio_stamp = None
        self.pub = rospy.Publisher('/waypoint_generator/waypoints', Path, queue_size=1)
        for topic, kind, key, cb in [('/sim/ground_truth',Odometry,'gt',self.gt_cb),('/Odometry',Odometry,'lio',self.lio_cb),('/lio/odom',Odometry,'predicted',None),('/sim/lidar',PointCloud2,'cloud',None),('/sim/imu',Imu,'imu',None),('/planning/pos_cmd',PositionCommand,'command',None)]:
            rospy.Subscriber(topic,kind,lambda m,k=key,f=cb:self.recv(m,k,f),queue_size=1000)

    def recv(self, msg, key, cb):
        self.count[key] += 1
        self.last[key] = time.monotonic()
        if cb: cb(msg)

    def gt_cb(self,msg):
        p = xyz(msg.pose.pose.position) - [0.,0.,1.]
        self.gt.append((msg.header.stamp.to_sec(),p))
        self.latest_gt = p
        self.positions.append(p)
        # Sphere radius 0.25 m; ground, ceiling, outer walls and cylinders.
        x,y,z = p + [0.,0.,1.]
        c = min(z,5-z,x+3,12-x,y+6,6-y) - .25
        for cx,cy,r,h in [(3,0,.6,3.5),(1,3,.45,3),(5,-3,.6,4),(8,2.5,.5,3.5),(-1,-3,.5,3)]:
            # Conservative finite-cylinder distance (negative inside).
            dxy = math.hypot(x-cx,y-cy)-r
            dz = max(-z,z-h)
            d = math.hypot(max(dxy,0),max(dz,0)) + min(max(dxy,dz),0)
            c = min(c,d-.25)
        self.clearance = min(self.clearance,c)

    def lio_cb(self,msg):
        p, t = xyz(msg.pose.pose.position), msg.header.stamp.to_sec()
        self.latest_lio = p
        if self.first_lio is None: self.first_lio = time.monotonic()
        if self.prev_lio_stamp is not None: self.lio_gap_max = max(self.lio_gap_max,t-self.prev_lio_stamp)
        self.prev_lio_stamp = t
        # Interpolate GT to the scan timestamp; no trajectory fit hides drift.
        samples = list(self.gt)
        for i in range(len(samples)-1,0,-1):
            t0,p0 = samples[i-1]; t1,p1 = samples[i]
            if t0 <= t <= t1 and t1 > t0:
                ref = p0+(p1-p0)*(t-t0)/(t1-t0)
                self.errors.append(float(np.linalg.norm(p-ref)))
                break

    def goal_msg(self):
        msg = Path(); msg.header.frame_id = 'camera_init'; msg.header.stamp = rospy.Time.now()
        pose = PoseStamped(); pose.header = msg.header
        pose.pose.position.x,pose.pose.position.y,pose.pose.position.z = self.goal
        pose.pose.orientation.w = 1.
        msg.poses = [pose]
        return msg

    def run(self, timeout):
        start = time.monotonic(); sent = None; reached = None; success = False
        while not rospy.is_shutdown() and time.monotonic()-start < timeout:
            now = time.monotonic()
            if sent is None and self.first_lio and now-self.first_lio > 4 and self.pub.get_num_connections():
                self.pub.publish(self.goal_msg()); sent = now
                rospy.loginfo('Sent navigation goal (7, 0, 1) in camera_init')
            if sent and self.latest_gt is not None and self.latest_lio is not None:
                fresh = all(now-self.last.get(k,0)<1 for k in self.count)
                arrived = np.linalg.norm(self.latest_gt-self.goal)<.4 and np.linalg.norm(self.latest_lio-self.goal)<.4
                if fresh and arrived:
                    if reached is None: reached=now
                    if now-reached > 3:
                        success = self.clearance > 0 and len(self.errors)>20 and max(self.errors)<.5
                        break
                else: reached=None
            time.sleep(.05)
        positions = np.array(self.positions)
        result = dict(success=bool(success), elapsed_s=time.monotonic()-start, goal_sent=sent is not None, counts=self.count,
            ground_truth_final=self.latest_gt.tolist() if self.latest_gt is not None else None,
            lio_final=self.latest_lio.tolist() if self.latest_lio is not None else None,
            goal=self.goal.tolist(), min_body_clearance_m=self.clearance if self.positions else None,
            lio_position_rmse_m=float(np.sqrt(np.mean(np.square(self.errors)))) if self.errors else None,
            lio_position_error_max_m=max(self.errors) if self.errors else None,
            lio_max_gap_s=self.lio_gap_max,
            max_lateral_excursion_m=float(np.max(np.abs(positions[:,1]))) if len(positions) else None,
            path_length_m=float(np.linalg.norm(np.diff(positions,axis=0),axis=1).sum()) if len(positions)>1 else None)
        return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--timeout',type=float,default=100); parser.add_argument('--output',required=True)
    args=parser.parse_args(rospy.myargv()[1:])
    rospy.init_node('check_navigation',anonymous=True)
    check=Check(); result=check.run(args.timeout)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)),exist_ok=True)
    with open(args.output,'w') as f: json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2,allow_nan=False))
    raise SystemExit(0 if result['success'] else 1)
