#!/usr/bin/env python3
"""Low-rate read-only scan snapshots; no truth or planning output."""
import json
from pathlib import Path
import numpy as np
import rospy
from sensor_msgs.msg import PointCloud2
class Snapshots:
 def __init__(self):
  self.p=Path(rospy.get_param('~output_dir'))/'scan_snapshots';self.p.mkdir(parents=True,exist_ok=True);self.last=0;self.n=0
  rospy.Subscriber('/cloud_registered',PointCloud2,self.cb,queue_size=1)
 def cb(self,m):
  t=m.header.stamp.to_sec()
  if t-self.last<2:return
  self.last=t;f={x.name:x.offset for x in m.fields};dtype=np.dtype(dict(names=['x','y','z'],formats=['<f4']*3,offsets=[f[k]for k in ['x','y','z']],itemsize=m.point_step));a=np.frombuffer(m.data,dtype=dtype,count=m.width*m.height)
  points=np.column_stack([a[k]for k in ['x','y','z']]);self.n+=1
  np.savez_compressed(self.p/('%05d.npz'%self.n),stamp=t,points=points)
if __name__=='__main__':
 rospy.init_node('map_snapshot_recorder');Snapshots();rospy.spin()
