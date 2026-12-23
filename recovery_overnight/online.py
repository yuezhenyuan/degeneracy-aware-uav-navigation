#!/usr/bin/python3
"""Experimental outer adapter: corrected planner odom/cloud, raw-controller command transform.

Filter internals stay unchanged. Every correction brakes first, clears only local
planning occupancy, and waits for observed-free readiness before resuming.
"""
import copy,json,sys,threading,time
from pathlib import Path
sys.path.insert(0,'/home/butterfly/nav_ws')
import numpy as np
import torch
import rospy
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu,PointCloud2
from diagnostic_msgs.msg import DiagnosticArray
from quadrotor_msgs.msg import PositionCommand
from std_srvs.srv import Trigger,SetBool
from recovery_learning.data import extract_inputs
from learning_compensation.data.ros_messages import audit_values,imu_row
from recovery_learning.training import batch
from recovery_overnight.engine import canonical,cropped,predict
from recovery_overnight.models import build

class Adapter:
    def __init__(self):
        self.model=None;self.stats=None;self.config=None;self.mode=rospy.get_param('~mode','learned');self.out=Path(rospy.get_param('~output'))
        if self.mode=='learned':
            z=torch.load(rospy.get_param('~model'),map_location='cpu',weights_only=False);self.config=z['config'];self.stats=z['normalization'];self.model=build(self.config);self.model.load_state_dict(z['model']);self.model.eval()
        torch.set_num_threads(2);self.lock=threading.RLock();self.a=[];self.it=[];self.im=[];self.offset=np.zeros(3);self.pending=None;self.phase='IDLE';self.done=False;self.odom=None;self.last_cmd=None;self.since=0;self.stable=None
        self.op=rospy.Publisher('/dard44/odom',Odometry,queue_size=100);self.cp=rospy.Publisher('/dard44/cloud',PointCloud2,queue_size=2);self.command=rospy.Publisher('/planning/pos_cmd',PositionCommand,queue_size=10)
        rospy.Subscriber('/lio/odom',Odometry,self.odometry,queue_size=200);rospy.Subscriber('/cloud_registered',PointCloud2,self.cloud,queue_size=2);rospy.Subscriber('/dard44/planned_cmd',PositionCommand,self.cmd,queue_size=50);rospy.Subscriber('/sim/imu',Imu,self.imu,queue_size=2000);rospy.Subscriber('/fast_lio/update_audit',DiagnosticArray,self.audit,queue_size=200)
        self.pause=rospy.ServiceProxy('/planning/pause_rebuild',SetBool);self.reset=rospy.ServiceProxy('/planning/rebuild_map',Trigger);self.ready=rospy.ServiceProxy('/planning/map_readiness',Trigger)
        rospy.Timer(rospy.Duration(.05),self.tick)
    def log(self,event,**data):
        with(self.out/'online_events.jsonl').open('a')as f:f.write(json.dumps(dict(stamp=rospy.Time.now().to_sec(),event=event,phase=self.phase,**data))+'\n')
    def imu(self,m):
        with self.lock:self.it.append(m.header.stamp.to_sec());self.im.append(imu_row(m))
    def audit(self,m):
        with self.lock:
            d=audit_values(m);d['stamp']=m.header.stamp.to_sec();self.a.append(d)
            if self.done or len(self.a)<30:return
            try:
                events,_,_=extract_inputs(self.a,np.array(self.it),np.array(self.im),trigger='fixed20')
                if not events:return
                e=events[0];meta=e.pop('meta');u=np.array(meta['direction']);physical=meta['c_phy'];net=0.
                if self.mode=='learned':
                    e.update(direction=u,c_phy=np.array(physical),label=np.array(0.),meta={})
                    e=canonical(e);e=cropped(e,self.config);net=predict(self.model,[e],self.stats,self.config,'cpu')[0][0];u=e['direction'];physical=float(e['c_phy'])
                physical=0. if self.mode=='none' else physical
                self.pending=u*(physical+net);self.done=True;self.phase='BRAKE';self.since=time.monotonic();self.pause(True)
                self.log('correction_ready',physical_m=physical,network_m=net,correction_vector=self.pending.tolist(),trigger_scan=meta['trigger_stamp'])
            except Exception as ex:self.log('diagnostic_error',error=str(ex))
    def odometry(self,m):
        with self.lock:
            self.odom=m;out=copy.deepcopy(m);p=out.pose.pose.position;p.x+=self.offset[0];p.y+=self.offset[1];p.z+=self.offset[2];self.op.publish(out)
    def cloud(self,m):
        with self.lock:
            out=copy.deepcopy(m);buf=bytearray(m.data)
            for j,name in enumerate(('x','y','z')):
                off=next(f.offset for f in m.fields if f.name==name)
                arr=np.ndarray((m.height*m.width,),dtype='<f4',buffer=buf,offset=off,strides=(m.point_step,));arr+=self.offset[j]
            out.data=bytes(buf);self.cp.publish(out)
    def cmd(self,m):
        with self.lock:
            self.last_cmd=m
            if self.phase in('BRAKE','OBSERVE','FAILED'):return
            out=copy.deepcopy(m);out.position.x-=self.offset[0];out.position.y-=self.offset[1];out.position.z-=self.offset[2];self.command.publish(out)
    def tick(self,_):
        with self.lock:
            if self.phase not in('BRAKE','OBSERVE','FAILED')or self.odom is None:return
            hold=PositionCommand()if self.last_cmd is None else copy.deepcopy(self.last_cmd);hold.header.stamp=rospy.Time.now();hold.position=copy.deepcopy(self.odom.pose.pose.position)
            for name in('velocity','acceleration','jerk'):
                if hasattr(hold,name):
                    v=getattr(hold,name);v.x=v.y=v.z=0
            self.command.publish(hold)
            if time.monotonic()-self.since>20:self.phase='FAILED';return
            try:
                if self.phase=='BRAKE':
                    v=self.odom.twist.twist.linear;speed=np.linalg.norm([v.x,v.y,v.z])
                    if speed<.08:
                        if self.stable is None:self.stable=time.monotonic()
                        if time.monotonic()-self.stable>.5:
                            self.offset+=self.pending;response=self.reset();self.phase='OBSERVE'if response.success else'FAILED';self.since=time.monotonic();self.log('map_reset',success=response.success,offset=self.offset.tolist())
                    else:self.stable=None
                elif self.phase=='OBSERVE'and self.ready().success:
                    response=self.pause(False);self.phase='RESUMED'if response.success else'FAILED';self.log('resume',success=response.success)
            except Exception as e:self.phase='FAILED';self.log('service_failure',error=str(e))

if __name__=='__main__':rospy.init_node('dard44_online');Adapter();rospy.spin()
