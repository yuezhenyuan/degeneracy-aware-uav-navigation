#!/usr/bin/env python3
"""Recovery interlock; only estimator health and estimated motion are runtime inputs."""
import json,time
from pathlib import Path
import rospy
from std_msgs.msg import String
from std_srvs.srv import Trigger,SetBool
from lidar_nav_sim.msg import LocalizationStatus

class Coordinator:
    def __init__(self):
        self.path=Path(rospy.get_param('~output_dir'));self.path.mkdir(parents=True,exist_ok=True)
        self.log=(self.path/'recovery_events.jsonl').open('w',buffering=1)
        self.pub=rospy.Publisher('/recovery/events',String,queue_size=20,latch=True)
        self.phase='IDLE';self.msg=None;self.weak_frames=0;self.healthy_frames=0;self.request=False;self.settled=None;self.once=False
        self.pause=rospy.ServiceProxy('/planning/pause_rebuild',SetBool)
        self.reset=rospy.ServiceProxy('/planning/rebuild_map',Trigger)
        self.ready=rospy.ServiceProxy('/planning/map_readiness',Trigger)
        rospy.Subscriber('/localization/status',LocalizationStatus,self.status,queue_size=20)
        rospy.Timer(rospy.Duration(.1),self.tick)
    def event(self,name,**data):
        r=dict(event=name,stamp=rospy.Time.now().to_sec(),phase=self.phase,**data);s=json.dumps(r);self.log.write(s+'\n');self.pub.publish(String(data=s));rospy.loginfo('Recovery '+s)
    def status(self,m):
        self.msg=m
        if m.state==m.DEGRADED:self.weak_frames+=1;self.healthy_frames=0
        elif m.geometry_valid and m.state in (m.RECOVERING,m.HEALTHY):
            if self.weak_frames>=10 and not self.once:self.request=True
            self.healthy_frames=self.healthy_frames+1 if m.state==m.HEALTHY else 0
        else:self.healthy_frames=0
    def tick(self,_):
        try:
            now=rospy.Time.now().to_sec()
            if self.request and self.phase=='IDLE':
                self.once=True;self.phase='BRAKE';self.since=now
                r=self.pause(True);self.event('pause',success=r.success,message=r.message)
                if not r.success:self.phase='FAILED';return
            if self.phase=='BRAKE':
                v=self.msg.odometry.twist.twist.linear;speed=(v.x*v.x+v.y*v.y+v.z*v.z)**.5
                fresh=now-self.msg.header.stamp.to_sec()<.3
                if fresh and speed<.08 and self.healthy_frames>=5:
                    if self.settled is None:self.settled=now
                    if now-self.settled>=.5:
                        r=self.reset();self.phase='OBSERVE' if r.success else 'FAILED';self.since=now;self.event('reset',success=r.success,message=r.message,speed_mps=speed)
                else:self.settled=None
                if now-self.since>15:self.phase='FAILED';self.event('brake_timeout')
            elif self.phase=='OBSERVE':
                r=self.ready()
                if r.success and self.healthy_frames>=5:
                    self.event('observed_ready',readiness=json.loads(r.message))
                    r=self.pause(False);self.phase='RESUMED' if r.success else 'FAILED';self.event('resume',success=r.success,message=r.message)
                elif now-self.since>15:self.phase='FAILED';self.event('observation_timeout',message=r.message)
        except rospy.ServiceException as e:
            self.phase='FAILED';self.event('service_failure',message=str(e))
if __name__=='__main__':
    rospy.init_node('recovery_coordinator');Coordinator();rospy.spin()
