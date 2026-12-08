#!/usr/bin/env python3
"""Reference and estimated UAV markers for the kinematic corridor experiment.

Reference truth is used only by this display. No output feeds estimation,
planning or control. Primitive quadrotors illustrate the sensor carrier, not flight dynamics.
"""
import copy
import math
import time
import rospy
from tf.transformations import quaternion_matrix, quaternion_multiply, quaternion_from_euler
from geometry_msgs.msg import PoseStamped, Point
from diagnostic_msgs.msg import DiagnosticArray
from nav_msgs.msg import Odometry, Path
from visualization_msgs.msg import Marker, MarkerArray


class Display:
    def __init__(self):
        self.started=time.monotonic()
        self.last_reference=None
        self.latest={}
        self.gate={}
        rospy.Subscriber('/fast_lio/update_audit',DiagnosticArray,self.audit,queue_size=1)
        self.paths={}
        self.path_publishers={k:rospy.Publisher('/probe_display/'+k+'_path',Path,queue_size=1,latch=True) for k in ('reference','estimated')}
        self.markers=rospy.Publisher('/probe_display/uavs',MarkerArray,queue_size=1,latch=True)
        rospy.Subscriber('/sim/ground_truth',Odometry,lambda m:self.odom('reference',m),queue_size=1)
        rospy.Subscriber('/Odometry',Odometry,lambda m:self.odom('estimated',m),queue_size=1)
        rospy.Timer(rospy.Duration(.1),self.draw)

    def audit(self,msg):
        for status in msg.status:
            self.gate={v.key:float(v.value) for v in status.values}

    def odom(self,key,msg):
        if key=='reference': self.last_reference=time.monotonic()
        self.latest[key]=msg
        path=self.paths.setdefault(key,Path())
        path.header=copy.deepcopy(msg.header)
        pose=PoseStamped(header=copy.deepcopy(msg.header),pose=copy.deepcopy(msg.pose.pose))
        if path.poses:
            a,b=pose.pose.position,path.poses[-1].pose.position
            if math.sqrt((a.x-b.x)**2+(a.y-b.y)**2+(a.z-b.z)**2)<.03: return
        path.poses.append(pose)
        path.poses=path.poses[-3000:]

    def draw(self,event):
        now=time.monotonic()
        if (self.last_reference is not None and now-self.last_reference>3.) or (self.last_reference is None and now-self.started>10.):
            rospy.signal_shutdown('Reference simulation stopped; closing its display')
            return
        markers=[]
        for i,key in enumerate(('reference','estimated')):
            msg=self.latest.get(key)
            if msg is None: continue
            color=(.1,.85,1.) if key=='reference' else (1.,.35,.1)
            body=Marker(); body.header=copy.deepcopy(msg.header)
            body.header.stamp=rospy.Time(0)
            body.ns=key; body.id=0; body.type=Marker.SPHERE; body.action=Marker.ADD
            body.pose=copy.deepcopy(msg.pose.pose)
            body.scale.x=.36; body.scale.y=.26; body.scale.z=.16
            body.color.r,body.color.g,body.color.b=color
            body.color.a=1. if key=='reference' else .5
            parts=[body]
            q=msg.pose.pose.orientation
            quat=[q.x,q.y,q.z,q.w]
            rotation=quaternion_matrix(quat)[:3,:3]
            for j,angle in enumerate((math.pi/4,-math.pi/4)):
                arm=copy.deepcopy(body); arm.id=j+1; arm.type=Marker.CUBE
                arm.scale.x=.76; arm.scale.y=.045; arm.scale.z=.035
                orientation=quaternion_multiply(quat,quaternion_from_euler(0,0,angle))
                arm.pose.orientation.x,arm.pose.orientation.y,arm.pose.orientation.z,arm.pose.orientation.w=map(float,orientation)
                parts.append(arm)
            for j,(x,y) in enumerate(((.25,.25),(.25,-.25),(-.25,.25),(-.25,-.25))):
                rotor=copy.deepcopy(body);rotor.id=j+3;rotor.type=Marker.CYLINDER
                offset=rotation.dot([x,y,.045])
                rotor.pose.position.x+=float(offset[0]);rotor.pose.position.y+=float(offset[1]);rotor.pose.position.z+=float(offset[2])
                rotor.scale.x=rotor.scale.y=.24;rotor.scale.z=.018
                parts.append(rotor)
            heading=copy.deepcopy(body); heading.id=8; heading.type=Marker.ARROW
            heading.scale.x=1.; heading.scale.y=.07; heading.scale.z=.12
            parts.append(heading)
            yaw=math.degrees(math.atan2(rotation[1,0],rotation[0,0]))
            label=copy.deepcopy(body); label.id=7; label.type=Marker.TEXT_VIEW_FACING
            label.pose.position.z+=.65 if key=='reference' else 1.05
            label.pose.orientation.x=label.pose.orientation.y=label.pose.orientation.z=0.;label.pose.orientation.w=1.
            label.scale.z=.2; label.color.a=1.
            label.text=('REFERENCE (prescribed motion)' if key=='reference' else 'LIO ESTIMATE')+'\nx = %.2f m, y = %.2f m, yaw = %.1f deg'%(msg.pose.pose.position.x,msg.pose.pose.position.y,yaw)
            if key=='estimated':
                weak=Marker();weak.header=copy.deepcopy(body.header);weak.ns=key;weak.id=9
                weak.action=Marker.DELETE
                if self.gate.get('automatic_gate_enabled',0.):
                    valid=self.gate.get('scan_geometry_valid',0.)
                    gain=min(self.gate.get('scan_gain_'+str(j),1.) for j in range(3))
                    state='INSUFFICIENT GEOMETRY' if not valid else ('NORMAL' if gain>.999 else ('RECOVERING' if gain>0 else 'DEGENERATE'))
                    label.text+='\nAUTO: '+state
                    if valid and gain<.999:
                        weak.action=Marker.ADD;weak.type=Marker.ARROW
                        weak.pose.orientation.w=1.
                        p=msg.pose.pose.position
                        begin=Point(p.x,p.y,p.z+.35)
                        direction=[self.gate.get('scan_weak_world_'+str(j),0.) for j in range(3)]
                        end=Point(begin.x+1.4*direction[0],begin.y+1.4*direction[1],begin.z+1.4*direction[2])
                        weak.points=[begin,end];weak.scale.x=.05;weak.scale.y=.12;weak.scale.z=.2
                        weak.color.r=weak.color.g=1.;weak.color.a=1.
                parts.append(weak)
            markers.extend(parts+[label])
            if key in self.paths: self.path_publishers[key].publish(self.paths[key])
        if markers: self.markers.publish(MarkerArray(markers=markers))


if __name__=='__main__':
    rospy.init_node('probe_visualization')
    Display(); rospy.spin()
