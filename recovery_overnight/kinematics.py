"""Physically consistent bounded attitude and lateral motion, using existing axial ramps."""
import math
import numpy as np
from scipy.spatial.transform import Rotation
from data_collection.motion import sample,step

def ramp(t,start,duration,amplitude):
    u=max(0.,min(1.,(t-start)/duration))
    p=amplitude*step(u);v=amplitude*(30*u*u-60*u**3+30*u**4)/duration
    a=amplitude*(60*u-180*u*u+120*u**3)/duration**2
    return p,v,a

def pose(m,t):
    x,v,a=sample(m,t);axis=math.radians(m['heading_degrees']);c,s=math.cos(axis),math.sin(axis)
    extra=m.get('extra',{});lat,lv,la=ramp(t,extra.get('start_s',5),extra.get('duration_s',20),extra.get('lateral_m',0))
    initial=np.array([-s*m['initial_lateral_m'],c*m['initial_lateral_m'],m['initial_height_m']])
    p=initial+np.array([c*x-s*lat,s*x+c*lat,0]);vel=np.array([c*v-s*lv,s*v+c*lv,0]);acc=np.array([c*a-s*la,s*a+c*la,0])
    yaw,yd,_=ramp(t,m['yaw']['start_s'],m['yaw']['duration_s'],math.radians(m['yaw']['degrees']))
    angles=[];rates=[]
    for name in ('roll_degrees','pitch_degrees'):
        amplitude=math.radians(extra.get(name,0));start=extra.get('start_s',5);duration=extra.get('duration_s',20)
        if t<=start+duration/2:q,d,_=ramp(t,start,duration/2,amplitude)
        else:q0,d,_=ramp(t,start+duration/2,duration/2,-amplitude);q=amplitude+q0
        angles.append(q);rates.append(d)
    r,pp=angles;rd,pd=rates
    rotation=Rotation.from_euler('xyz',[r,pp,yaw])
    omega=np.array([rd-yd*math.sin(pp),pd*math.cos(r)+yd*math.sin(r)*math.cos(pp),-pd*math.sin(r)+yd*math.cos(r)*math.cos(pp)])
    force=rotation.inv().apply(acc-np.array([0,0,-9.81]))
    return p,vel,acc,rotation,omega,force
