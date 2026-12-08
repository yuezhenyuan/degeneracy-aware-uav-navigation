#!/usr/bin/env python3
"""Transition scene sensors, reference display and gated EGO mission (no estimator)."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import sys,json,csv,copy,time,hashlib,subprocess,threading
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import rospy,tf2_ros
from geometry_msgs.msg import Point,PoseStamped,TransformStamped
from nav_msgs.msg import Odometry,Path as RosPath
from sensor_msgs.msg import PointCloud2,PointField,Imu
from diagnostic_msgs.msg import DiagnosticArray
from visualization_msgs.msg import Marker,MarkerArray
from std_msgs.msg import Header,String,Bool,ColorRGBA
from std_srvs.srv import Trigger,TriggerResponse
from tf.transformations import quaternion_matrix
from corridor_sim import ImuErrorModel
from transition_geometry import Geometry,export_layout


def xyz(p):return np.array([p.x,p.y,p.z])
def cloud(points,frame,stamp):
    p=np.c_[points,np.ones(len(points))].astype('<f4')
    m=PointCloud2(header=Header(stamp=stamp,frame_id=frame),height=1,width=len(p),is_bigendian=False,point_step=16,row_step=len(p)*16,is_dense=True)
    m.fields=[PointField(name=n,offset=i*4,datatype=PointField.FLOAT32,count=1) for i,n in enumerate(('x','y','z','intensity'))];m.data=p.tobytes();return m

def marker(ns,i,kind,color):
    m=Marker(header=Header(frame_id='world'),ns=ns,id=i,type=kind,action=Marker.ADD);m.pose.orientation.w=1.;m.color.r,m.color.g,m.color.b,m.color.a=color;return m

class Transition:
    def __init__(self):
        self.geom=Geometry(rospy.get_param('~scene_variant','smooth'),rospy.get_param('~config'))
        self.c=self.geom.config;self.start=np.array(self.c['start']);self.goal=np.array(self.c['goal'])
        self.output=Path(rospy.get_param('~output_dir')).expanduser();self.output.mkdir(parents=True,exist_ok=True)
        if (self.output/'configuration.json').exists():raise RuntimeError('Output already used: '+str(self.output))
        (self.output/'lio').mkdir(exist_ok=True)
        self.range=float(rospy.get_param('~lidar_range',self.c['lidar']['range']));self.auto=rospy.get_param('~auto_start',False);self.require_viewer=rospy.get_param('~require_viewer',True)
        self.timeout=rospy.get_param('~mission_timeout',self.c['mission_timeout']);self.begin=time.monotonic()
        self.imu_model=ImuErrorModel(rospy.get_param('~imu_profile','ideal'),rospy.get_param('~imu_seed',7));self.imu_stamp=None
        self.gt=None;self.estimated=None;self.seen={};self.counts={};self.sent=None;self.arrived=None;self.outcome=None;self.ready_since=None;self.min_clearance=float('inf');self.ratio=None
        self.lock=threading.RLock();self.stopping=False;self.logtime=0.;self.truth_path=RosPath(header=Header(frame_id='world'))
        self.csv=(self.output/'flight.csv').open('w');self.writer=csv.writer(self.csv);self.writer.writerow(['wall_elapsed_s','mission_elapsed_s','stamp','truth_x','truth_y','truth_z','estimate_world_x','estimate_world_y','estimate_world_z','body_clearance_m','scan_translation_ratio'])
        self.geometry_csv=(self.output/'scan_geometry.csv').open('w');self.geometry_writer=csv.writer(self.geometry_csv);self.geometry_writer.writerow(['stamp','translation_ratio','weak_axis_lidar_x','weak_axis_lidar_y','weak_axis_lidar_z'])
        self.imu_pub=rospy.Publisher('/sim/imu',Imu,queue_size=200)
        self.lidar_pub=rospy.Publisher('/sim/lidar',PointCloud2,queue_size=2)
        self.map_pub=rospy.Publisher('/transition/reference/cloud',PointCloud2,queue_size=1,latch=True)
        self.scene_pub=rospy.Publisher('/transition/reference/surfaces',MarkerArray,queue_size=1,latch=True)
        self.roof_pub=rospy.Publisher('/transition/reference/ceiling',MarkerArray,queue_size=1,latch=True)
        self.labels_pub=rospy.Publisher('/transition/reference/labels',MarkerArray,queue_size=1,latch=True)
        self.drone_pub=rospy.Publisher('/transition/uav',MarkerArray,queue_size=1)
        self.path_pub=rospy.Publisher('/transition/truth_path',RosPath,queue_size=1)
        self.status_pub=rospy.Publisher('/transition/status',String,queue_size=1,latch=True)
        self.ready_pub=rospy.Publisher('/transition/ready',Bool,queue_size=1,latch=True)
        self.goal_pub=rospy.Publisher('/waypoint_generator/waypoints',RosPath,queue_size=1)
        self.tf=tf2_ros.TransformBroadcaster()
        l=self.c['lidar'];yaw,el=np.meshgrid(np.deg2rad(np.arange(-180,180,l['yaw_step_deg'])),np.deg2rad(np.arange(-l['elevation_limit_deg'],l['elevation_limit_deg']+.001,l['elevation_step_deg'])))
        self.rays=np.c_[np.cos(el.ravel())*np.cos(yaw.ravel()),np.cos(el.ravel())*np.sin(yaw.ravel()),np.sin(el.ravel())]
        self.snapshot()
        self.publish_reference()
        for topic,kind,key,cb in [('/sim/ground_truth',Odometry,'truth',self.truth_cb),('/sim/imu_raw',Imu,'imu_raw',self.imu_cb),(rospy.get_param('~navigation_odom','/lio/odom'),Odometry,'estimate',self.estimate_cb),('/Odometry',Odometry,'lio',None),('/planning/pos_cmd',__import__('quadrotor_msgs.msg',fromlist=['PositionCommand']).PositionCommand,'command',None)]:
            rospy.Subscriber(topic,kind,lambda m,k=key,f=cb:self.receive(k,m,f),queue_size=200,tcp_nodelay=True)
        rospy.Subscriber('/scan_geometry/observability',DiagnosticArray,self.geometry_cb,queue_size=5)
        rospy.Subscriber('/transition/request_goal',PoseStamped,self.request_goal,queue_size=1)
        rospy.Service('/transition/start',Trigger,self.trigger)
        rospy.Timer(rospy.Duration(1./l['rate']),self.scan)
        rospy.Timer(rospy.Duration(.1),self.tick)
        rospy.on_shutdown(self.close)
        self.capture_attempted=False
        self.capture_process=None
        rospy.loginfo('Transition %s: start=%s goal=%s; output=%s; auto_start=%s',self.geom.variant,self.start,self.goal,self.output,self.auto)
    def snapshot(self):
        export_layout(self.geom,self.output)
        workspace=Path(__file__).resolve().parents[4]
        binary=workspace/'devel/lib/fast_lio/fastlio_mapping'
        model=dict(sensor=self.imu_model.settings,lidar_range_m=self.range,scene_variant=self.geom.variant,algorithm='Existing automatic geometry gate; no calibration guard or scan-support candidate',binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),ego_binary_sha256=hashlib.sha256((workspace/'devel/lib/ego_planner/ego_planner_node').read_bytes()).hexdigest(),ego_use_waypoint_height=True,truth_use='sensor generation, display and evaluation only',frame_offset_world_camera_init=self.start.tolist(),body_radius_basis='existing arm_length=.26 + prop_radius=.062, rounded .33m',auto_start=self.auto)
        (self.output/'configuration.json').write_text(json.dumps(model,indent=2))
        rospy.set_param('/transition/output_dir',str(self.output));rospy.set_param('/experiment/imu_model',self.imu_model.settings)
    def publish_reference(self):
        now=rospy.Time.now();self.map_pub.publish(cloud(self.geom.points(), 'world',now))
        normal=[];roof=[]
        for i,(poly,kind) in enumerate(self.geom.surfaces()):
            col=(.74,.83,.88,.25) if kind=='floor' else (.93,.53,.27,1.) if kind=='column' else (.45,.64,.73,.48)
            m=marker('physical_'+kind,i,Marker.TRIANGLE_LIST,col);m.scale.x=m.scale.y=m.scale.z=1.
            for j in range(1,len(poly)-1):
                for k in [0,j,j+1]:
                    m.points.append(Point(*poly[k]));m.colors.append(ColorRGBA(*col))
            (roof if kind=='ceiling' else normal).append(m)
            if kind not in ['floor','ceiling']:
                edge=marker('physical_edges',i,Marker.LINE_STRIP,(.65,.8,.88,.8));edge.scale.x=.025;edge.points=[Point(*p) for p in np.vstack([poly,poly[:1]])];normal.append(edge)
        self.scene_pub.publish(MarkerArray(normal));self.roof_pub.publish(MarkerArray(roof))
        marks=[]
        for i,reg in enumerate(self.c['regions']):
            a,b=reg['x'];w=reg['half_width'];col=tuple(reg['color'])
            m=marker('display_only_regions',i,Marker.CUBE,col+(.12,));m.pose.position.x=(a+b)/2;m.pose.position.z=.012;m.scale.x=b-a;m.scale.y=2*w;m.scale.z=.02;marks.append(m)
            m=marker('display_only_boundaries',i,Marker.LINE_STRIP,col+(1.,));m.scale.x=.055;m.points=[Point(x,y,.04) for x,y in [(a,-w),(b,-w),(b,w),(a,w),(a,-w)]];marks.append(m)
            m=marker('display_only_text',i,Marker.TEXT_VIEW_FACING,col+(1.,));m.pose.position.x=(a+b)/2;m.pose.position.y=5.;m.pose.position.z=2.;m.scale.z=1.15;m.text=reg['name']+'  %g m'%(b-a);marks.append(m)
        for i,(label,p,col) in enumerate([('START',self.start,(.2,1.,.3,1.)),('GOAL',self.goal,(1.,.2,.3,1.))]):
            m=marker('start_goal',i,Marker.CYLINDER if label=='START' else Marker.SPHERE,col);m.pose.position=Point(*(p if label!='START' else [p[0],p[1],.035]));m.scale.x=m.scale.y=.65;m.scale.z=.035 if label=='START' else .65;marks.append(m)
            m=marker('start_goal_text',i,Marker.TEXT_VIEW_FACING,col);m.pose.position=Point(*(p+[0,-1.2,1.]));m.scale.z=.95;m.text=label+' (%g,%g,%g)'%tuple(p);marks.append(m)
        self.labels_pub.publish(MarkerArray(marks))
    def receive(self,k,m,cb):
        self.seen[k]=time.monotonic();self.counts[k]=self.counts.get(k,0)+1
        if cb:cb(m)
    def truth_cb(self,m):self.gt=m
    def estimate_cb(self,m):self.estimated=m
    def imu_cb(self,m):
        out=copy.deepcopy(m);stamp=m.header.stamp.to_sec();dt=.005 if self.imu_stamp is None else max(0.,stamp-self.imu_stamp);self.imu_stamp=stamp
        acc,w=self.imu_model.measure(xyz(m.linear_acceleration),xyz(m.angular_velocity),dt)
        out.linear_acceleration.x,out.linear_acceleration.y,out.linear_acceleration.z=acc;out.angular_velocity.x,out.angular_velocity.y,out.angular_velocity.z=w
        out.orientation_covariance=[-1.]+[0.]*8
        out.linear_acceleration_covariance=(np.eye(3)*self.imu_model.settings['acc_sigma']**2).ravel().tolist();out.angular_velocity_covariance=(np.eye(3)*self.imu_model.settings['gyro_sigma']**2).ravel().tolist();self.imu_pub.publish(out)
    def scan(self,event):
        m=self.gt
        if m is None:return
        p=xyz(m.pose.pose.position);q=m.pose.pose.orientation;rot=quaternion_matrix([q.x,q.y,q.z,q.w])[:3,:3]
        hit,valid=self.geom.cast(p,self.rays@rot.T,self.range)
        transform=TransformStamped(header=Header(stamp=m.header.stamp,frame_id='world'),child_frame_id='transition_lidar');transform.transform.translation.x,transform.transform.translation.y,transform.transform.translation.z=p;transform.transform.rotation=q;self.tf.sendTransform(transform)
        self.lidar_pub.publish(cloud(self.rays[valid]*hit[valid,None],'transition_lidar',m.header.stamp));self.seen['scan']=time.monotonic();self.counts['scan']=self.counts.get('scan',0)+1
    def geometry_cb(self,msg):
        for s in msg.status:
            d={v.key:v.value for v in s.values}
            if 'translation_ratio' in d:
                with self.lock:
                    if self.stopping:return
                    self.ratio=float(d['translation_ratio']);self.geometry_writer.writerow([msg.header.stamp.to_sec(),self.ratio]+[d.get('weak_direction_'+str(i),'') for i in range(3)])
    def is_ready(self):
        now=time.monotonic();fresh=all(now-self.seen.get(k,0)<1. for k in ['truth','imu_raw','scan','estimate','lio']) and (not self.require_viewer or self.scene_pub.get_num_connections()>0)
        # Stability is checked from estimated speed only, never truth feedback.
        stable=self.estimated is not None and np.linalg.norm(xyz(self.estimated.twist.twist.linear))<.12
        if fresh and stable:
            if self.ready_since is None:self.ready_since=now
        elif self.sent is None:self.ready_since=None
        return self.sent is None and self.ready_since is not None and now-self.ready_since>3 and now-self.begin>self.c['ready_delay'] and self.goal_pub.get_num_connections()>0
    def send_goal(self,world_goal):
        # A fixed initial transform configured before flight, not online truth alignment.
        self.goal=np.array(world_goal);p=self.goal-self.start
        msg=RosPath(header=Header(stamp=rospy.Time.now(),frame_id='camera_init'));pose=PoseStamped(header=msg.header);pose.pose.position=Point(*p);pose.pose.orientation.w=1.;msg.poses=[pose];self.goal_pub.publish(msg);self.sent=time.monotonic()
        rospy.loginfo('Transition goal sent: world=%s, camera_init=%s',self.goal,p)
    def trigger(self,request):
        if not self.is_ready():return TriggerResponse(False,'Waiting for stable estimated state, sensors, planner and 12 s viewing period, or task already active')
        self.send_goal(self.c['goal']);return TriggerResponse(True,'EGO goal sent')
    def request_goal(self,msg):
        if not self.is_ready():rospy.logwarn('Goal withheld until /transition/ready=true');return
        p=xyz(msg.pose.position)
        if abs(p[2])<1e-6:p[2]=self.start[2]
        if msg.header.frame_id=='camera_init':p+=self.start
        elif msg.header.frame_id not in ['world','/world']:rospy.logwarn('Goal frame must be world or camera_init');return
        self.send_goal(p)
    def draw_drone(self):
        p=self.start.copy();q=None
        if self.estimated is not None:p=xyz(self.estimated.pose.pose.position)+self.start;q=self.estimated.pose.pose.orientation
        body=marker('estimated_uav',0,Marker.SPHERE,(1.,.84,.1,1.));body.pose.position=Point(*p);body.scale.x=.32;body.scale.y=.22;body.scale.z=.14
        if q is not None:body.pose.orientation=q
        arms=marker('estimated_uav',1,Marker.LINE_LIST,(1.,.88,.15,1.));arms.scale.x=.045
        rot=np.eye(3) if q is None else quaternion_matrix([q.x,q.y,q.z,q.w])[:3,:3]
        for a,b in [([-.26,0,0],[.26,0,0]),([0,-.26,0],[0,.26,0])]:arms.points.extend([Point(*(p+rot@a)),Point(*(p+rot@b))])
        markers=[body,arms]
        label=marker('uav_label',0,Marker.TEXT_VIEW_FACING,(1.,.9,.12,1.));label.pose.position=Point(*(p+[0,0,.8]));label.scale.z=.5;label.text='UAV';markers.append(label)
        for i,v in enumerate([[.26,0,0],[-.26,0,0],[0,.26,0],[0,-.26,0]]):
            m=marker('rotors',i,Marker.CYLINDER,(1.,.8,.1,1.));m.pose.position=Point(*(p+rot@v));m.scale.x=m.scale.y=.124;m.scale.z=.02
            if q is not None:m.pose.orientation=q
            markers.append(m)
        # A display-only locator halo makes the 0.64m craft visible in the 65m overview.
        m=marker('uav_locator_display_only',0,Marker.SPHERE,(1.,.9,.12,.2));m.pose.position=Point(*p);m.scale.x=m.scale.y=1.5;m.scale.z=.2;markers.append(m)
        text=marker('status',0,Marker.TEXT_VIEW_FACING,(1.,1.,1.,1.));text.pose.position=Point(32.,-5.5,1.);text.scale.z=.65
        text.text=('READY: call /transition/start' if self.is_ready() else 'INITIALIZING / HOLD' if self.sent is None else 'NAVIGATING' if self.outcome is None else self.outcome.upper())+' | '+self.geom.variant+' | scan ratio '+('pending' if self.ratio is None else '%.4g'%self.ratio);markers.append(text)
        self.drone_pub.publish(MarkerArray(markers))
    def tick(self,event):
        with self.lock:
            if not self.stopping:self.tick_locked(event)
    def tick_locked(self,event):
        self.draw_drone();ready=self.is_ready();self.ready_pub.publish(Bool(ready))
        if not self.capture_attempted and ready and self.scene_pub.get_num_connections()>0:
            self.capture_attempted=True
            self.capture_process=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--capture',str(self.output/'rviz_actual.png'),'--open' if rospy.get_param('~open_images',True) else '--no-open'],stdout=(self.output/'capture.log').open('w'),stderr=subprocess.STDOUT)
        if self.auto and ready:self.send_goal(self.c['goal'])
        if self.gt is None:return
        now=time.monotonic();p=xyz(self.gt.pose.pose.position);clear=float(self.geom.clearance([p],self.c['body_radius'])[0]);self.min_clearance=min(self.min_clearance,clear)
        pose=PoseStamped(header=self.gt.header,pose=self.gt.pose.pose);self.truth_path.header.stamp=pose.header.stamp;self.truth_path.poses.append(pose);self.path_pub.publish(self.truth_path)
        ep=xyz(self.estimated.pose.pose.position)+self.start if self.estimated is not None else np.full(3,np.nan)
        self.writer.writerow([now-self.begin,None if self.sent is None else now-self.sent,self.gt.header.stamp.to_sec(),*p,*ep,clear,self.ratio]);self.csv.flush();self.geometry_csv.flush()
        if self.sent is not None and self.outcome is None:
            if clear<=0:self.finish('collision')
            elif np.linalg.norm(p-self.goal)<.5 and np.linalg.norm(ep-self.goal)<.5 and np.linalg.norm(xyz(self.gt.twist.twist.linear))<.2:
                if self.arrived is None:self.arrived=now
                elif now-self.arrived>2:self.finish('reached')
            else:self.arrived=None
            if self.outcome is None and now-self.sent>self.timeout:self.finish('timeout')
        self.status_pub.publish(String(json.dumps(dict(ready=ready,outcome=self.outcome,goal_sent=self.sent is not None,truth_position=p.tolist(),estimate_world=ep.tolist(),min_body_clearance_m=self.min_clearance,output_dir=str(self.output)))))
    def finish(self,outcome):
        self.outcome=outcome
        p=xyz(self.gt.pose.pose.position);ep=xyz(self.estimated.pose.pose.position)+self.start if self.estimated is not None else None
        data=dict(outcome=outcome,scene_variant=self.geom.variant,mission_seconds=time.monotonic()-self.sent,truth_final=p.tolist(),estimate_world_final=None if ep is None else ep.tolist(),truth_goal_distance_m=float(np.linalg.norm(p-self.goal)),estimate_goal_distance_m=None if ep is None else float(np.linalg.norm(ep-self.goal)),min_body_clearance_m=self.min_clearance,counts=self.counts,scan_ratio_last=self.ratio)
        (self.output/'mission_result.json').write_text(json.dumps(data,indent=2));rospy.loginfo('Transition mission result: %s',data)
    def close(self):
        with self.lock:
            self.stopping=True
            if self.sent is not None and self.outcome is None and self.gt is not None:self.finish('interrupted')
            self.csv.close();self.geometry_csv.close()

def capture_rviz(path,open_images=False):
    import re,ctypes
    from PyQt5.QtWidgets import QApplication
    tree=subprocess.check_output(['xwininfo','-root','-tree'],text=True)
    match=re.search(r'(0x[0-9a-f]+) "transition_[^"\n]* - RViz"',tree)
    if match is None:raise RuntimeError('No transition RViz window found; DISPLAY='+os.getenv('DISPLAY',''))
    wid=int(match.group(1),16)
    x=ctypes.CDLL('libX11.so.6');x.XOpenDisplay.restype=ctypes.c_void_p;x.XOpenDisplay.argtypes=[ctypes.c_char_p];d=x.XOpenDisplay(None)
    x.XRaiseWindow.argtypes=[ctypes.c_void_p,ctypes.c_ulong];x.XSetInputFocus.argtypes=[ctypes.c_void_p,ctypes.c_ulong,ctypes.c_int,ctypes.c_ulong];x.XFlush.argtypes=[ctypes.c_void_p]
    # Dismiss only RViz's modal ROS EOL notice if present; no unrelated windows.
    popup=re.search(r'(0x[0-9a-f]+) "ROS 1 End-of-Life[^"\n]*"',tree)
    if popup:
        x.XSetInputFocus(d,int(popup.group(1),16),2,0)
        xt=ctypes.CDLL('libXtst.so.6');xt.XTestFakeKeyEvent.argtypes=[ctypes.c_void_p,ctypes.c_uint,ctypes.c_int,ctypes.c_ulong]
        xt.XTestFakeKeyEvent(d,36,1,0);xt.XTestFakeKeyEvent(d,36,0,0);x.XFlush(d);time.sleep(.3)
    x.XRaiseWindow(d,wid);x.XFlush(d);time.sleep(.4)
    app=QApplication([]);pix=app.primaryScreen().grabWindow(wid)
    if pix.isNull() or not pix.save(str(path)):raise RuntimeError('RViz window screenshot failed')
    print('Actual RViz window',hex(wid),'saved to',path,flush=True)
    if open_images:
        for f in ['layout_top.png','layout_oblique.png','rviz_actual.png']:subprocess.Popen(['xdg-open',str(Path(path).parent/f)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        time.sleep(2);x.XRaiseWindow(d,wid);x.XFlush(d)
    x.XCloseDisplay.argtypes=[ctypes.c_void_p];x.XCloseDisplay(d)

if __name__=='__main__':
    if '--capture' in sys.argv:
        capture_rviz(Path(sys.argv[sys.argv.index('--capture')+1]),'--open' in sys.argv);raise SystemExit(0)
    rospy.init_node('transition_scene');node=Transition();rospy.spin()
