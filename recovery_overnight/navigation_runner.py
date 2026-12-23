"""Conditional closed-loop exploration using cloned launch configurations only."""
import argparse,json,os,signal,socket,subprocess,sys,time,traceback,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from .common import read,write

WS=Path('/home/butterfly/nav_ws')

def stop(p):
    if p is None or p.poll()is not None:return
    for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGKILL):
        if p.poll()is not None:return
        os.killpg(p.pid,sig)
        try:p.wait(timeout=20 if sig==signal.SIGINT else 5);return
        except subprocess.TimeoutExpired:pass

def launch_files(out,model,mode):
    normal=ET.parse(WS/'src/lidar_nav_sim/launch/normal.launch')
    for node in normal.getroot().findall('node'):
        if node.get('name')=='so3_control':
            next(x for x in node.findall('remap')if x.get('from')=='~odom').set('to','/lio/odom')
        if node.get('name')=='traj_server':
            next(x for x in node.findall('remap')if x.get('from')=='/position_cmd').set('to','/dard44/planned_cmd')
    normal.write(out/'normal.launch')
    launch=ET.parse(WS/'src/lidar_nav_sim/launch/collaboration.launch');root=launch.getroot()
    for node in root.findall('node'):
        if node.get('name')=='collaboration_scene':next(x for x in node.findall('param')if x.get('name')=='navigation_odom').set('value','/dard44/odom')
    inc=next(i for i in root.findall('include')if i.get('file').endswith('normal.launch'));inc.set('file',str(out/'normal.launch'))
    ET.SubElement(inc,'arg',name='navigation_odom',value='/dard44/odom');ET.SubElement(inc,'arg',name='navigation_cloud',value='/dard44/cloud')
    for name,value in [('hard_ceiling','true'),('ceiling_body_margin','0.33'),('vertical_inflation','0.33')]:ET.SubElement(root,'param',name='/ego_planner_node/grid_map/'+name,value=value)
    node=ET.SubElement(root,'node',pkg='lidar_nav_sim',type=str(WS/'recovery_overnight/online.py'),name='dard44_online',required='true',output='screen')
    for name,value in [('model',str(model)),('mode',mode),('output',str(out))]:ET.SubElement(node,'param',name=name,value=value)
    launch.write(out/'navigation.launch')

def run(root,model):
    root=Path(root);root.mkdir(exist_ok=True);cases=[('normal_structured','structured','learned','ideal')]
    for profile in ('ideal','noisy_bias'):
        for mode in ('none','physics','learned'):cases.append((profile+'_'+mode,'smooth',mode,profile))
    outcomes=[]
    for i,(name,variant,mode,profile)in enumerate(cases):
        out=root/name
        if(out/'mission_result.json').exists():outcomes.append(dict(name=name,**read(out/'mission_result.json')));continue
        out.mkdir(exist_ok=True);(out/'lio').mkdir(exist_ok=True);launch_files(out,model,mode)
        port=11744+i
        with socket.socket()as s:s.bind(('127.0.0.1',port))
        env=dict(os.environ,ROS_MASTER_URI='http://127.0.0.1:'+str(port),ROS_LOG_DIR=str(out/'roslog'),OMP_NUM_THREADS='3',OPENBLAS_NUM_THREADS='1')
        p=b=None
        with(out/'launch.log').open('w')as log,(out/'bag.log').open('w')as blog:
            try:
                p=subprocess.Popen(['roslaunch','--port',str(port),str(out/'navigation.launch'),'scene_variant:='+variant,'auto_start:=true','rviz:=false','imu_profile:='+profile,'output_dir:='+str(out)],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                time.sleep(3)
                b=subprocess.Popen(['rosbag','record','--lz4','-O',str(out/'states.bag'),'/sim/ground_truth','/sim/imu','/Odometry','/lio/odom','/dard44/odom','/localization/status','/fast_lio/update_audit','/planning/bspline','/planning/pos_cmd','/dard44/planned_cmd','/transition/status'],env=env,stdout=blog,stderr=subprocess.STDOUT,start_new_session=True)
                start=time.time()
                while time.time()-start<240 and not(out/'mission_result.json').exists():
                    if(root.parent/'STOP').exists():raise InterruptedError('User stopped')
                    if p.poll()is not None:raise RuntimeError('Navigation launch exited')
                    time.sleep(1)
                outcomes.append(dict(name=name,**read(out/'mission_result.json',dict(outcome='timeout'))))
            except Exception:outcomes.append(dict(name=name,outcome='error',error=traceback.format_exc()))
            finally:stop(p);stop(b)
        # True pose is used ONLY here and by the existing scene's evaluation.
        try:
            import rosbag
            tt=[];truth=[];ot=[];est=[]
            with rosbag.Bag(str(out/'states.bag'))as bag:
                for topic,msg,_ in bag.read_messages(topics=['/sim/ground_truth','/dard44/odom']):
                    q=msg.pose.pose.position
                    if topic=='/sim/ground_truth':tt.append(msg.header.stamp.to_sec());truth.append([q.x,q.y,q.z])
                    else:ot.append(msg.header.stamp.to_sec());est.append([q.x+2,q.y,q.z+1.2])
            tt=np.array(tt);truth=np.array(truth);ot=np.array(ot);est=np.array(est);mask=(ot>=tt[0])&(ot<=tt[-1]);ot=ot[mask];est=est[mask]
            ref=np.column_stack([np.interp(ot,tt,truth[:,j])for j in range(3)]);error=np.linalg.norm(est-ref,axis=1);outcomes[-1]['corrected_position_rmse_m']=float(np.sqrt(np.mean(error**2)));np.savez_compressed(out/'evaluation.npz',time=ot,estimate=est,truth=ref,error=error)
        except Exception:outcomes[-1]['evaluation_error']=traceback.format_exc()
        write(root/'results.json',outcomes)
    write(root.parent/'navigation_done.json',dict(results=outcomes,exploratory=True,not_an_independent_generalization_test=True))
    write(root.parent/'navigation_status.json',dict(status='complete',results=outcomes))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--model',required=True);a=p.parse_args();run(a.root,a.model)
