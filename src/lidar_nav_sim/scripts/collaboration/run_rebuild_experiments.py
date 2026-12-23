#!/usr/bin/env python3
"""Six serial closed-loop runs. All outputs are new and all processes are owned."""
import os,json,time,subprocess,socket,sys,csv,xmlrpc.client
from pathlib import Path
from run_experiments import stop,write
ROOT=Path(sys.argv[1]).resolve();ROOT.mkdir(parents=True,exist_ok=True)

def run(name,rebuild,port):
 p=ROOT/name;p.mkdir(exist_ok=False);(p/'lio').mkdir()
 env=dict(os.environ,ROS_MASTER_URI='http://127.0.0.1:'+str(port),ROS_LOG_DIR=str(p/'roslog'),OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
 with socket.socket()as sock:sock.bind(('127.0.0.1',port))
 cmd=['roslaunch','--port',str(port),'lidar_nav_sim','recovery_rebuild.launch','rebuild:='+str(rebuild).lower(),'output_dir:='+str(p)]
 write(p/'command.json',cmd);launch=bag=None
 with (p/'launch.log').open('w')as lf,(p/'record.log').open('w')as bf:
  try:
   launch=subprocess.Popen(cmd,env=env,stdout=lf,stderr=subprocess.STDOUT,start_new_session=True)
   master=xmlrpc.client.ServerProxy(env['ROS_MASTER_URI'])
   for _ in range(150):
    if launch.poll()is not None:raise RuntimeError('Launch exited')
    try:master.getPid('/rebuild_runner');break
    except Exception:time.sleep(.1)
   topics=['/sim/ground_truth','/Odometry','/lio/odom','/localization/status','/fast_lio/update_audit','/fast_lio/observability','/planning/bspline','/planning/pos_cmd','/sim/so3_cmd','/waypoint_generator/waypoints','/transition/status','/recovery/events']
   bag=subprocess.Popen(['rosbag','record','--lz4','--buffsize','128','-O',str(p/'states.bag')]+topics,env=env,stdout=bf,stderr=subprocess.STDOUT,start_new_session=True)
   start=time.monotonic();captured=False;last_inspect=0
   while time.monotonic()-start<230:
    if launch.poll()is not None:raise RuntimeError('Launch exited; check launch.log')
    if bag.poll()is not None:raise RuntimeError('Bag exited')
    if not captured and (p/'telemetry/status.csv').exists() and time.monotonic()-start>18:
     write(p/'graph.json',master.getSystemState('/rebuild_runner')[2]);subprocess.run(['rosparam','dump',str(p/'parameters.yaml')],env=env,check=True);captured=True
    if (p/'mission_result.json').exists():break
    # Identical experiment-only stopping rule: sustained stagnation in estimated
    # state for 30s, after 75s of flight. No truth feeds back to navigation.
    if time.monotonic()-last_inspect>5 and (p/'telemetry/goals.csv').exists():
     last_inspect=time.monotonic()
     try:
      import numpy as np
      with (p/'telemetry/goals.csv').open()as f:goals=list(csv.DictReader(f))
      with (p/'telemetry/predicted.csv').open()as f:rows=list(csv.DictReader(f))
      if goals and rows:
       ts=float(rows[-1]['stamp']);goal=float(goals[0]['stamp']);recent=[r for r in rows if ts-30<=float(r['stamp'])<=ts]
       points=np.array([[float(r[k])for k in ['x','y','z']]for r in recent]);speed=np.linalg.norm([float(rows[-1][k])for k in ['vx','vy','vz']])
       if ts-goal>75 and len(recent)>3000 and np.linalg.norm(np.ptp(points,axis=0))<.2 and speed<.08:
        write(p/'runner_stop.json',dict(outcome='planning_blocked',reason='Estimated position extent <0.2m for 30s; speed <0.08m/s',mission_seconds=ts-goal));break
     except (ValueError,IndexError,KeyError):pass
    time.sleep(.25)
   else:write(p/'runner_stop.json',dict(outcome='runner_timeout'))
  except Exception as e:
   write(p/'runner_failure.json',dict(error=str(e)));print(name,'FAILED',str(e),flush=True)
  finally:
   # Stop scene first so it writes the interrupted final result, recorder second.
   stop(launch);stop(bag)
 if (p/'mission_result.json').exists():print(name,(p/'mission_result.json').read_text(),flush=True)
 else:print(name,'no mission result',flush=True)

for i in range(1,4):
 for label,rebuild in [('A',False),('B',True)]:
  run('%s_%02d'%(label,i),rebuild,11600+(i-1)*2+(label=='B'))
print('SIX_RUNS_COMPLETE',flush=True)
