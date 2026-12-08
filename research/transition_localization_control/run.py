import os,sys,time,json,signal,subprocess,hashlib,tarfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import yaml
ROOT=Path(__file__).resolve().parent;WS=Path(__file__).resolve().parents[2]

def run(name,port,odom):
 root=ROOT/name;root.mkdir();(root/'lio').mkdir();env=dict(os.environ,ROS_MASTER_URI='http://localhost:'+str(port),OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',ROS_LOG_DIR=str(root/'roslog'))
 args=['roslaunch','--port',str(port),'lidar_nav_sim','transition.launch','output_dir:='+str(root),'auto_start:=true','rviz:=false','open_images:=false','mission_timeout:=120','navigation_odom:='+odom]
 if name=='C_consistent':args.append('navigation_cloud:=/control_test/cloud_registered')
 (root/'command.json').write_text(json.dumps(args,indent=2));log=(root/'launch.log').open('w');p=subprocess.Popen(args,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);children=[]
 try:
  time.sleep(3)
  if name!='A_lio':
   children.append(subprocess.Popen(['/usr/bin/python3',str(ROOT/'accurate_odom.py')]+(['--register'] if name=='C_consistent' else []),env=env,stdout=(root/'bridge.log').open('w'),stderr=subprocess.STDOUT,start_new_session=True))
  dump=subprocess.run(['rosparam','dump',str(root/'parameters.yaml')],env=env,capture_output=True,text=True);assert dump.returncode==0,dump.stderr
  children.append(subprocess.Popen(['rosbag','record','-O',str(root/'states.bag'),'/sim/ground_truth','/Odometry','/lio/odom','/control_test/odom','/planning/pos_cmd','/fast_lio/observability','/fast_lio/update_audit','/scan_geometry/observability'],env=env,stdout=(root/'record.log').open('w'),stderr=subprocess.STDOUT,start_new_session=True))
  # Capture actual subscribers independently for each ROS master.
  import xmlrpc.client
  master=xmlrpc.client.ServerProxy(env['ROS_MASTER_URI']);time.sleep(2)
  state=master.getSystemState('/control_test_audit')[2];(root/'graph.json').write_text(json.dumps(state,indent=2))
  begin=time.monotonic()
  while time.monotonic()-begin<160:
   if (root/'mission_result.json').exists():
    result=json.loads((root/'mission_result.json').read_text());print(name,json.dumps(result),flush=True);return result
   if p.poll() is not None:raise RuntimeError(name+' launch exited; see launch.log')
   time.sleep(.1)
  raise TimeoutError(name+' no mission result')
 finally:
  for child in children+[p]:
   if child.poll() is None:os.killpg(child.pid,signal.SIGINT)
  for child in children+[p]:
   try:child.wait(timeout=15)
   except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGTERM);child.wait(timeout=5)
  log.close()
if __name__=='__main__':
 paths=['src/lidar_nav_sim/launch','src/lidar_nav_sim/scripts/navigation','src/lidar_nav_sim/config/transition.yaml','src/lidar_nav_sim/config/lio.yaml','src/FAST_LIO/include/degeneracy','src/FAST_LIO/src/laserMapping.cpp']
 with tarfile.open(ROOT/'source_snapshot.tar.gz','w:gz') as t:
  for n in paths:t.add(WS/n,arcname=n,filter=lambda x:None if '__pycache__' in x.name else x)
 (ROOT/'binaries.json').write_text(json.dumps({n:hashlib.sha256((WS/n).read_bytes()).hexdigest() for n in ['devel/lib/fast_lio/fastlio_mapping','devel/lib/ego_planner/ego_planner_node']},indent=2))
 with ThreadPoolExecutor(2) as pool:
  futures={name:pool.submit(run,name,port,odom) for name,port,odom in [('A_lio',11471,'/lio/odom'),('B_accurate',11472,'/control_test/odom')]}
  result={n:f.result() for n,f in futures.items()};(ROOT/'comparison.json').write_text(json.dumps(result,indent=2));print('DONE',flush=True)
