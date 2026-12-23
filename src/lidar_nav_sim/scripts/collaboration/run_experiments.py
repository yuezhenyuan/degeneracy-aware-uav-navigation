#!/usr/bin/env python3
"""Sequential, isolated ROS experiments using the existing dynamics/EGO chain."""
import argparse,csv,json,os,signal,socket,subprocess,sys,time,tarfile,hashlib,xmlrpc.client
from pathlib import Path
import numpy as np
SCRIPTS=Path(__file__).resolve().parents[1];sys.path.insert(0,str(SCRIPTS/'navigation'))
from transition_geometry import Geometry
WS=SCRIPTS.parents[2]

def write(path,data):Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def stop(p):
    if p is None or p.poll()is not None:return
    for sig,timeout in [(signal.SIGINT,20),(signal.SIGTERM,8)]:
        if p.poll()is not None:return
        os.killpg(p.pid,sig)
        try:p.wait(timeout=timeout);return
        except subprocess.TimeoutExpired:pass
    if p.poll()is None:os.killpg(p.pid,signal.SIGKILL);p.wait()

def case(root,name,variant,port,profile):
    path=root/name;path.mkdir();(path/'lio').mkdir()
    with socket.socket()as check:check.bind(('127.0.0.1',port))
    env=dict(os.environ,ROS_MASTER_URI='http://127.0.0.1:'+str(port),OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',ROS_LOG_DIR=str(path/'roslog'))
    command=['roslaunch','--port',str(port),'lidar_nav_sim','collaboration.launch','scene_variant:='+variant,'auto_start:=true','rviz:=false','imu_profile:='+profile,'output_dir:='+str(path)]
    write(path/'command.json',command)
    launch=record=None
    with(path/'launch.log').open('w')as log,(path/'record.log').open('w')as record_log:
        try:
            launch=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            master=xmlrpc.client.ServerProxy(env['ROS_MASTER_URI']);ready=False
            for _ in range(100):
                if launch.poll()is not None:raise RuntimeError('roslaunch exited during startup')
                try:
                    master.getPid('/collaboration_audit');ready=True;break
                except Exception:time.sleep(.1)
            if not ready:raise RuntimeError('ROS master startup timeout')
            topics=['/sim/ground_truth','/Odometry','/lio/odom','/localization/status','/fast_lio/update_audit','/fast_lio/observability','/planning/bspline','/planning/pos_cmd','/sim/so3_cmd','/waypoint_generator/waypoints','/transition/status']
            record=subprocess.Popen(['rosbag','record','--bz2','-O',str(path/'states.bag')]+topics,env=env,stdout=record_log,stderr=subprocess.STDOUT,start_new_session=True)
            begin=time.monotonic();graph_saved=False
            while time.monotonic()-begin<240:
                if not graph_saved and (path/'telemetry/status.csv').exists() and time.monotonic()-begin>18:
                    graph=master.getSystemState('/collaboration_audit')[2];write(path/'graph.json',graph)
                    subprocess.run(['rosparam','dump',str(path/'parameters.yaml')],env=env,check=True,stdout=subprocess.DEVNULL)
                    graph_saved=True
                if(path/'mission_result.json').exists():
                    result=json.loads((path/'mission_result.json').read_text());print(name,json.dumps(result),flush=True);return
                if launch.poll()is not None:raise RuntimeError('roslaunch exited; inspect launch.log')
                if record.poll()is not None:raise RuntimeError('Recorder exited; inspect record.log')
                time.sleep(.2)
            raise TimeoutError('No mission result after 240 s')
        except Exception as e:
            write(path/'runner_failure.json',dict(error=str(e)));raise
        finally:
            stop(record);stop(launch)

def array(path):
    with Path(path).open()as f:
        rows=list(csv.DictReader(f))
    return rows

def analyze(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    config=SCRIPTS.parent/'config/collaboration.yaml';summaries={}
    fig,axes=plt.subplots(2,3,figsize=(16,8),constrained_layout=True)
    for i,(name,variant)in enumerate([('normal_structured','structured'),('smooth_corridor','smooth')]):
        p=root/name;geometry=Geometry(variant,config);start=np.asarray(geometry.config['start']);goal=np.asarray(geometry.config['goal'])
        truth=np.array([[float(r[k])for k in ['stamp','x','y','z']]for r in array(p/'telemetry/truth.csv')]);lio=np.array([[float(r[k])for k in ['stamp','x','y','z']]for r in array(p/'telemetry/lio.csv')])
        status=array(p/'telemetry/status.csv');result=json.loads((p/'mission_result.json').read_text())
        goals=array(p/'telemetry/goals.csv');begin=float(goals[0]['stamp']);end=begin+result['mission_seconds'];mask=(truth[:,0]>=begin)&(truth[:,0]<=end)
        truth=truth[mask];lio=lio[(lio[:,0]>=truth[0,0])&(lio[:,0]<=truth[-1,0])]
        commands=np.array([[float(r[k])for k in ['stamp','x','y','z']]for r in array(p/'telemetry/command.csv')])
        commands=commands[(commands[:,0]>=truth[0,0])&(commands[:,0]<=truth[-1,0])]
        command_position=commands[:,1:]+start
        reference=np.stack([np.interp(lio[:,0],truth[:,0],truth[:,j])for j in range(1,4)],axis=1)
        estimates=lio[:,1:]+start;error=estimates-reference;norm=np.linalg.norm(error,axis=1)
        clearance=geometry.clearance(truth[:,1:],geometry.config['body_radius'])
        rows=[r for r in status if truth[0,0]<=float(r['stamp'])<=truth[-1,0]]
        covariance_min=min(float(r['covariance_min_eigenvalue'])for r in rows);symmetry=max(float(r['covariance_symmetry_error'])for r in rows)
        states={label:sum(int(r['state'])==state for r in rows)for state,label in [(0,'invalid'),(1,'healthy'),(2,'degraded'),(3,'recovering')]}
        graph=json.loads((p/'graph.json').read_text());forbidden=[];actual={}
        algorithm_nodes={'/laserMapping','/lio_predictor','/ego_planner_node','/so3_control','/localization_status'}
        for topic,nodes in graph[1]:
            relevant=sorted(set(nodes)&algorithm_nodes)
            if relevant:actual[topic]=relevant
            if relevant and(topic=='/sim/ground_truth'or topic.startswith('/transition/reference/')):forbidden.append(topic)
        checks=dict(no_truth_or_reference_algorithm_subscribers=not forbidden,no_learning_nodes=not any('learning' in n for _,ns in graph[0]for n in ns),
            covariance_position_psd=covariance_min>=-1e-9,covariance_symmetric=symmetry<1e-9,bag_closed=(p/'states.bag').exists()and not list(p.glob('*.active')),
            planner_uses_estimated_cloud='/cloud_registered'in actual and '/ego_planner_node'in actual['/cloud_registered'],controller_uses_estimated_state='/lio/odom'in actual and '/so3_control'in actual['/lio/odom'])
        write(p/'interface_checks.json',dict(checks=checks,algorithm_subscriptions=actual))
        summary=dict(scene=variant,profile='ideal',outcome=result['outcome'],mission_seconds=result['mission_seconds'],truth_final=result['truth_final'],estimate_world_final=result['estimate_world_final'],
            position_rmse_3d_m=float(np.sqrt(np.mean(norm**2))),axial_position_rmse_m=float(np.sqrt(np.mean(error[:,0]**2))),max_position_error_m=float(norm.max()),
            truth_goal_distance_m=result['truth_goal_distance_m'],min_body_clearance_m=float(clearance.min()),collision=bool(clearance.min()<=0 or result['outcome']=='collision'),
            truth_path_length_m=float(np.linalg.norm(np.diff(truth[:,1:],axis=0),axis=1).sum()),state_frames=states,covariance_min_eigenvalue=covariance_min,interface_checks=checks)
        summaries[name]=summary;write(p/'metrics.json',summary)
        np.savetxt(p/'aligned_error.csv',np.c_[lio[:,0],error,norm],delimiter=',',header='stamp,ex,ey,ez,error3d',comments='')
        np.savetxt(p/'actual_clearance.csv',np.c_[truth[:,0],clearance],delimiter=',',header='stamp,body_clearance',comments='')
        ax=axes[i,0]
        for reg in geometry.config['regions']:
            a,b=reg['x'];w=reg['half_width'];ax.plot([a,b],[w,w],color='gray');ax.plot([a,b],[-w,-w],color='gray')
        for x,y,r in geometry.columns:ax.add_patch(Circle((x,y),r,color='#a65e40'))
        ax.plot(truth[:,1],truth[:,2],label='actual');ax.plot(estimates[:,0],estimates[:,1],label='LIO estimate',ls='--');ax.plot(command_position[:,0],command_position[:,1],label='commanded trajectory',ls=':',color='green');ax.scatter(*start[:2],color='green');ax.scatter(*goal[:2],color='red');ax.scatter(*truth[-1,1:3],color='black',marker='x');ax.set(xlabel='world x / m',ylabel='world y / m',title=name+' / '+result['outcome']);ax.set_aspect('auto');ax.set_xlim(0,65);ax.set_ylim(-4.5,4.5);ax.legend(fontsize=8);ax.grid(alpha=.2)
        axes[i,1].plot(lio[:,0]-begin,norm,label='3D error');axes[i,1].plot(lio[:,0]-begin,error[:,0],label='signed corridor-axis error');axes[i,1].set(xlabel='mission time / s',ylabel='position error / m');axes[i,1].legend(fontsize=8)
        axes[i,2].plot(truth[:,0]-begin,clearance);axes[i,2].axhline(0,color='red',ls='--');axes[i,2].set(xlabel='mission time / s',ylabel='actual body clearance / m')
        weak_times=[float(r['stamp'])-begin for r in rows if int(r['state'])==2]
        if weak_times:
            for panel in [axes[i,1],axes[i,2]]:panel.axvspan(min(weak_times),max(weak_times),color='gold',alpha=.12)
        # Per-case 3D flight and online geometry plots.
        f=plt.figure(figsize=(14,6));ax3=f.add_subplot(121,projection='3d');ax3.plot(truth[:,1],truth[:,2],truth[:,3],label='actual');ax3.plot(estimates[:,0],estimates[:,1],estimates[:,2],label='LIO');ax3.plot(command_position[:,0],command_position[:,1],command_position[:,2],label='commanded',ls=':',color='green');ax3.scatter(*goal,color='red');ax3.scatter(*truth[-1,1:],marker='x',color='black',s=60)
        for y in [-2,2]:ax3.plot([10,50],[y,y],[3,3],ls='--',color='gray',alpha=.6)
        for xx in [10,50]:ax3.plot([xx,xx],[-2,2],[3,3],ls='--',color='gray',alpha=.6)
        ax3.text(30,2,3.1,'ceiling z=3 m');ax3.set(xlabel='x/m',ylabel='y/m',zlabel='z/m',title=name+' / '+result['outcome'],zlim=(0,3.2),ylim=(-4,4));ax3.legend(fontsize=8);ax3.set_box_aspect((10,3,3))
        aa=f.add_subplot(122);st=np.array([float(r['stamp'])-begin for r in rows]);aa.plot(st,[float(r['ratio'])for r in rows],label='online scan ratio');aa.plot(st,[min(float(r['gain_'+str(j)])for j in range(3))for r in rows],label='minimum reliable gain');aa.set(xlabel='mission time/s',title='Actual estimator geometry (not region labels)');aa.legend();aa.grid(alpha=.2);f.tight_layout();f.savefig(p/'flight_and_geometry.png',dpi=160);plt.close(f)
    fig.savefig(root/'navigation_comparison.png',dpi=170);plt.close(fig)
    write(root/'summary.json',summaries)
    lines=['定位—规划闭环第一阶段（2026-12-17）','', '同一65m场景、起点(2,0,1.2)、目标(63,0,1.2)、同一出口错位立柱。正常对照使用墙面凹槽，光滑版本仅移除轴向结构。理想IMU、15m雷达；扩散关闭，EGO算法及参数保持不变。', '', '场景\t结果\t位置RMSE/m\t最小机体净距/m\t任务时间/s\t实际终点']
    for name,s in summaries.items():lines.append('%s\t%s\t%.4f\t%.4f\t%.2f\t%s'%(name,s['outcome'],s['position_rmse_3d_m'],s['min_body_clearance_m'],s['mission_seconds'],s['truth_final']))
    lines+=['','误差按LIO时间戳插值动力学真值，只用启动前固定坐标偏移，不做轨迹拟合。真实距离在200Hz动力学位置上用同一场景几何评估，机体保守球半径0.33m。碰撞是几何相交判定，现有动力学没有接触力响应。',
        '在线算法不订阅真值或参考地图，真值只参与传感器生成和离线评价。退化与恢复帧来自定位器实际判定。',
        '协方差接口为/localization/status的10Hz扫描后验，已修复索引和姿态坐标变换。/lio/odom是高频预测，携带的协方差沿用最近扫描值，本阶段不能将它视为完整高频协方差传播结果；未来风险规划应读取带原始时间戳的状态接口。',
        '本轮只检验闭环基础，不代表退化安全导航已经解决。']
    (root/'RESULTS.txt').write_text('\n'.join(lines)+'\n');print(json.dumps(summaries,indent=2),flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);parser.add_argument('--port',type=int,default=11571);parser.add_argument('--analyze-only',action='store_true');args=parser.parse_args()
    root=Path(args.output).resolve()
    if not args.analyze_only:
        # The caller may already have created a backup/build directory.
        if(root/'normal_structured').exists()or(root/'smooth_corridor').exists():raise FileExistsError('Existing cases; choose a new output directory')
        root.mkdir(parents=True,exist_ok=True)
        with tarfile.open(root/'source_snapshot.tar.gz','w:gz')as t:
            for path in ['src/lidar_nav_sim','src/FAST_LIO/src/laserMapping.cpp','src/FAST_LIO/include/navigation_covariance.hpp','nav.sh']:
                t.add(WS/path,arcname=path,filter=lambda i:None if '__pycache__'in i.name else i)
        for i,(name,variant)in enumerate([('normal_structured','structured'),('smooth_corridor','smooth')]):
            case(root,name,variant,args.port+i,'ideal')
    analyze(root)

if __name__=='__main__':main()
