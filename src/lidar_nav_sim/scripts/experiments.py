#!/usr/bin/env python3
"""Experiment manager: auto | axial | geometry | imu-audit | inertial.

Each output directory is new. Recording/replay uses an isolated ROS master and
verifies complete identical sensor streams. Scene/truth data is evaluation only.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
import xmlrpc.client
import numpy as np
import rosbag
sys.path.insert(0,str(Path(__file__).resolve().parent))
from diagnostics import analyze, integrate_imu
TOPICS=['/sim/lidar','/sim/imu','/sim/ground_truth','/sim/probe_elapsed']


# ==========================================================================
# 1. Shared ROS lifecycle, recording, replay and sensor evidence
# ==========================================================================

class Session:
    def __init__(self,folder,port):
        self.folder=folder;self.port=port;self.children=[];self.files=[]
        self.env=os.environ.copy();self.env.update(ROS_MASTER_URI='http://localhost:%d'%port,OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        self.master=xmlrpc.client.ServerProxy(self.env['ROS_MASTER_URI'])

    def launch(self,name,command):
        out=(self.folder/(name+'.log')).open('w');self.files.append(out)
        p=subprocess.Popen(command,env=self.env,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
        self.children.append(p);return p

    @staticmethod
    def stop(p):
        if p.poll() is None:
            os.killpg(p.pid,signal.SIGINT)
            try:p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid,signal.SIGTERM);p.wait(timeout=10)

    def close(self):
        previous=signal.signal(signal.SIGINT,signal.SIG_IGN)
        try:
            for p in reversed(self.children):self.stop(p)
            for out in self.files:out.close()
        finally:signal.signal(signal.SIGINT,previous)

    def start_master(self):
        with socket.socket() as sock:
            if sock.connect_ex(('127.0.0.1',self.port))==0:raise RuntimeError('Port already in use')
        p=self.launch('master',['roscore','-p',str(self.port)])
        self.wait(lambda:self.master.getPid('/ablation_runner')[0]==1,p)

    def wait(self,condition,process=None,timeout=20):
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            if process is not None and process.poll() is not None:raise RuntimeError('Child exited; inspect '+str(self.folder))
            try:
                if condition():return
            except (OSError,xmlrpc.client.Error):pass
            time.sleep(.1)
        raise RuntimeError('Readiness timeout; inspect '+str(self.folder))

    def subscribed(self,node,topics):
        subs=dict(self.master.getSystemState('/ablation_runner')[2][1])
        return all(node in subs.get(t,[]) for t in topics)

    def set_param(self,key,value):
        result=self.master.setParam('/ablation_runner',key,value)
        if result[0]!=1:raise RuntimeError(result)

    def collector(self,playback=False):
        extra=['--completion-param','/ablation/playback_done'] if playback else []
        return self.launch('collector',[sys.executable,str(Path(__file__).resolve().with_name('diagnostics.py')),'collect','--output',str(self.folder),'--timeout','600' if playback else '180','__name:=ablation_collector']+extra)

def record(root,port,simulation_args=None):
    folder=root/'recording';folder.mkdir();session=Session(folder,port)
    try:
        session.start_master()
        recorder=session.launch('recorder',['rosbag','record','-O',str(root/'smooth.bag'),'--buffsize=256','__name:=ablation_recorder']+TOPICS)
        session.wait(lambda:session.subscribed('/ablation_recorder',TOPICS),recorder)
        launch=session.launch('simulation',['roslaunch','lidar_nav_sim','corridor_probe.launch','rviz:=false','pillars:=false','yaw_mode:=none','debug_log_dir:='+str(folder)]+(simulation_args or []))
        collector=session.collector();collector.wait(timeout=90)
        if collector.returncode:raise RuntimeError('Recording collector failed')
        metadata={key:session.master.getParam('/ablation_runner',key)[2] for key in ('/experiment/probe_start','/experiment/scene','/experiment/renderer','/experiment/yaw','/experiment/acc_bias_x','/experiment/trajectory','/experiment/imu_model')}
        session.stop(recorder);session.stop(launch)
        (root/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    finally:session.close()
    return metadata

def bag_evidence(root):
    hashes={topic:hashlib.sha256() for topic in TOPICS[:2]};counts={t:0 for t in hashes};last={}
    with rosbag.Bag(str(root/'smooth.bag')) as bag:
        for topic,msg,_ in bag.read_messages(topics=list(hashes)):
            stream=io.BytesIO();msg.serialize(stream);hashes[topic].update(stream.getvalue());counts[topic]+=1;last[topic]=msg.header.stamp.to_sec()
    result=dict(counts=counts,last_header_stamp=last,sha256={k:v.hexdigest() for k,v in hashes.items()},bag_sha256=hashlib.sha256((root/'smooth.bag').read_bytes()).hexdigest())
    (root/'input_evidence.json').write_text(json.dumps(result,indent=2)+'\n');return result

def replay(root,name,suppress,metadata,port,rate,adaptive=False,run_analysis=True,guard=False,guard_mode=2,imu_init_seconds=0.,trace_matches=False,consistent_planes=False,independent_audit=True):
    folder=root/name;folder.mkdir();session=Session(folder,port)
    try:
        session.start_master();session.set_param('/use_sim_time',True)
        for key,value in metadata.items():session.set_param(key,value)
        estimator=session.launch('estimator',['roslaunch','lidar_nav_sim','sensing.xml','renderer:=analytic','debug_log_dir:='+str(folder),'suppress_corridor_x_lidar:='+str(suppress).lower(),'adaptive_gate:='+str(adaptive).lower(),'guard_inertial_updates:='+str(guard).lower(),'inertial_guard_mode:='+str(guard_mode),'imu_init_seconds:='+str(imu_init_seconds),'trace_matches:='+str(trace_matches).lower(),'consistent_planes:='+str(consistent_planes).lower()])
        if independent_audit:session.launch('geometry',['rosrun','lidar_nav_sim','diagnostics.py','audit'])
        session.wait(lambda:session.subscribed('/laserMapping',['/sim/lidar','/sim/imu']))
        (folder/'parameters.json').write_text(json.dumps(session.master.getParam('/ablation_runner','/')[2],indent=2)+'\n')
        binary=Path(__file__).resolve().parents[3]/'devel/lib/fast_lio/fastlio_mapping'
        (folder/'binary_sha256.txt').write_text(hashlib.sha256(binary.read_bytes()).hexdigest()+'\n')
        session.set_param('/ablation/independent_audit',bool(independent_audit))
        session.set_param('/ablation/playback_done',False)
        session.set_param('/ablation/last_audit_stamp',0.)
        collector=session.collector(playback=True)
        session.wait(lambda:session.subscribed('/ablation_collector',TOPICS+['/fast_lio/update_audit']))
        player=session.launch('player',['rosbag','play','--clock','--hz=200','--delay=2','-r',str(rate),str(root/'smooth.bag')])
        player.wait(timeout=160)
        if player.returncode:raise RuntimeError('Bag playback failed')
        # At EOF rosbag stops /clock. Continue only the clock, never sensor
        # data, so ROS Rate loops can finish an instrumented processing backlog.
        with rosbag.Bag(str(root/'smooth.bag')) as bag: clock_end=bag.get_end_time()
        evidence=json.loads((root/'input_evidence.json').read_text())
        target=evidence.get('last_header_stamp',{}).get('/sim/lidar')
        if target is None: target=bag_evidence(root)['last_header_stamp']['/sim/lidar']
        clock_code="""import sys,time,rospy
from rosgraph_msgs.msg import Clock
rospy.init_node('replay_drain_clock',anonymous=True,disable_signals=True)
pub=rospy.Publisher('/clock',Clock,queue_size=1)
start=time.monotonic();base=float(sys.argv[1])
while not rospy.is_shutdown():
 pub.publish(Clock(rospy.Time.from_sec(base+time.monotonic()-start)))
 time.sleep(.005)
"""
        drain_clock=session.launch('drain_clock',[sys.executable,'-c',clock_code,str(clock_end)])
        # Keep /clock alive while ROS Rate-based estimator nodes shut down.
        session.children.remove(drain_clock);session.children.insert(1,drain_clock)
        session.wait(lambda:session.master.getParam('/ablation_runner','/ablation/last_audit_stamp')[2]>=target-1e-5,timeout=120)
        last=session.master.getParam('/ablation_runner','/ablation/last_audit_stamp')[2]
        (folder/'drain_check.json').write_text(json.dumps(dict(target_stamp=target,last_audit_stamp=last,complete=last>=target-1e-5),indent=2)+'\n')
        # CPU includes matching, geometry support, propagation and publication.
        children=Path('/proc/%d/task/%d/children'%(estimator.pid,estimator.pid))
        runtime={}
        if children.exists():
            for child in children.read_text().split():
                proc=Path('/proc')/child
                if (proc/'comm').read_text().strip()=='fastlio_mapping':
                    stat=(proc/'stat').read_text().split()
                    runtime['estimator_cpu_seconds']=(int(stat[13])+int(stat[14]))/os.sysconf('SC_CLK_TCK')
                    runtime['status']=(proc/'status').read_text()
        (folder/'runtime.json').write_text(json.dumps(runtime,indent=2)+'\n')
        session.set_param('/ablation/playback_done',True)
        collector.wait(timeout=20)
        if collector.returncode:raise RuntimeError('Replay collector failed')
    finally:session.close()
    analysis=analyze(folder) if run_analysis else None
    return dict(summary=json.loads((folder/'summary.json').read_text()),analysis=analysis)

def main_axial(argv=None):
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);parser.add_argument('--port',type=int,default=11337);parser.add_argument('--rate',type=float,default=.5)
    args=parser.parse_args(argv)
    if not .25<=args.rate<=1:parser.error('rate must be between 0.25 and 1')
    root=Path(args.output).expanduser().resolve();root.mkdir(parents=True,exist_ok=False)
    print('Recording a single smooth-corridor dataset ...',flush=True);metadata=record(root,args.port)
    evidence=bag_evidence(root)
    results={}
    for name,flag in [('baseline',False),('axial_limited',True)]:
        print('Replaying '+name+' ...',flush=True);results[name]=replay(root,name,flag,metadata,args.port,args.rate)
    same=results['baseline']['summary']['input_sha256']==results['axial_limited']['summary']['input_sha256']
    matches_bag={name:all(case['summary']['input_sha256'][key]==evidence['sha256'][topic] for key,topic in [('lidar','/sim/lidar'),('imu','/sim/imu')]) for name,case in results.items()}
    comparison=dict(identical_received_sensor_streams=same,received_all_recorded_sensor_messages=matches_bag,input=evidence,cases=results,
        intervention='Known camera_init x corridor axis; zero only LiDAR direct axial translation Jacobian. Same residual formula, other Jacobian columns, parameters and binary. Covariance-mediated axial corrections remain possible. Default disabled.',
        baseline='Current workspace FAST-LIO with existing simulator adapters and diagnostic instrumentation; upstream matching and filtering retained when switch is off.',
        caveat='Single ideal-IMU kinematic dataset; known-axis ablation, not automatic degeneracy detection or closed-loop navigation. Prediction starts from previous corrected state.')
    comparison['checks']=validate_axial(root,comparison)
    (root/'comparison.json').write_text(json.dumps(comparison,indent=2)+'\n')
    plot_axial(root)
    if not all(comparison['checks'].values()):raise RuntimeError('Paired comparison validation failed; inspect comparison.json')
    print('Valid paired comparison saved in '+str(root),flush=True)

def validate_axial(root,comparison):
    import numpy as np
    evidence=comparison['input']
    checks=dict(identical_sensor_streams=comparison['identical_received_sensor_streams'],
        all_recorded_messages_received=all(comparison['received_all_recorded_sensor_messages'].values()))
    for name,expected in [('baseline',0.),('axial_limited',1.)]:
        summary=comparison['cases'][name]['summary']
        audit=np.atleast_1d(np.genfromtxt(str(root/name/'update_audit.csv'),names=True,delimiter=','))
        checks[name+'_completed']=summary['completed'] and len(audit)>200
        checks[name+'_counts_match_bag']=summary['counts']['imu']==evidence['counts']['/sim/imu'] and summary['counts']['scans']==evidence['counts']['/sim/lidar']
        checks[name+'_correct_switch']=bool(np.all(audit['axial_lidar_jacobian_suppressed']==expected))
        expected_info=0. if expected else audit['raw_axial_information']
        checks[name+'_correct_effective_axial_information']=bool(np.allclose(audit['effective_axial_information'],expected_info,atol=1e-12,rtol=0.))
        checks[name+'_finite_states']=all(bool(np.all(np.isfinite(audit[k]))) for k in audit.dtype.names)
    return checks

def plot_axial(root):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,1,figsize=(10,9),sharex=True)
    for name,color in [('baseline','#d55e00'),('axial_limited','#0072b2')]:
        folder=root/name
        load=lambda f:np.genfromtxt(str(folder/f),names=True,delimiter=',')
        g=load('geometry.csv');start=g['stamp'][0]-g['elapsed_s'][0]
        data=load('update_audit.csv');truth=load('ground_truth.csv');imu=load('imu_integrated.csv')
        t=data['stamp']-start
        axes[0].plot(t,data['post_position_0'],label=name,color=color)
        xyz=np.column_stack([data['post_position_'+str(i)] for i in range(3)])
        gt=np.column_stack([np.interp(data['stamp'],truth['stamp'],truth[k]) for k in ('x','y','z')]);gt[:,2]-=1.5
        axes[1].plot(t,np.linalg.norm(xyz-gt,axis=1),label=name,color=color)
        axes[2].plot(t,data['post_velocity_0'],label=name,color=color)
        if name=='baseline':
            axes[0].plot(truth['stamp']-start,truth['x'],'k--',label='Reference')
            axes[0].plot(imu['stamp']-start,imu['x'],':',color='gray',label='Independent IMU integration')
            axes[2].plot(imu['stamp']-start,imu['vx'],'k--',label='Independent IMU integration')
    for ax in axes:ax.grid(alpha=.3);ax.legend(fontsize=8);ax.set_xlim(0,26)
    axes[0].set_ylabel('Position x (m)');axes[1].set_ylabel('3D position error (m)');axes[2].set_ylabel('Velocity x (m/s)');axes[2].set_xlabel('Recorded time after initialization (s)')
    fig.suptitle('One recorded dataset: baseline vs direct axial LiDAR Jacobian removed')
    fig.tight_layout();fig.savefig(str(root/'comparison.png'),dpi=160);plt.close(fig)

# ==========================================================================
# 2. Automatic direction detection, gating and recovery experiments
# ==========================================================================

CASES={
    'pillars_0':dict(heading=0.,pillars=True,distance=8.,duration=20.,length=80.,pillar_start=-1e9),
    'turn_mixed_45':dict(heading=45.,pillars=True,distance=32.,duration=40.,length=120.,pillar_start=18.),
    'smooth_0':dict(heading=0.,pillars=False,distance=8.,duration=20.,length=80.),
    'smooth_90':dict(heading=90.,pillars=False,distance=8.,duration=20.,length=80.),
    'mixed_45':dict(heading=45.,pillars=True,distance=32.,duration=40.,length=120.),
}


def load(folder,name):
    return np.atleast_1d(np.genfromtxt(str(folder/name),names=True,delimiter=','))

def evaluate_auto(root,settings,evidence,results):
    auto=root/'automatic';audit=load(auto,'update_audit.csv');gt=load(auto,'ground_truth.csv')
    summary=results['automatic']['summary'];start=json.loads((root/'metadata.json').read_text())['/experiment/probe_start']
    angle=np.deg2rad(settings['heading']);axis=np.array([np.cos(angle),np.sin(angle),0.]);side=np.array([-np.sin(angle),np.cos(angle),0.])
    xyz=np.column_stack([np.interp(audit['stamp'],gt['stamp'],gt[k]) for k in ('x','y','z')]);position=xyz.dot(axis)
    early=(position>=.2)&(position<=min(8.,settings['distance']*.8))
    late=position>=settings['distance']*.85
    direction=np.column_stack([audit['scan_weak_world_'+str(i)] for i in range(3)])
    # Serialized diagnostic vectors have six decimal places; renormalize for angles.
    direction/=np.maximum(np.linalg.norm(direction,axis=1)[:,None],1e-12)
    alignment=np.abs(direction.dot(axis))
    gains=np.column_stack([audit['scan_gain_'+str(i)] for i in range(3)])
    raw=np.stack([audit['raw_information_'+str(i)+'_'+str(j)] for i in range(3) for j in range(3)],axis=1).reshape(-1,3,3)
    effective=np.stack([audit['effective_information_'+str(i)+'_'+str(j)] for i in range(3) for j in range(3)],axis=1).reshape(-1,3,3)
    project=lambda matrix,v:np.einsum('i,nij,j->n',v,matrix,v)
    weakest_effective=np.einsum('ni,nij,nj->n',direction,effective,direction)
    weakest_raw=np.einsum('ni,nij,nj->n',direction,raw,direction)
    same=results['baseline']['summary']['input_sha256']==summary['input_sha256']
    checks=dict(identical_sensor_streams=same,automatic_mode_enabled=bool(np.all(audit['automatic_gate_enabled']==1.)),
        known_axis_ablation_disabled=bool(np.all(audit['axial_lidar_jacobian_suppressed']==0.)),
        enough_early_samples=int(early.sum())>=10,
        early_direction_alignment=float(np.median(alignment[early]))>.98,
        early_direction_suppressed=float(np.median(gains[early,0]))<.01,
        supported_geometry_valid=bool(np.all(audit['scan_geometry_valid']==1.)),
        transverse_constraints_preserved=float(np.median(project(effective,side)[early]/np.maximum(project(raw,side)[early],1e-9)))>.95,
        weak_direction_information_removed=float(np.median(np.abs(weakest_effective[early])))<max(1e-5,.01*float(np.median(np.abs(weakest_raw[early])))),
        supported_matching_planes_enabled=bool(np.all(audit['supported_matching_planes']==1.)),
        gain_guard_enabled=bool(np.all(audit['directional_gain_guard']==1.)),
        posterior_covariance_psd=bool(np.min(audit['covariance_min_eigenvalue'])>=-1e-7),
        all_updates_have_supported_matches=bool(np.all(audit['matched_points']>0)),
        finite_filter_states=all(bool(np.all(np.isfinite(audit[k]))) for k in audit.dtype.names),
        adaptive_rmse_under_20cm=summary['position_rmse_m']<.2,
        adaptive_rmse_improves_over_baseline=summary['position_rmse_m']*5<results['baseline']['summary']['position_rmse_m'])
    for name,case in results.items():
        s=case['summary']
        checks[name+'_all_sensor_messages_received']=all(s['input_sha256'][key]==evidence['sha256'][topic] for key,topic in [('imu','/sim/imu'),('lidar','/sim/lidar')])
        checks[name+'_completed']=s['completed']
        checks[name+'_ends_outside_sensor_range']=s['min_distance_to_end_walls_m']>15.
    if settings['pillars']:
        checks['late_geometry_restored']=float(np.median(audit['scan_ratio'][late]))>.01
        checks['late_all_direction_gains_restored']=bool(np.all(gains[late]>.999))
        checks['late_matched_axial_information_present']=float(np.median(project(raw,axis)[late]))>.002
        checks['late_lidar_information_restored']=float(np.max(np.abs(raw[late]-effective[late])))<1e-5
    else:
        checks['no_spurious_recovery_in_smooth_corridor']=bool(np.all(gains[early|late,0]<.01))
    report=dict(settings=settings,checks=checks,passed=all(checks.values()),
        early_weak_direction_alignment_median=float(np.median(alignment[early])),
        early_geometry_ratio_median=float(np.median(audit['scan_ratio'][early])),
        late_geometry_ratio_median=float(np.median(audit['scan_ratio'][late])),
        median_detector_time_ms=float(np.median(audit['scan_geometry_ms'])),
        p95_detector_time_ms=float(np.percentile(audit['scan_geometry_ms'],95)),
        first_full_recovery_elapsed_s=None,input=evidence,
        cases={k:v['summary'] for k,v in results.items()},
        matching_change='Automatic mode fits centroid PCA planes and rejects rank-deficient/non-planar 5-point map support; baseline retains upstream plane fitter. Comparison measures the full automatic pipeline, not a gate-only ablation.',
        caveat='Ideal IMU and instantaneous scans on kinematic probe. Conditional translation geometry, not full-state observability. Rotation/covariance can still indirectly correct translation. Thresholds provisional.')
    restored=(audit['stamp']-start>5)&(gains.min(axis=1)>.999)
    if np.any(restored):report['first_full_recovery_elapsed_s']=float((audit['stamp']-start)[restored][0])
    (root/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    plot_auto(root,axis,start)
    return report

def plot_auto(root,axis,start):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,1,figsize=(10,9),sharex=True)
    for name,color in [('baseline','#d55e00'),('automatic','#0072b2')]:
        folder=root/name;data=load(folder,'update_audit.csv');truth=load(folder,'ground_truth.csv')
        xyz=np.column_stack([data['post_position_'+str(i)] for i in range(3)])
        reference=np.column_stack([np.interp(data['stamp'],truth['stamp'],truth[k]) for k in ('x','y','z')]);reference[:,2]-=1.5
        t=data['stamp']-start
        axes[0].plot(t,xyz.dot(axis),color=color,label=name)
        axes[1].plot(t,np.linalg.norm(xyz-reference,axis=1),color=color,label=name)
        if name=='automatic':
            axes[0].plot(t,reference.dot(axis),'k--',label='Reference (evaluation only)')
            axes[2].plot(t,data['scan_gain_0'],color=color,label='Weakest direction LiDAR gain')
            right=axes[2].twinx();right.semilogy(t,np.maximum(data['scan_ratio'],1e-7),color='#cc79a7',label='Scan geometry eigenvalue ratio')
            right.axhline(.003,color='gray',ls=':',lw=.8);right.axhline(.01,color='gray',ls='--',lw=.8);right.set_ylabel('Scan min/max eigenvalue ratio');right.legend(loc='upper right',fontsize=8)
    for ax in axes:ax.grid(alpha=.3);ax.legend(loc='upper left',fontsize=8)
    axes[0].set_ylabel('Along-corridor position (m)');axes[1].set_ylabel('3D position error (m)');axes[2].set_ylabel('LiDAR weak-direction gain');axes[2].set_ylim(-.05,1.1);axes[2].set_xlabel('Recorded time after initialization (s)')
    fig.suptitle(root.name+': automatic detection, directional gating and recovery')
    fig.tight_layout();fig.savefig(str(root/'comparison.png'),dpi=160);plt.close(fig)

def main_auto(argv=None):
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);parser.add_argument('--port',type=int,default=11339);parser.add_argument('--rate',type=float,default=.5)
    parser.add_argument('--guard-inertial-updates',action='store_true',help='Explicitly enable experimental inertial-coupling protection')
    parser.add_argument('--cases',nargs='+',choices=list(CASES),default=['smooth_0','smooth_90','mixed_45']);parser.add_argument('--reuse-zero',type=Path);parser.add_argument('--reuse-root',type=Path)
    args=parser.parse_args(argv)
    if not .25<=args.rate<=1.:parser.error('rate must be 0.25 through 1')
    root=Path(args.output).expanduser().resolve();root.mkdir(parents=True,exist_ok=False)
    reports={}
    for name in args.cases:
        settings=CASES[name];folder=root/name;folder.mkdir()
        print(name+': preparing one recorded dataset ...',flush=True)
        cached=(args.reuse_root.expanduser().resolve()/name) if args.reuse_root else None
        if (name=='smooth_0' and args.reuse_zero) or (cached and (cached/'smooth.bag').exists() and (cached/'metadata.json').exists()):
            source=args.reuse_zero.expanduser().resolve() if name=='smooth_0' and args.reuse_zero else cached
            (folder/'smooth.bag').symlink_to(source/'smooth.bag')
            shutil.copyfile(source/'metadata.json',folder/'metadata.json')
            metadata=json.loads((folder/'metadata.json').read_text())
        else:
            options=['heading_degrees:='+str(settings['heading']),'pillars:='+str(settings['pillars']).lower(),'distance:='+str(settings['distance']),'duration:='+str(settings['duration']),'length:='+str(settings['length']),'pillar_start:=18.0']
            metadata=record(folder,args.port,options)
        evidence=bag_evidence(folder);results={}
        for case,enabled in [('baseline',False),('automatic',True)]:
            print(name+': replay '+case,flush=True)
            results[case]=replay(folder,case,False,metadata,args.port,args.rate,adaptive=enabled,run_analysis=False,guard=args.guard_inertial_updates)
            imu=load(folder/case,'imu.csv');integrated=integrate_imu(imu)
            np.savetxt(str(folder/case/'imu_integrated.csv'),integrated,delimiter=',',header='stamp,x,y,z,vx,vy,vz,yaw',comments='')
        reports[name]=evaluate_auto(folder,settings,evidence,results)
        print(name+': '+json.dumps({k:reports[name][k] for k in ('passed','early_weak_direction_alignment_median','first_full_recovery_elapsed_s')}),flush=True)
        (root/'summary.json').write_text(json.dumps(reports,indent=2)+'\n')
        if not reports[name]['passed']:raise SystemExit('Case failed; inspect '+str(folder/'comparison.json'))
    if not all(r['passed'] for r in reports.values()):raise SystemExit('Some acceptance checks failed; inspect comparison.json')
    print('All automatic geometry and localization checks passed: '+str(root),flush=True)

# ==========================================================================
# 3. Shared live runs, geometry comparison and IMU/update audit
# ==========================================================================


def run_case(root,name,pillars,port):
    folder=root/name;folder.mkdir(parents=True,exist_ok=False)
    session=Session(folder,port)
    try:
        session.start_master()
        session.launch('launch',['roslaunch','lidar_nav_sim','corridor_probe.launch',
            'rviz:=false','pillars:='+str(pillars).lower(),'yaw_mode:=none',
            'debug_log_dir:='+str(folder)])
        collector=session.collector();collector.wait(timeout=90)
        if collector.returncode:raise RuntimeError('Collector failed: '+str(folder))
    finally:session.close()
    return json.loads((folder/'summary.json').read_text())

def plot_geometry(root):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,1,figsize=(9,8),sharex=True)
    for name,color in [('smooth','#d55e00'),('pillars','#0072b2')]:
        data=np.genfromtxt(str(root/name/'geometry.csv'),delimiter=',',names=True)
        t=data['elapsed_s']; mask=(t>=0)&(t<=26)
        axes[0].semilogy(t[mask],np.maximum(data['translation_ratio'][mask],1e-12),label=name,color=color)
        axes[1].plot(t[mask],data['axis_information_0'][mask],label=name,color=color)
        raw=np.genfromtxt(str(root/name/'lio_geometry.csv'),delimiter=',',names=True)
        axes[2].plot(raw['elapsed_s'],raw['translation_ratio'],label=name,color=color)
    axes[0].set_ylabel('min / max eigenvalue\n(mean normal outer product)')
    axes[1].set_ylabel('Axial information Gxx'); axes[2].set_ylabel('FAST-LIO matcher ratio\n(diagnostic; not acceptance)'); axes[2].set_xlabel('Time after LIO initialization (s)')
    for ax in axes:
        ax.axvspan(4,22,color='gray',alpha=.1,label='evaluation interval' if ax is axes[0] else None)
        ax.grid(alpha=.3); ax.legend(loc='best')
    fig.suptitle('Identical corridor and trajectory; columns are the only scene change')
    fig.tight_layout(); fig.savefig(str(root/'geometry_comparison.png'),dpi=180); plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(9,6),sharex=True)
    for name,color in [('smooth','#d55e00'),('pillars','#0072b2')]:
        g=np.genfromtxt(str(root/name/'geometry.csv'),delimiter=',',names=True)
        start=g['stamp'][0]-g['elapsed_s'][0]
        gt=np.genfromtxt(str(root/name/'ground_truth.csv'),delimiter=',',names=True)
        lio=np.genfromtxt(str(root/name/'lio.csv'),delimiter=',',names=True)
        mask=(lio['stamp']>=gt['stamp'][0])&(lio['stamp']<=gt['stamp'][-1]); lio=lio[mask]
        truth=np.column_stack([np.interp(lio['stamp'],gt['stamp'],gt[k]) for k in ['x','y','z']]); truth[:,2]-=1.5
        est=np.column_stack([lio[k] for k in ['x','y','z']]); t=lio['stamp']-start
        axes[0].plot(t,lio['x'],color=color,label=name+' LIO')
        if name=='smooth': axes[0].plot(gt['stamp']-start,gt['x'],'--',color='black',label='reference motion (both cases)')
        axes[1].plot(t,np.linalg.norm(est-truth,axis=1),color=color,label=name)
    for ax in axes:
        ax.set_xlim(0,26); ax.axvspan(4,22,color='gray',alpha=.1); ax.grid(alpha=.3); ax.legend(loc='best')
    axes[0].set_ylabel('Position along corridor (m)'); axes[1].set_ylabel('Time-aligned position error (m)'); axes[1].set_xlabel('Time after LIO initialization (s)')
    fig.suptitle('FAST-LIO on the same 8 m kinematic sensor trajectory (ideal IMU)')
    fig.tight_layout(); fig.savefig(str(root/'localization_comparison.png'),dpi=180); plt.close(fig)

def main_geometry(argv=None):
    parser=argparse.ArgumentParser(); parser.add_argument('--output',required=True); parser.add_argument('--port',type=int,default=11331)
    args=parser.parse_args(argv); root=Path(args.output).resolve(); root.mkdir(parents=True,exist_ok=True)
    if any((root/name/'summary.json').exists() for name in ('smooth','pillars')):
        raise SystemExit('Choose a new output directory to preserve prior results')
    print('Running smooth corridor ...',flush=True); smooth=run_case(root,'smooth',False,args.port)
    print('Running corridor with columns ...',flush=True); rich=run_case(root,'pillars',True,args.port)
    s=smooth['translation_ratio_median']; r=rich['translation_ratio_median']
    # Paired experiment acceptance, not universal LIO thresholds.
    checks=dict(both_completed=smooth['completed'] and rich['completed'],
        enough_samples=min(smooth['evaluation_frames'],rich['evaluation_frames'])>=25,
        smooth_weak_axis_is_longitudinal=smooth['weak_axis_alignment_x_median']>.95,
        smooth_ratio_small=s<.005,
        columns_restore_axial_information=rich['axis_information_0_median']>10*max(smooth['axis_information_0_median'],1e-12),
        eigenvalue_ratio_improves=r>10*max(s,1e-12),
        ends_outside_sensor_range=min(smooth['min_distance_to_end_walls_m'],rich['min_distance_to_end_walls_m'])>15)
    summary=dict(success=all(checks.values()),checks=checks,smooth=smooth,pillars=rich,
        caveat='Scan geometry validation only. FAST-LIO matcher-normal metrics are logged separately and may be optimistic in degenerate scenes. Not a closed-loop navigation or safety result.')
    (root/'comparison.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n'); plot_geometry(root)
    print(json.dumps(summary,indent=2,allow_nan=False),flush=True)
    sys.exit(0 if summary['success'] else 1)


def main_audit(argv=None):
    parser=argparse.ArgumentParser(description='Independent IMU vs filter prediction/posterior')
    parser.add_argument('--output',required=True);parser.add_argument('--port',type=int,default=11335)
    args=parser.parse_args(argv);root=Path(args.output).expanduser().resolve();root.mkdir(parents=True,exist_ok=False)
    for name,pillars in [('smooth',False),('pillars',True)]:
        run_case(root,name,pillars,args.port);analyze(root/name)


# ==========================================================================
# 4. Paired inertial-coupling ablation and noisy, biased IMU replay
# ==========================================================================

def augment_imu_bag(source,root,profile,seed,settings):
    """Keep every LiDAR/GT/timestamp unchanged; alter only IMU measurements."""
    import copy,csv
    from corridor_sim import ImuErrorModel
    metadata=json.loads((source/'metadata.json').read_text())
    metadata['/experiment/trajectory']=dict(distance=settings['distance'],duration=settings['duration'],dwell=3.,heading_degrees=settings['heading'])
    if profile=='ideal':
        (root/'smooth.bag').symlink_to((source/'smooth.bag').resolve())
        metadata['/experiment/imu_model']=dict(profile='ideal_reused',seed=int(seed))
    else:
        model=ImuErrorModel(profile,seed);last=None
        metadata['/experiment/imu_model']=model.settings
        with rosbag.Bag(str(source/'smooth.bag')) as original,rosbag.Bag(str(root/'smooth.bag'),'w',compression=rosbag.Compression.LZ4) as output,(root/'imu_truth.csv').open('w') as truth:
            writer=csv.writer(truth);writer.writerow(['stamp','acc_bias_x','acc_bias_y','acc_bias_z','gyro_bias_x','gyro_bias_y','gyro_bias_z'])
            for topic,msg,stamp in original.read_messages():
                if topic=='/sim/imu':
                    msg=copy.deepcopy(msg);now=msg.header.stamp.to_sec();dt=.005 if last is None else now-last;last=now
                    f,w=model.measure([msg.linear_acceleration.x,msg.linear_acceleration.y,msg.linear_acceleration.z],[msg.angular_velocity.x,msg.angular_velocity.y,msg.angular_velocity.z],dt)
                    msg.linear_acceleration.x,msg.linear_acceleration.y,msg.linear_acceleration.z=f
                    msg.angular_velocity.x,msg.angular_velocity.y,msg.angular_velocity.z=w
                    msg.orientation.x=msg.orientation.y=msg.orientation.z=0.;msg.orientation.w=1.;msg.orientation_covariance=[-1.]+[0.]*8
                    msg.linear_acceleration_covariance=(np.eye(3)*model.settings['acc_sigma']**2).ravel().tolist()
                    msg.angular_velocity_covariance=(np.eye(3)*model.settings['gyro_sigma']**2).ravel().tolist()
                    writer.writerow([now,*model.acc_bias,*model.gyro_bias])
                output.write(topic,msg,stamp)
    (root/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    return metadata


def inertial_metrics(folder,metadata):
    from scipy.spatial.transform import Rotation
    a=load(folder,'update_audit.csv');summary=json.loads((folder/'summary.json').read_text())
    settings=metadata['/experiment/trajectory'];axis=np.array([np.cos(np.deg2rad(settings['heading_degrees'])),np.sin(np.deg2rad(settings['heading_degrees'])),0.])
    t=a['stamp']-metadata['/experiment/probe_start'];u=np.clip((t-3.)/settings['duration'],0.,1.)
    position=settings['distance']*(10*u**3-15*u**4+6*u**5)
    speed=settings['distance']/settings['duration']*(30*u**2-60*u**3+30*u**4)
    vector=lambda p:np.column_stack([a[p+str(i)] for i in range(3)])
    epos=vector('post_position_')@axis-position;evel=vector('post_velocity_')@axis-speed
    post_rot=Rotation.from_euler('xyz',vector('post_euler_')/57.3).as_matrix()
    pre_rot=Rotation.from_euler('xyz',vector('pre_euler_')/57.3).as_matrix()
    metrics=dict(position_rmse_m=summary.get('position_rmse_m'),endpoint_error_m=summary.get('endpoint_error_m'),
        endpoint_parallel_error_m=float(epos[-1]),velocity_rmse_m_s=float(np.sqrt(np.mean(evel**2))),endpoint_parallel_velocity_error_m_s=float(evel[-1]),
        final_tilt_gravity_parallel_m_s2=float((post_rot[-1]@np.array([0.,0.,9.81]))@axis),
        final_gyro_bias_rad_s=vector('post_gyro_bias_')[-1].tolist(),completed=summary['completed'],counts=summary['counts'],input_sha256=summary['input_sha256'],
        finite_states=all(bool(np.all(np.isfinite(a[k]))) for k in a.dtype.names),guard_mode=int(np.max(a['inertial_coupling_guard'])),first_full_recovery_s=None)
    if 'scan_gain_0' in a.dtype.names:
        gains=np.column_stack([a['scan_gain_'+str(i)] for i in range(3)])
        frozen=(gains.min(axis=1)<.001);restored=(t>5.)&(gains.min(axis=1)>.999)
        if np.any(restored):metrics['first_full_recovery_s']=float(t[restored][0])
        metrics['covariance_min_eigenvalue']=float(a['covariance_min_eigenvalue'].min())
        weak=vector('scan_weak_world_');gravity=vector('pre_gravity_')
        q=np.einsum('nji,nj->ni',pre_rot,np.cross(gravity,weak));q/=np.maximum(np.linalg.norm(q,axis=1)[:,None],1e-12)
        change=vector('post_gyro_bias_')-vector('pre_gyro_bias_')
        metrics['frozen_sensitive_gyro_update_max_rad_s']=float(np.max(np.abs(np.sum(q[frozen]*change[frozen],axis=1)))) if frozen.any() else None
        metrics['frozen_parallel_velocity_update_max_m_s']=float(np.max(np.abs((vector('post_velocity_')[frozen]-vector('pre_velocity_')[frozen])@axis))) if frozen.any() else None
        if 'pre_net_acc_0' in a.dtype.names:
            difference=vector('post_net_acc_')-vector('pre_net_acc_')
            metrics['frozen_weak_acceleration_update_max_m_s2']=float(np.max(abs(np.sum(weak[frozen]*difference[frozen],axis=1)))) if frozen.any() else None
    truth_file=folder.parent/'imu_truth.csv'
    if truth_file.exists():
        truth=load(folder.parent,'imu_truth.csv');gb=np.column_stack([np.interp(a['stamp'],truth['stamp'],truth['gyro_bias_'+k]) for k in ('x','y','z')])
        error=np.linalg.norm(vector('post_gyro_bias_')-gb,axis=1)
        metrics['gyro_bias_error_rms_rad_s']=float(np.sqrt(np.mean(error**2)));metrics['gyro_bias_error_final_rad_s']=float(error[-1])
        initial=vector('pre_gyro_bias_')[0]-gb[0]
        metrics['gyro_bias_error_initial_rad_s']=float(np.linalg.norm(initial))
        metrics['gyro_bias_initial_error_xyz_rad_s']=initial.tolist()
    return metrics


def run_inertial_case(job):
    root=Path(job['root']);root.mkdir(parents=True,exist_ok=False)
    source=Path(job['reuse_root'])/job['case'];settings=CASES[job['case']]
    metadata=augment_imu_bag(source,root,job['profile'],job['seed'],settings)
    evidence=bag_evidence(root);results={}
    for variant in job['variants']:
        print(job['label']+': replay '+variant,flush=True)
        replay(root,variant,False,metadata,job['port'],job['rate'],adaptive=variant!='baseline',run_analysis=False,guard=variant in ('guarded','gyro_only','acceleration_only','freeze_gyro','reset_only','consistent_reset','coupled'),guard_mode={'gyro_only':1,'acceleration_only':3,'freeze_gyro':4,'reset_only':6,'consistent_reset':6,'coupled':5}.get(variant,2),imu_init_seconds=job.get('imu_init_seconds',0.),trace_matches=job.get('trace_matches',False),consistent_planes=variant in ('consistent','consistent_reset','coupled'))
        trace=root/variant/'match_trace.csv'
        if trace.exists():
            import gzip
            with trace.open('rb') as f,gzip.open(str(trace)+'.gz','wb',compresslevel=1) as g:shutil.copyfileobj(f,g)
            trace.unlink() # Lossless compression of new diagnostic output only.
        results[variant]=inertial_metrics(root/variant,metadata)
        print(job['label']+' '+variant+': '+json.dumps({k:results[variant][k] for k in ['position_rmse_m','endpoint_error_m','endpoint_parallel_velocity_error_m_s']}),flush=True)
    checks={}
    for variant,metrics in results.items():
        checks[variant+'_completed']=metrics['completed'];checks[variant+'_finite']=metrics['finite_states']
        checks[variant+'_correct_guard_mode']=metrics['guard_mode']==({'guarded':2,'gyro_only':1,'acceleration_only':3,'freeze_gyro':4,'reset_only':6,'consistent_reset':6,'coupled':5}.get(variant,0))
        checks[variant+'_all_inputs']=all(metrics['input_sha256'][k]==evidence['sha256'][topic] for k,topic in [('imu','/sim/imu'),('lidar','/sim/lidar')])
        checks[variant+'_input_counts']=metrics['counts']['imu']==evidence['counts']['/sim/imu'] and metrics['counts']['scans']==evidence['counts']['/sim/lidar']
        if variant!='baseline':checks[variant+'_covariance_psd']=metrics['covariance_min_eigenvalue']>=-1e-7
    if 'guarded' in results:
        m=results['guarded'];x=m.get('frozen_sensitive_gyro_update_max_rad_s')
        checks['guarded_sensitive_update_blocked']=x is not None and x<2e-6 # six-decimal audit serialization
        checks['guarded_recovers' if settings['pillars'] else 'guarded_no_false_recovery']=(m['first_full_recovery_s'] is not None)==settings['pillars']
    # Accuracy is reported separately from plumbing/finite/covariance checks.
    # Do not relabel a noisy run successful by assuming the ideal 20 cm threshold.
    report=dict(job=job,imu_model=metadata['/experiment/imu_model'],input=evidence,cases=results,checks=checks,checks_passed=all(checks.values()))
    if 'previous' in results and 'guarded' in results:
        report['guarded_rmse_improves']=results['guarded']['position_rmse_m']<results['previous']['position_rmse_m']
        report['guarded_endpoint_improves']=results['guarded']['endpoint_error_m']<results['previous']['endpoint_error_m']
    (root/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    return job['label'],report


def plot_inertial(root,reports):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels=list(reports);fig,axes=plt.subplots(2,1,figsize=(max(11,len(labels)*.7),8),sharex=True)
    variants=list(next(iter(reports.values()))['cases']);x=np.arange(len(labels));width=.8/len(variants)
    for i,variant in enumerate(variants):
        for ax,metric in zip(axes,['position_rmse_m','endpoint_error_m']):
            ax.bar(x+(i-(len(variants)-1)/2)*width,[reports[k]['cases'][variant][metric] for k in labels],width,label=variant)
    axes[0].set_ylabel('Position RMSE (m)');axes[1].set_ylabel('Endpoint error (m)')
    axes[1].set_xticks(x);axes[1].set_xticklabels(labels,rotation=55,ha='right',fontsize=8)
    for ax in axes:ax.grid(axis='y',alpha=.3);ax.legend()
    fig.suptitle('Same recorded inputs: previous automatic vs directional gyro-bias guard');fig.tight_layout();fig.savefig(root/'comparison.png',dpi=160);plt.close(fig)


def snapshot_inertial_sources(root,args):
    import tarfile
    workspace=Path(__file__).resolve().parents[3]
    paths=['src/FAST_LIO/include/degeneracy','src/FAST_LIO/src/laserMapping.cpp',
           'src/FAST_LIO/src/IMU_Processing.hpp','src/FAST_LIO/include/use-ikfom.hpp',
           'src/FAST_LIO/include/IKFoM_toolkit/esekfom/esekfom.hpp','src/FAST_LIO/include/IKFoM_toolkit/mtk/types/S2.hpp','src/FAST_LIO/tests',
           'src/lidar_nav_sim','nav.sh','README.txt']
    hashes={}
    with tarfile.open(root/'source_snapshot.tar.gz','w:gz') as archive:
        for name in paths:
            path=workspace/name
            archive.add(path,arcname=name,filter=lambda info:None if '__pycache__' in info.name else info)
            files=list(path.rglob('*')) if path.is_dir() else [path]
            for file in files:
                if file.is_file() and not file.is_symlink() and '__pycache__' not in str(file):
                    hashes[str(file.relative_to(workspace))]=hashlib.sha256(file.read_bytes()).hexdigest()
    binary=workspace/'devel/lib/fast_lio/fastlio_mapping'
    evidence=dict(arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),source_sha256=hashes,
        imu_bias_truth='Evaluation only; no state reset or bias subtraction in estimator',
        stationary_initialization='Both variants share --imu-init-seconds; initialization assumes stationary startup')
    (root/'provenance.json').write_text(json.dumps(evidence,indent=2)+'\n')


def main_inertial(argv=None):
    import concurrent.futures,multiprocessing
    # catkin executes scripts in a separate context, so workers must be
    # importable by module name rather than pickled from that __main__.
    from experiments import run_inertial_case as worker
    from corridor_sim import IMU_PROFILES
    p=argparse.ArgumentParser(description='Validate the gyro-bias update path, then retest unknown biased/noisy IMU streams')
    p.add_argument('--output',required=True,type=Path);p.add_argument('--reuse-root',type=Path,default=Path(__file__).resolve().parents[3]/'runs/auto_degeneracy_004')
    p.add_argument('--profiles',nargs='+',choices=list(IMU_PROFILES),default=['ideal','noisy_bias']);p.add_argument('--seeds',nargs='+',type=int,default=[7,11,23]);p.add_argument('--cases',nargs='+',choices=list(CASES),default=['smooth_0','smooth_90','mixed_45'])
    p.add_argument('--variants',nargs='+',choices=['baseline','previous','gyro_only','guarded','acceleration_only','freeze_gyro','consistent','reset_only','consistent_reset','coupled'],default=['previous','guarded'])
    p.add_argument('--imu-init-seconds',type=float,default=0.,help='Shared stationary initialization duration; 0 retains historical initialization')
    p.add_argument('--jobs',type=int,default=1);p.add_argument('--port',type=int,default=11347);p.add_argument('--rate',type=float,default=1.)
    args=p.parse_args(argv)
    if not 1<=args.jobs<=3 or not .25<=args.rate<=1. or not np.isfinite(args.imu_init_seconds) or args.imu_init_seconds<0.:p.error('jobs must be 1..3; rate .25..1; init seconds nonnegative')
    root=args.output.expanduser().resolve();root.mkdir(parents=True,exist_ok=False)
    snapshot_inertial_sources(root,args)
    jobs=[]
    for profile in dict.fromkeys(args.profiles):
        for seed in args.seeds[:1] if profile=='ideal' else args.seeds:
            for case in dict.fromkeys(args.cases):
                label=profile+'/'+str(seed)+'/'+case
                jobs.append(dict(label=label,root=str(root/label),reuse_root=str(args.reuse_root.expanduser().resolve()),profile=profile,seed=seed,case=case,variants=list(dict.fromkeys(args.variants)),rate=args.rate,imu_init_seconds=args.imu_init_seconds))
    # Batches keep each worker on its own port; ROS sessions are separate OS
    # processes, with no shared /clock or parameters. signal handlers stay local.
    reports={}
    for first in range(0,len(jobs),args.jobs):
        batch=jobs[first:first+args.jobs]
        for i,j in enumerate(batch):j['port']=args.port+i
        if args.jobs==1:done=[run_inertial_case(batch[0])]
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=args.jobs,mp_context=multiprocessing.get_context('fork')) as executor:
                done=[future.result() for future in concurrent.futures.as_completed([executor.submit(worker,j) for j in batch])]
        for label,report in done:reports[label]=report
        (root/'summary.json').write_text(json.dumps(reports,indent=2)+'\n')
    plot_inertial(root,reports)
    if not all(r['checks_passed'] for r in reports.values()):raise SystemExit('Validation failed; inspect comparison.json')
    paired=[r for r in reports.values() if 'guarded_rmse_improves' in r]
    print('Numeric/input/recovery checks passed. Paired RMSE improvements: %d/%d; endpoint improvements: %d/%d. Full measurements: %s'%(sum(r['guarded_rmse_improves'] for r in paired),len(paired),sum(r['guarded_endpoint_improves'] for r in paired),len(paired),root),flush=True)


def main(argv=None):
    argv=list(sys.argv[1:] if argv is None else argv)
    aliases={'run_auto_degeneracy.py':'auto','run_axial_ablation.py':'axial',
             'run_corridor_comparison.py':'geometry','run_update_audit.py':'imu-audit'}
    command=aliases.get(Path(sys.argv[0]).name) or (argv.pop(0) if argv else 'help')
    commands={'auto':main_auto,'axial':main_axial,'geometry':main_geometry,'imu-audit':main_audit,'inertial':main_inertial}
    if command in commands:return commands[command](argv)
    if command in ('help','-h','--help'):print(__doc__);return
    raise SystemExit('Unknown experiment command: '+command)


if __name__=='__main__':main()
