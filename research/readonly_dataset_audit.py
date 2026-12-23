#!/usr/bin/env python3
"""Read sealed records only. No ROS nodes, model inference or source mutation."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import time
import numpy as np
from scipy.spatial.transform import Rotation

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS))
from data_collection.common import read, write, file_hash
from data_collection.processes import same_process
from data_collection.runner import accepted
from learning_compensation.data.ros_messages import imu_row, odom_row, audit_values, state_row
from learning_compensation.data.features import build_window, FEATURE_NAMES


def rmse(x):
    return float(np.sqrt(np.mean(np.sum(np.asarray(x)**2, axis=-1))))


def intervals(t, mask):
    ii = np.flatnonzero(mask)
    if not len(ii):
        return []
    return [[float(t[g[0]]), float(t[g[-1]])] for g in
            np.split(ii, np.flatnonzero(np.diff(ii) > 1) + 1)]


def csv_save(path, columns):
    with path.open('w') as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(zip(*columns.values()))


def health(root):
    a, c = read(root/'active_runner.json'), read(root/'current.json')
    run = root/'runs'/c['run_id']/('attempt_%03d' % c['attempt'])
    log = root/'formal_console.log'
    st = log.stat()
    with log.open('rb') as f:
        f.seek(max(0, st.st_size-8000))
        tail = f.read().decode(errors='replace')
    return dict(captured_epoch=time.time(), active=a, alive=same_process(a), current=c,
                progress=read(root/'progress.json'), log_age_s=time.time()-st.st_mtime,
                log_tail=tail, free_gib=shutil.disk_usage(root).free/2**30,
                active_bags=[dict(name=p.name,bytes=p.stat().st_size) for p in run.glob('*.bag.active')])


def extract(directory):
    import rosbag
    m=read(directory/'manifest.json'); topics=m['config']['topics']
    seq=defaultdict(list); statuses=[]
    with rosbag.Bag(str(directory/'sensors.bag'),'r') as bag:
        reverse={topics[k]:k for k in ('imu','odom','audit','truth')}
        for topic,msg,_ in bag.read_messages(topics=list(reverse)+['/collection/status']):
            if topic=='/collection/status':
                statuses.append(json.loads(msg.data));continue
            key=reverse[topic]
            value=audit_values(msg) if key=='audit' else imu_row(msg) if key=='imu' else odom_row(msg)
            seq[key].append((msg.header.stamp.to_nsec(),value))
    origin=seq['imu'][0][0]
    tt=lambda x:np.array([(t-origin)*1e-9 for t,_ in x])
    audits=dict(seq['audit']); odom=dict(seq['odom']); stamps=sorted(set(audits)&set(odom))
    t=np.array([(v-origin)*1e-9 for v in stamps]); a=[audits[s] for s in stamps]
    s=np.array([state_row(odom[v],audits[v]) for v in stamps])
    truth=np.array([v for _,v in seq['truth']]); truth_t=tt(seq['truth'])
    trans=m['config']['truth_to_estimate']; rot=Rotation.from_quat(trans['rotation_xyzw'])
    truth[:,:3]=rot.apply(truth[:,:3])+trans['translation_m']; truth[:,7:10]=rot.apply(truth[:,7:10])
    truth[:,3:7]=(rot*Rotation.from_quat(truth[:,3:7])).as_quat()
    ref=np.stack([np.interp(t,truth_t,truth[:,j]) for j in range(10)],axis=1)
    start=next(v['motion_start_stamp_ns'] for v in statuses if v.get('motion_start_stamp_ns') is not None)
    return dict(manifest=m,t=t,state=s,audits=a,truth=ref,imu=np.array([v for _,v in seq['imu']]),
                imu_t=tt(seq['imu']),truth_all=truth,truth_t=truth_t,
                motion_t=t-(start-origin)*1e-9,statuses=statuses)


def trajectory(directory,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d=extract(directory); run=read(directory/'spec.json')['run']; name=run['run_id']
    t,s,ref,a=d['t'],d['state'],d['truth'],d['audits']
    axis=np.array([math.cos(math.radians(run['motion']['heading_degrees'])),math.sin(math.radians(run['motion']['heading_degrees'])),0.])
    field=lambda prefix,key:np.array([[v[prefix+key+'_'+str(j)] for j in range(3)] for v in a])
    pre_v,pre_p=field('pre_','velocity'),field('pre_','position')
    pre_bg,post_bg=field('pre_','gyro_bias'),field('post_','gyro_bias')
    pre_a,post_a=field('pre_','net_acc'),field('post_','net_acc')
    p_error,v_error=s[:,:3]-ref[:,:3],s[:,7:10]-ref[:,7:10]
    rotation=Rotation.from_quat(s[:,3:7]); angle=(Rotation.from_quat(ref[:,3:7]).inv()*rotation).magnitude()*180/np.pi
    gains=np.array([[v['scan_gain_'+str(j)] for j in range(3)] for v in a])
    weak=np.array([[v['scan_weak_world_'+str(j)] for j in range(3)] for v in a])
    phase=np.array(['invalid' if v['scan_geometry_valid']<.5 else 'recovering' if np.any((g>1e-6)&(g<1-1e-6)) else 'degraded' if min(g)<.99 else 'normal' for v,g in zip(a,gains)])
    axis_angle=np.degrees(np.arccos(np.clip(np.abs(weak@axis),0,1)))
    dp=s[:,:3]-pre_p; dv=s[:,7:10]-pre_v
    motion=run['motion']; mt=d['motion_t']; dwell=motion['dwell_s']; stop=dwell+motion['duration_s']
    bounds=np.cumsum([dwell]+[v['duration_s'] for v in motion['segments']])
    stages={}
    for index,segment in enumerate(motion['segments']):
        mask=(mt>=bounds[index])&(mt<bounds[index+1])
        if mask.any():
            stages['motion_segment_%d'%index]=dict(interval_motion_s=[float(bounds[index]),float(bounds[index+1])],v0=segment['v0_mps'],v1=segment['v1_mps'],position_rmse_m=rmse(p_error[mask]),end_axial_error_m=float(p_error[mask][-1]@axis))
    for label,mask in [('initial_dwell',mt<dwell),('post_dwell',mt>=stop)]+[(v,phase==v) for v in ('normal','degraded','recovering')]:
        if mask.any():stages[label]=dict(frames=int(mask.sum()),interval_motion_s=[float(mt[mask][0]),float(mt[mask][-1])],position_rmse_m=rmse(p_error[mask]),velocity_rmse_mps=rmse(v_error[mask]),end_axial_error_m=float(p_error[mask][-1]@axis))
    imu=d['imu']; it=d['imu_t']; truth_all=d['truth_all']; truth_t=d['truth_t']
    ideal=run['noise']['profile']=='ideal'
    imu_integral={}
    if ideal:
        # These ideal selected trajectories have zero gyro throughout; integrate
        # with identity initial attitude, not supplied truth attitude.
        assert np.max(np.abs(imu[:,:3])) == 0.
        world_acc=imu[:,3:6]+[0,0,-9.81]
        dt=np.diff(it); v=np.zeros_like(world_acc); p=np.zeros_like(world_acc)
        # The prescribed startup is at rest at the local origin; do not seed
        # the independent inertial integral with reference state values.
        v[1:]=v[0]+np.cumsum(.5*(world_acc[1:]+world_acc[:-1])*dt[:,None],axis=0)
        p[1:]=p[0]+np.cumsum(.5*(v[1:]+v[:-1])*dt[:,None],axis=0)
        truth_imu=np.stack([np.interp(it,truth_t,truth_all[:,j]) for j in range(3)],axis=1)
        imu_integral=dict(endpoint_position_error_m=float(np.linalg.norm(p[-1]-truth_imu[-1])),position_rmse_m=rmse(p-truth_imu),max_abs_raw_gyro_rad_s=float(abs(imu[:,:3]).max()))
    prop_v=(pre_v[1:]-s[:-1,7:10])-np.diff(ref[:,7:10],axis=0)
    prop_p=(pre_p[1:]-s[:-1,:3])-np.diff(ref[:,:3],axis=0)
    changed_bg=np.linalg.norm(post_bg-pre_bg,axis=1)
    grav_leak=(rotation.apply(np.tile([0,0,9.81],(len(t),1)))+s[:,16:19])@axis
    phase_changes=int(np.count_nonzero(phase[1:]!=phase[:-1]))
    first_bg=int(np.argmax(changed_bg>1e-10)) if (changed_bg>1e-10).any() else None
    max_step=np.degrees(np.arccos(np.clip(np.abs(np.sum(weak[1:]*weak[:-1],axis=1)),0,1)))
    report=dict(run_id=name,noise=run['noise'],scene=run['scene'],motion=motion,
                position_rmse_m=rmse(p_error),endpoint_error_m=float(np.linalg.norm(p_error[-1])),axial_position_rmse_m=float(np.sqrt(np.mean((p_error@axis)**2))),velocity_rmse_mps=rmse(v_error),
                endpoint_axial_error_m=float(p_error[-1]@axis),endpoint_axial_velocity_error_mps=float(v_error[-1]@axis),
                stages=stages,geometry_phase_changes=phase_changes,geometry_counts=dict(Counter(phase)),
                weak_axis_error_deg_max=float(axis_angle[phase=='degraded'].max()) if np.any(phase=='degraded') else None,
                weak_axis_step_deg_max=float(max_step.max()),
                initial_position_error_m=float(np.linalg.norm(p_error[0])),initial_velocity_error_mps=float(np.linalg.norm(v_error[0])),
                final_gyro_bias=post_bg[-1].tolist(),max_gyro_bias_norm=float(np.linalg.norm(post_bg,axis=1).max()),
                max_attitude_error_deg=float(angle.max()),max_gravity_axis_acc_mps2=float(abs(grav_leak).max()),
                first_nonzero_bg_update_motion_s=float(mt[first_bg]) if first_bg is not None else None,
                max_bg_update_norm_rad_s=float(changed_bg.max()),
                sum_bg_measurement_updates=(post_bg-pre_bg).sum(axis=0).tolist(),
                max_net_acc_update_axis_mps2=float(abs((post_a-pre_a)@axis).max()),
                max_direct_velocity_update_detected_weak_mps=float(abs(np.sum(dv*weak,axis=1)).max()),
                final_velocity_error_budget=dict(initial=float(v_error[0]@axis),propagation_error=float(prop_v.sum(axis=0)@axis),measurement_update=float(dv[1:].sum(axis=0)@axis)),
                final_position_error_budget=dict(initial=float(p_error[0]@axis),propagation_error=float(prop_p.sum(axis=0)@axis),measurement_update=float(dp[1:].sum(axis=0)@axis)),
                ideal_imu_independent_integration=imu_integral,
                covariance_min_eigenvalue=float(min(v['covariance_min_eigenvalue'] for v in a)),
                covariance_max_symmetry_error=float(max(v['covariance_symmetry_error'] for v in a)),
                actual_inertial_guard_modes=sorted(set(v['inertial_coupling_guard'] for v in a)),
                matching_guard_frames=sum(v['matching_guard_active']>.5 for v in a),
                scan_ratio_range=[float(min(v['scan_ratio'] for v in a)),float(max(v['scan_ratio'] for v in a))],
                mean_match_residual_m=float(np.mean([v['match_residual_mean'] for v in a])))
    np.savez_compressed(out/(name+'.npz'),t=t,motion_t=mt,state=s,truth=ref,pre_velocity=pre_v,pre_position=pre_p,
                        pre_bg=pre_bg,post_bg=post_bg,pre_net_acc=pre_a,post_net_acc=post_a,gains=gains,weak=weak,phase=phase)
    csv_save(out/(name+'.csv'),dict(t_stream_s=t,t_motion_s=mt,phase=phase,position_error_m=np.linalg.norm(p_error,axis=1),axis_position_error_m=p_error@axis,axis_velocity_error_mps=v_error@axis,attitude_error_deg=angle,gyro_bias_norm=np.linalg.norm(post_bg,axis=1),axis_acc_update=(post_a-pre_a)@axis))
    fig,axes=plt.subplots(6,1,figsize=(12,14),sharex=True)
    axes[0].plot(mt,np.linalg.norm(p_error,axis=1),label='3D position error'); axes[0].plot(mt,p_error@axis,label='signed axial error')
    axes[1].plot(mt,v_error@axis,label='axis velocity error')
    axes[2].plot(mt,angle,label='attitude error (deg)')
    for j in range(3):axes[3].plot(mt,post_bg[:,j],label='bg '+'xyz'[j])
    axes[4].plot(mt,post_a@axis,label='posterior axis acceleration');axes[4].plot(mt,(post_a-pre_a)@axis,label='LiDAR-induced acceleration change');axes[4].plot(mt,grav_leak,label='R*vertical gravity + estimated g')
    axes[5].plot(mt,gains.min(axis=1),label='minimum LiDAR gain')
    for ax in axes:
        for bound in bounds:ax.axvline(bound,color='gray',alpha=.25,linestyle='--')
        for lo,hi in intervals(mt,phase=='recovering'):ax.axvspan(lo,hi,color='orange',alpha=.2)
        ax.grid(alpha=.2);ax.legend(fontsize=8)
    for ax,label in zip(axes,['m','m/s','deg','rad/s','m/s2','gain']):ax.set_ylabel(label)
    axes[0].set_title(name+' / '+run['noise']['profile']+' / vertical lines = motion segment boundaries')
    axes[-1].set_xlabel('Seconds from start-motion trigger (includes initial dwell)')
    fig.tight_layout();fig.savefig(out/(name+'.png'),dpi=130);plt.close(fig)
    print('trajectory',name,report['position_rmse_m'],flush=True)
    return report


def diffusion(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p=WS/'runs/learning_diffusion_smoke_001/prepared/smooth_90'
    d=dict(np.load(p/'windows.npz')); z=dict(np.load(WS/'runs/learning_direction_stage1_001/evaluation/01_test.npz'))
    x=np.load(p/'x.npy',mmap_mode='r'); stream=dict(np.load(WS/'runs/learning_diffusion_smoke_001/streams/smooth_90/streams.npz'))
    t=d['t']; config=read(p/'manifest.json')['config']['window']
    assert np.array_equal(t,z['t'])
    # Reuse preserved predictions; no inference or checkpoint modification.
    for i,end in enumerate(t):
        rebuilt,_=build_window(stream['imu_t'],stream['imu'],stream['state_t'],stream['state'],end,config)
        np.testing.assert_array_equal(rebuilt,x[i])
    truth=d['truth_position'];base=z['baseline_position'];comp=z['direction_limited_position']
    err0=np.linalg.norm(base-truth,axis=1);err1=np.linalg.norm(comp-truth,axis=1)
    worse=err1-err0>1e-6;better=err1-err0 < -1e-6
    correction=comp-base; delta=z['limited_residual_world']; axis=np.array([0.,1.,0.])
    target=(d['truth_velocity']-d['velocity'])@axis
    proj=z['weak_matrix']; eig,basis=np.linalg.eigh(proj); weak=basis[:,:,-1]
    steps=np.degrees(np.arccos(np.clip(abs(np.sum(weak[1:]*weak[:-1],axis=1)),0,1)))
    xp=np.asarray(x[:,-1,:]); windowjump=np.sqrt(np.mean(np.diff(np.asarray(x),axis=0)**2,axis=(1,2)))
    endjump=np.linalg.norm(np.diff(xp,axis=0),axis=1)
    stages={}
    for name,mask in [('improve_early',t<7.9),('worsen_middle',worse),('improve_late',t>19.4)]:
        stages[name]=dict(frames=int(mask.sum()),interval_s=[float(t[mask][0]),float(t[mask][-1])],baseline_position_rmse_m=rmse((base-truth)[mask]),compensated_position_rmse_m=rmse((comp-truth)[mask]),
                          mean_output_axis_mps=float(np.mean((delta@axis)[mask])),mean_required_axis_mps=float(np.mean(target[mask])),
                          velocity_correction_worsens_fraction=float(np.mean(abs((-target+delta@axis)[mask])>abs(target[mask]))),
                          output_sign_wrong_fraction=float(np.mean((delta@axis)[mask]*target[mask]<0)))
    k=int(np.argmax(err1-err0)); frames=[]
    for at in [t[0],7.9499,t[k],19.3499,t[-1]]:
        j=int(np.argmin(abs(t-at)));frames.append(dict(t=float(t[j]),baseline_error_m=float(err0[j]),compensated_error_m=float(err1[j]),signed_base_axis_error_m=float((base-truth)[j]@axis),integrated_axis_correction_m=float(correction[j]@axis),output_axis_mps=float(delta[j]@axis),required_axis_mps=float(target[j])))
    report=dict(worsened_intervals_s=intervals(t,worse),improved_intervals_s=intervals(t,better),stages=stages,checkpoints=frames,
                all_causal_windows_identical=True,input_window_seconds=(config['samples']-1)/config['rate_hz'],input_features=FEATURE_NAMES,
                valid_frames=int(z['valid'].sum()),gain_min_range=[float(z['gain'][:,0].min()),float(z['gain'][:,0].max())],
                max_weak_axis_step_deg=float(steps.max()),max_projector_step_frobenius=float(np.linalg.norm(np.diff(proj,axis=0),axis=(1,2)).max()),
                max_output_norm_mps=float(np.linalg.norm(delta,axis=1).max()),max_output_step_mps=float(np.linalg.norm(np.diff(delta,axis=0),axis=1).max()),
                max_middle_output_step_mps=float(np.linalg.norm(np.diff(delta,axis=0),axis=1)[worse[1:]].max()),
                max_endpoint_feature_step=float(endjump.max()),max_middle_endpoint_feature_step=float(endjump[worse[1:]].max()),
                max_window_rms_step=float(windowjump.max()),max_middle_window_rms_step=float(windowjump[worse[1:]].max()),
                max_worsening_m=float((err1-err0)[k]),max_worsening_time_s=float(t[k]),
                unchanged_inference=True,online_temporal_smoothing_present=False,phase_note='All 227 evaluated frames are straight, valid and geometrically degraded; no normal/recovery transition.')
    csv_save(out/'diffusion_90.csv',dict(t=t,baseline_error_m=err0,compensated_error_m=err1,difference_m=err1-err0,axis_velocity_residual_target_mps=target,axis_velocity_correction_mps=delta@axis,axis_position_correction_m=correction@axis,min_gain=z['gain'][:,0]))
    fig,axes=plt.subplots(5,1,figsize=(12,12),sharex=True)
    axes[0].plot(t,err0,label='baseline');axes[0].plot(t,err1,label='direction-limited diffusion')
    axes[1].plot(t,err1-err0,label='compensated minus baseline');axes[1].axhline(0,color='black',linewidth=.7)
    axes[2].plot(t,target,label='required axis delta-v (offline truth)');axes[2].plot(t,delta@axis,label='predicted axis delta-v')
    axes[3].plot(t,(base-truth)@axis,label='signed baseline position error');axes[3].plot(t,correction@axis,label='accumulated correction')
    axes[4].plot(t,z['gain'][:,0],label='minimum geometry gain');axes[4].plot(t[1:],steps,label='weak-axis step (degrees)')
    for ax in axes:
        for lo,hi in intervals(t,worse):ax.axvspan(lo,hi,color='orange',alpha=.15)
        ax.grid(alpha=.2);ax.legend(fontsize=8)
    axes[-1].set_xlabel('Seconds from original IMU stream origin');axes[0].set_title('Held-out smooth 90 degrees / orange = position error worsened')
    fig.tight_layout();fig.savefig(out/'diffusion_90.png',dpi=140);plt.close(fig)
    return report


def stratification(root):
    runs=read(root/'manifest_120.json')['runs']; tables={}
    extractors={'scene':lambda r:r['scene']['kind'],'speed':lambda r:r['motion']['speed_tier'],
                'process':lambda r:r['motion']['process'],'heading':lambda r:r['motion']['heading_degrees'],
                'weak_duration':lambda r:r['motion']['weak_duration_tier'],'noise':lambda r:r['noise']['profile'],
                'speed_process':lambda r:r['motion']['speed_tier']+'/'+r['motion']['process'],
                'scene_noise':lambda r:r['scene']['kind']+'/'+r['noise']['profile'],
                'speed_weak_duration':lambda r:r['motion']['speed_tier']+'/'+r['motion']['weak_duration_tier']}
    for name,fn in extractors.items():
        tables[name]={s:dict(Counter(str(fn(r)) for r in runs if r['split']==s)) for s in ('train','validation','test')}
    groups=defaultdict(set)
    for r in runs:groups[r['group_id']].add(r['split'])
    return dict(counts=dict(Counter(r['split'] for r in runs)),groups_crossing_splits=[g for g,s in groups.items() if len(s)>1],
                group_count=len(groups),unique_noise_seeds=len(set(r['noise']['seed'] for r in runs)),tables=tables)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True);parser.add_argument('--output',required=True);args=parser.parse_args()
    root=Path(args.root).resolve();out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    report={'health_start':health(root)};write(out/'health_start.json',report['health_start'])
    frozen=sorted(root.glob('runs/*/attempt_*/complete.json'),key=lambda p:p.stat().st_mtime)
    inventory=[];lock=read(root/'dataset_lock.json'); manifest=read(root/'manifest_120.json'); byid={r['run_id']:r for r in manifest['runs']}
    for i,p in enumerate(frozen):
        directory=p.parent;run=byid[p.parents[1].name];a=read(directory/'acceptance.json');marker=read(p)
        fullcheck=i<15
        valid=bool(accepted(directory,run,lock['id'])) if fullcheck else None
        metadata_ok=all(file_hash(directory/n)==h for n,h in marker['files'].items() if n!='sensors.bag')
        errors=[]
        for name in ('estimator.log','sensor.log','recorder.log','worker.log'):
            text=(directory/name).read_text(errors='replace') if (directory/name).exists() else ''
            errors += [line[:250] for line in text.splitlines() if re.search(r'\[ERROR\]|\[FATAL\]|Traceback|Exception|buffer exceeded|dropped',line,re.I)]
        inventory.append(dict(run_id=run['run_id'],scene=run['scene']['kind'],noise=run['noise']['profile'],split=run['split'],attempt=directory.name,
                              full_seal_hash_verified=valid,metadata_hash_verified=metadata_ok,files=sorted(x.name for x in directory.iterdir()),
                              acceptance=a,log_error_lines=errors))
        if i%5==0:print('inventory',i+1,'/',len(frozen),flush=True)
    report['inventory']=inventory;report['stratification']=stratification(root)
    selected=[x['run_id'] for x in inventory if x['noise']=='ideal' and x['acceptance']['position_rmse_m_offline_only']>=1]
    selected += [n for n in ('pillars_train_001','mixed_train_001') if n in byid]
    report['trajectories']=[trajectory(root/'runs'/name/'attempt_001',out) for name in selected]
    report['diffusion_90']=diffusion(out)
    report['health_end']=health(root)
    write(out/'audit.json',report)
    print('AUDIT COMPLETE',out,flush=True)


if __name__=='__main__':main()
