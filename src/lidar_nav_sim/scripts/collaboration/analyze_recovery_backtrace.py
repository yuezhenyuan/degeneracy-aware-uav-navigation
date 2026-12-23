#!/usr/bin/env python3
"""Six-flight offline validation. Estimation is sealed before truth is loaded."""
import argparse,csv,json,hashlib,inspect
from pathlib import Path
import numpy as np
import rosbag
from recovery_backtrace import detect_episodes,backtrace

def csvwrite(path,rows):
 if not rows:return
 with path.open('w')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def vector(row,prefix):return [row[prefix+str(i)]for i in range(3)]
def sha(path):
 h=hashlib.sha256()
 with path.open('rb')as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def extract(path):
 audits=[];health={}
 with rosbag.Bag(str(path/'states.bag'))as b:
  for topic,msg,_ in b.read_messages(topics=['/fast_lio/update_audit','/localization/status']):
   stamp=msg.header.stamp.to_sec()
   if topic.endswith('update_audit'):
    d={v.key:float(v.value)for s in msg.status for v in s.values};d['stamp']=stamp;audits.append(d)
   else:
    if stamp in health:raise ValueError('Duplicate status stamp')
    health[stamp]=dict(state=int(msg.state),valid=bool(msg.geometry_valid))
 missing=[]
 for a in audits:
  if a['stamp']not in health:raise ValueError('Missing exact-stamp geometry status')
  a.update(health[a['stamp']])
  for prefix in ['pre_velocity_','post_velocity_','pre_position_','post_position_','scan_weak_world_']:
   missing.extend(k for k in [prefix+str(i)for i in range(3)]if k not in a)
 if missing:raise ValueError('Missing required prediction/posterior fields: '+str(set(missing)))
 if not all(np.isfinite(list(a.values())).all()for a in audits):raise ValueError('Non-finite audit')
 return audits

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
 src=args.input.resolve();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
 if (out/'results.json').exists():raise FileExistsError('Use a fresh output directory')
 config=dict(input=str(src),windows=[3,5,10],min_consecutive_weak_frames=10,weak_direction='principal eigenvector of mean weak-direction outer products in camera_init; sign-invariant',T='first recovery stamp minus first DEGRADED stamp',recovery_frame_one='first RECOVERING or HEALTHY after uninterrupted valid DEGRADED segment',correction='.5*T*sum(u dot(v_post-v_pre)) - sum(u dot(p_post-p_pre))',truth_use='offline evaluation only; calibration estimates saved and hashed before loading truth',mode='position-only additive offset from Nth recovery frame onward; no historical rewriting or filter/planner feedback',gain='1; no clipping or fitted coefficients',frame_translation_world_camera_init=[2.,0.,1.2])
 (out/'configuration.json').write_text(json.dumps(config,ensure_ascii=False,indent=2))
 rows=[];details={};allcurves=[];integrity=[];estimation_hashes={}
 for name in ['A_01','B_01','A_02','B_02','A_03','B_03']:
  p=src/name;dest=out/name;dest.mkdir(exist_ok=False)
  inputs=[p/'states.bag',p/'telemetry/truth.csv',p/'telemetry/lio.csv',p/'telemetry/status.csv',p/'telemetry/goals.csv',p/'mission_result.json']
  before={str(f.relative_to(src)):sha(f)for f in inputs}
  a=extract(p);csvwrite(dest/'same_scan_audit.csv',a)
  stamps=np.array([r['stamp']for r in a]);states=np.array([r['state']for r in a]);valid=np.array([r['valid']for r in a]);dirs=np.array([vector(r,'scan_weak_world_')for r in a])
  episodes,rejected=detect_episodes(stamps,states,valid,dirs)
  estimates=[]
  for episode_id,e in enumerate(episodes):
   if e['recovery']+10>len(a):raise ValueError('Insufficient recovery frames')
   if np.max(np.diff(stamps[e['start']:e['recovery']+10]))>.15:raise ValueError('Scan gap in relevant interval')
   for n in config['windows']:
    j=e['recovery'];selected=a[j:j+n]
    result=backtrace(e['T'],e['direction'],[vector(r,'pre_velocity_')for r in selected],[vector(r,'post_velocity_')for r in selected],[vector(r,'pre_position_')for r in selected],[vector(r,'post_position_')for r in selected])
    estimates.append(dict(episode_id=episode_id,window_frames=n,**e,window_end_stamp=selected[-1]['stamp'],window_span_s=selected[-1]['stamp']-stamps[j],window_remained_valid_recovered=bool(all(r['valid']and r['state']in (1,3)for r in selected)),**result))
  # This artifact is the complete correction result. No truth/obstacle coordinates loaded yet.
  estimation_file=dest/'truth_free_estimates.json';estimation_file.write_text(json.dumps(dict(episodes=episodes,rejected=rejected,estimates=estimates),ensure_ascii=False,indent=2));estimation_hashes[name]=sha(estimation_file)
  truth=np.atleast_1d(np.genfromtxt(p/'telemetry/truth.csv',delimiter=',',names=True));lio=np.atleast_1d(np.genfromtxt(p/'telemetry/lio.csv',delimiter=',',names=True));goals=np.atleast_1d(np.genfromtxt(p/'telemetry/goals.csv',delimiter=',',names=True));mission=json.loads((p/'mission_result.json').read_text());begin=float(goals['stamp'][0]);end=begin+mission['mission_seconds']
  t=stamps;positions=np.array([vector(r,'post_position_')for r in a])+config['frame_translation_world_camera_init'];ref=np.column_stack([np.interp(t,truth['stamp'],truth[k])for k in ['x','y','z']]);errors=positions-ref
  if t.min()<truth['stamp'][0]or t.max()>truth['stamp'][-1]:raise ValueError('Truth does not cover all audit timestamps')
  true_v=np.column_stack([np.interp(t,truth['stamp'],truth[k])for k in ['vx','vy','vz']]);mission_mask=(t>=begin)&(t<=end)
  cases=[]
  for estimate in estimates:
   e=estimate;j=e['recovery'];start=e['start'];n=e['window_frames'];k=j+n-1;u=np.array(e['direction']);correction=np.array(e['correction_vector']);mask=(t>=t[k])&mission_mask
   before_error=errors[k];after_error=before_error+correction
   recovery_pre=np.array(vector(a[j],'pre_position_'))+config['frame_translation_world_camera_init']-ref[j]
   true_signed=float(recovery_pre@u);start_signed=float(errors[start]@u)
   before3=float(np.linalg.norm(before_error));after3=float(np.linalg.norm(after_error));postrmse=float(np.sqrt(np.mean(np.sum(errors[mask]**2,axis=1))));postcorrected=float(np.sqrt(np.mean(np.sum((errors[mask]+correction)**2,axis=1))))
   adjusted=errors.copy();adjusted[t>=t[k]]+=correction
   m=dict(run=name,episode_id=e['episode_id'],recovery_frames=n,T_s=e['T'],recovery_time_s=t[j]-begin,window_end_s=t[k]-begin,delta_v_mps=e['delta_v_mps'],theoretical_signed_drift_m=e['theoretical_signed_drift_m'],actual_signed_drift_at_recovery_m=true_signed,actual_incremental_signed_drift_m=true_signed-start_signed,already_applied_position_correction_m=e['already_applied_position_correction_m'],extra_position_correction_m=e['extra_position_correction_m'],position_error_before_m=before3,position_error_after_m=after3,position_improvement_percent=100*(before3-after3)/before3,weak_error_before_m=float(before_error@u),weak_error_after_m=float(after_error@u),post_window_rmse_before_m=postrmse,post_window_rmse_after_m=postcorrected,post_window_rmse_improvement_percent=100*(postrmse-postcorrected)/postrmse,mission_rmse_before_m=float(np.sqrt(np.mean(np.sum(errors[mission_mask]**2,axis=1)))),mission_rmse_after_m=float(np.sqrt(np.mean(np.sum(adjusted[mission_mask]**2,axis=1)))),endpoint_error_before_m=float(np.linalg.norm(errors[mission_mask][-1])),endpoint_error_after_m=float(np.linalg.norm(adjusted[mission_mask][-1])),max_direction_change_deg=e['max_direction_change_deg'],weak_direction=e['direction'],recovery_pre_velocity_error_mps=float((np.array(vector(a[j],'pre_velocity_'))-true_v[j])@u),velocity_error_at_window_end_mps=float((np.array(vector(a[k],'post_velocity_'))-true_v[k])@u))
   rows.append(m);cases.append((n,k,adjusted,e))
  details[name]=dict(episodes=episodes,estimated_and_evaluated_windows=len(cases),rejected=rejected)
  allcurves.append((name,t-begin,errors,cases,mission_mask))
  csvwrite(dest/'evaluation.csv',[r for r in rows if r['run']==name])
  # Export every recovery-frame measurement increment alongside actual motion ONLY for evaluation.
  for episode_id,e in enumerate(episodes):
   j=e['recovery'];u=np.array(e['direction']);increments=[]
   for k in range(j,min(j+60,len(a))):
    if not valid[k]:break
    increments.append(dict(frame=k-j+1,time_since_recovery_s=t[k]-t[j],same_scan_velocity_update_mps=float((np.array(vector(a[k],'post_velocity_'))-vector(a[k],'pre_velocity_'))@u),same_scan_position_update_m=float((np.array(vector(a[k],'post_position_'))-vector(a[k],'pre_position_'))@u),true_axial_velocity_mps=float(true_v[k]@u),pre_velocity_error_mps=float((np.array(vector(a[k],'pre_velocity_'))-true_v[k])@u),post_velocity_error_mps=float((np.array(vector(a[k],'post_velocity_'))-true_v[k])@u),state=int(states[k])))
   csvwrite(dest/('recovery_increments_%02d.csv'%episode_id),increments)
  assert before=={str(f.relative_to(src)):sha(f)for f in inputs}
  integrity.append(dict(run=name,input_sha256=before,audit_frames=len(a),health_matched_exact_stamp=True,all_required_fields_finite=True,inputs_unchanged=True))
 (out/'results.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2));csvwrite(out/'results.csv',rows);(out/'input_integrity.json').write_text(json.dumps(integrity,indent=2));(out/'estimation_artifact_hashes.json').write_text(json.dumps(estimation_hashes,indent=2));(out/'episodes.json').write_text(json.dumps(details,ensure_ascii=False,indent=2))
 make_plots(out,rows,allcurves)
 print(json.dumps(rows,ensure_ascii=False,indent=2))

def make_plots(out,rows,curves):
 import matplotlib
 matplotlib.use('Agg')
 from matplotlib import font_manager
 font_manager.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
 import matplotlib.pyplot as plt
 plt.rcParams['font.sans-serif']=['Noto Sans CJK JP','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
 fig,axes=plt.subplots(2,3,figsize=(15,8),constrained_layout=True)
 colors={3:'#e39927',5:'#3d9c65',10:'#347cc0'}
 for ax,(name,t,error,cases,mask)in zip(axes.ravel(),curves):
  ax.plot(t[mask],np.linalg.norm(error[mask],axis=1),color='black',label='原始')
  for n,k,adjusted,e in cases:
   ax.plot(t[mask],np.linalg.norm(adjusted[mask],axis=1),color=colors[n],label='%d帧校正'%n,ls='--')
  ax.set(title=name,xlabel='任务时间 / s',ylabel='三维位置误差 / m');ax.grid(alpha=.25);ax.legend(fontsize=8)
 fig.suptitle('离线回溯：只从第N个恢复帧起加位置偏移，不改历史和后续滤波状态');fig.savefig(out/'position_error_comparison.png',dpi=170);plt.close(fig)
 fig,axes=plt.subplots(1,3,figsize=(15,4),constrained_layout=True);names=[x[0]for x in curves];x=np.arange(len(names))
 for i,n in enumerate([3,5,10]):
  rr=[next(r for r in rows if r['run']==name and r['recovery_frames']==n)for name in names];xx=x+(i-1)*.23
  axes[0].bar(xx,[-r['theoretical_signed_drift_m']for r in rr],width=.23,label='%d帧'%n,color=colors[n]);axes[1].bar(xx,[r['position_improvement_percent']for r in rr],width=.23,label='%d帧'%n,color=colors[n]);axes[2].bar(xx,[r['post_window_rmse_improvement_percent']for r in rr],width=.23,label='%d帧'%n,color=colors[n])
 axes[0].plot(x,[-next(r for r in rows if r['run']==name)['actual_signed_drift_at_recovery_m']for name in names],color='k',marker='o',label='实际恢复前漂移大小（仅评价）');axes[0].set_title('估计需追回位移与实际漂移 / m');axes[1].set_title('第N帧位置误差改善 / %');axes[2].set_title('第N帧至结束的位置RMSE改善 / %')
 for ax in axes:ax.set_xticks(x);ax.set_xticklabels(names);ax.axhline(0,color='gray',lw=.7);ax.grid(axis='y',alpha=.2);ax.legend(fontsize=8)
 fig.savefig(out/'drift_and_improvement.png',dpi=170);plt.close(fig)
if __name__=='__main__':main()
