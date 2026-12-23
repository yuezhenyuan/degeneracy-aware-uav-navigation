#!/usr/bin/env python3
"""Fixed-window sweep and prefix-only adaptive timing on six saved trajectories."""
import argparse,csv,json,hashlib
from dataclasses import asdict
from pathlib import Path
import numpy as np
from recovery_backtrace import detect_episodes,backtrace
from recovery_trigger import TriggerConfig,find_trigger

NAMES=['A_01','B_01','A_02','B_02','A_03','B_03'];SWEEP=[10,15,20,25,30,40,50,60]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def writecsv(p,rows):
 if not rows:return
 with p.open('w')as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def vector(a,prefix):return np.array([[row[prefix+str(i)]for i in range(3)]for row in a])
def read_audit(p):
 with p.open()as f:rows=list(csv.DictReader(f))
 return [{k:(v=='True'if k=='valid'else float(v))for k,v in r.items()}for r in rows]

def run():
 ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,required=True);ap.add_argument('--audit-cache',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--fixed-only',action='store_true');args=ap.parse_args()
 src=args.source.resolve();cache=args.audit_cache.resolve();out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
 cfg=TriggerConfig();config=dict(trigger=asdict(cfg),sweep=SWEEP,source=str(src),audit_cache=str(cache),fixed_only=args.fixed_only,formula='unchanged: .5*T*sum(u dot(vpost-vpre)) - sum(u dot(ppost-ppre))',evaluation_interval='same full post-recovery interval for all methods, including waiting; same full mission for all methods',no_trigger='leave original positions unchanged; no forced correction',threshold_basis='single set of engineering defaults; no per-flight fitting or truth-based threshold selection; historical six-flight exploratory analysis, not a blind generalization test')
 (out/'configuration.json').write_text(json.dumps(config,ensure_ascii=False,indent=2))
 # First seal every flight's estimates before parsing ANY truth data.
 sealed={};manifests=[]
 for name in NAMES:
  p=out/name;p.mkdir();a=read_audit(cache/name/'same_scan_audit.csv');t=np.array([r['stamp']for r in a]);state=np.array([r['state']for r in a],int);valid=np.array([r['valid']for r in a],bool);dirs=vector(a,'scan_weak_world_');episodes,rejected=detect_episodes(t,state,valid,dirs)
  if len(episodes)!=1:raise ValueError('Expected exactly one valid episode in '+name)
  e=episodes[0];j=e['recovery'];u=np.array(e['direction']);recovery=a[j:j+60]
  if len(recovery)!=60 or np.max(np.diff(t[j:j+60]))>.15:raise ValueError('Missing recovery updates')
  vp=vector(a,'pre_velocity_');vo=vector(a,'post_velocity_');pp=vector(a,'pre_position_');po=vector(a,'post_position_');g=vector(a,'scan_gain_')
  dv=(vo[j:j+60]-vp[j:j+60])@u;dp=(po[j:j+60]-pp[j:j+60])@u
  methods=[('fixed_%d'%n,n)for n in SWEEP];adaptive=None;trace=[]
  if not args.fixed_only:
   adaptive,trace=find_trigger(t[j:j+60],state[j:j+60],valid[j:j+60],g[j:j+60],dv,dp,e['T'],cfg);methods.append(('adaptive',adaptive));writecsv(p/'trigger_trace.csv',trace)
  estimates=[]
  for method,n in methods:
   values=dict(delta_v_mps=0.,extra_position_correction_m=0.,correction_vector=[0.,0.,0.],already_applied_position_correction_m=0.,theoretical_signed_drift_m=0.)if n is None else backtrace(e['T'],u,vp[j:j+n],vo[j:j+n],pp[j:j+n],po[j:j+n])
   estimates.append(dict(method=method,trigger_frames=n,triggered=n is not None,trigger_stamp=None if n is None else float(t[j+n-1]),trigger_delay_s=None if n is None else float(t[j+n-1]-t[j]),**values))
  saved=p/'truth_free_estimates.json';saved.write_text(json.dumps(dict(episode=e,estimates=estimates,adaptive_config=asdict(cfg)),ensure_ascii=False,indent=2))
  sealed[name]=dict(a=a,t=t,episode=e,estimates=estimates,positions=po,weak=u)
  manifests.append(dict(run=name,audit_sha256=digest(cache/name/'same_scan_audit.csv'),estimation_sha256=digest(saved),source_bag_sha256=digest(src/name/'states.bag')))
 (out/'sealed_estimates_manifest.json').write_text(json.dumps(manifests,indent=2))
 results=[];curves={}
 for name in NAMES:
  d=sealed[name];p=src/name;e=d['episode'];j=e['recovery'];t=d['t'];u=d['weak'];truth=np.genfromtxt(p/'telemetry/truth.csv',delimiter=',',names=True);goal=np.atleast_1d(np.genfromtxt(p/'telemetry/goals.csv',delimiter=',',names=True));mission=json.loads((p/'mission_result.json').read_text());begin=float(goal['stamp'][0]);end=begin+mission['mission_seconds'];mask=(t>=begin)&(t<=end);recovered=mask&(t>=t[j])
  if truth['stamp'][0]>t[0]or truth['stamp'][-1]<t[-1]:raise ValueError('Truth alignment out of range')
  ref=np.column_stack([np.interp(t,truth['stamp'],truth[k])for k in ['x','y','z']]);error=d['positions']+[2,0,1.2]-ref
  rms=lambda x:float(np.sqrt(np.mean(np.sum(x*x,axis=1))))
  runs={}
  for estimate in d['estimates']:
   n=estimate['trigger_frames'];k=None if n is None else j+n-1;correction=np.array(estimate['correction_vector']);corrected=error.copy()
   if k is not None:corrected[t>=t[k]]+=correction
   before=None if k is None else float(np.linalg.norm(error[k]));after=None if k is None else float(np.linalg.norm(corrected[k]));weak_before=None if k is None else float(error[k]@u);weak_after=None if k is None else float(corrected[k]@u)
   baseline_recovered=rms(error[recovered]);new_recovered=rms(corrected[recovered]);baseline_mission=rms(error[mask]);new_mission=rms(corrected[mask]);last=error[mask][-1]@u;newlast=corrected[mask][-1]@u
   row=dict(run=name,method=estimate['method'],triggered=estimate['triggered'],trigger_frames=n,trigger_delay_s=estimate['trigger_delay_s'],mission_trigger_s=None if k is None else float(t[k]-begin),T_s=e['T'],delta_v_mps=estimate['delta_v_mps'],extra_position_correction_m=estimate['extra_position_correction_m'],already_applied_position_correction_m=estimate['already_applied_position_correction_m'],position_error_before_m=before,position_error_after_m=after,position_improvement_percent=None if k is None else 100*(before-after)/before,weak_error_before_m=weak_before,weak_error_after_m=weak_after,directional_overshoot_at_trigger_m=0. if k is None else max(0.,-np.sign(weak_before)*weak_after),directional_overshoot_endpoint_m=max(0.,-np.sign(last)*newlast),position_error_worsened=False if k is None else after>before+1e-9,recovery_rmse_before_m=baseline_recovered,recovery_rmse_after_m=new_recovered,recovery_rmse_improvement_percent=100*(baseline_recovered-new_recovered)/baseline_recovered,mission_rmse_before_m=baseline_mission,mission_rmse_after_m=new_mission,mission_rmse_improvement_percent=100*(baseline_mission-new_mission)/baseline_mission,endpoint_error_before_m=float(np.linalg.norm(error[mask][-1])),endpoint_error_after_m=float(np.linalg.norm(corrected[mask][-1])))
   results.append(row);runs[estimate['method']]=corrected
  curves[name]=dict(t=t-begin,error=error,variants=runs,mask=mask,recovery_s=t[j]-begin)
  writecsv(out/name/'evaluation.csv',[r for r in results if r['run']==name])
  assert digest(cache/name/'same_scan_audit.csv')==next(m['audit_sha256']for m in manifests if m['run']==name)
  assert digest(out/name/'truth_free_estimates.json')==next(m['estimation_sha256']for m in manifests if m['run']==name)
 (out/'results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2));writecsv(out/'results.csv',results)
 if not args.fixed_only:plots(out,results,curves)
 print(json.dumps([r for r in results if r['method']in ['fixed_10','fixed_20','fixed_30','adaptive']],ensure_ascii=False,indent=2))

def plots(out,rows,curves):
 import matplotlib
 matplotlib.use('Agg')
 from matplotlib import font_manager
 font_manager.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
 import matplotlib.pyplot as plt
 plt.rcParams['font.sans-serif']=['Noto Sans CJK JP','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
 fig,axes=plt.subplots(2,3,figsize=(15,8),constrained_layout=True);methods=['fixed_10','fixed_20','fixed_30','adaptive'];colors=['#e49d34','#4a9b61','#8574af','#2078b4']
 for ax,name in zip(axes.ravel(),NAMES):
  d=curves[name];mask=d['mask'];t=d['t'][mask];ax.plot(t,np.linalg.norm(d['error'][mask],axis=1),color='black',label='原始')
  for method,col in zip(methods,colors):ax.plot(t,np.linalg.norm(d['variants'][method][mask],axis=1),color=col,ls='--'if method!='adaptive'else'-',label=method)
  ax.set(title=name,xlabel='任务时间 / s',ylabel='三维位置误差 / m');ax.grid(alpha=.2);ax.legend(fontsize=8)
 fig.suptitle('四种触发方式：同一输入、同一初始化，仅在触发后加位置偏移');fig.savefig(out/'four_methods_error.png',dpi=170);plt.close(fig)
 fig,axes=plt.subplots(1,3,figsize=(15,4),constrained_layout=True);x=np.arange(len(NAMES))
 for i,(method,col)in enumerate(zip(methods,colors)):
  selected=[next(r for r in rows if r['run']==name and r['method']==method)for name in NAMES];xx=x+(i-1.5)*.18
  axes[0].bar(xx,[r['trigger_frames']or 0 for r in selected],width=.18,color=col,label=method)
  axes[1].bar(xx,[r['recovery_rmse_after_m']for r in selected],width=.18,color=col,label=method)
  axes[2].bar(xx,[r['mission_rmse_after_m']for r in selected],width=.18,color=col,label=method)
 for ax,title in zip(axes,['触发帧数（0表示未触发）','统一恢复区间RMSE / m（含等待）','整段任务RMSE / m']):ax.set_title(title);ax.set_xticks(x);ax.set_xticklabels(NAMES);ax.grid(axis='y',alpha=.2);ax.legend(fontsize=7)
 fig.savefig(out/'timing_and_rmse.png',dpi=170);plt.close(fig)
 fig,ax=plt.subplots(figsize=(10,5),constrained_layout=True)
 for name in NAMES:
  selected=[next(r for r in rows if r['run']==name and r['method']=='fixed_%d'%n)for n in SWEEP];ax.plot(SWEEP,[r['recovery_rmse_after_m']for r in selected],marker='o',label=name)
 ax.set(xlabel='固定触发帧数',ylabel='统一恢复区间RMSE / m（含等待）',title='固定窗口扫描：更晚触发不一定更好');ax.grid(alpha=.2);ax.legend();fig.savefig(out/'fixed_window_sweep.png',dpi=170);plt.close(fig)
if __name__=='__main__':run()
