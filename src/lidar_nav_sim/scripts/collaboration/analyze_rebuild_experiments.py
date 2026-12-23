#!/usr/bin/env python3
"""Read-only six-run evaluation. Truth is used only here and by scene sensors."""
import sys,json,csv,re
from pathlib import Path
import numpy as np
import rosbag
from scipy.interpolate import BSpline
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
font_manager.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['Noto Sans CJK JP','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'navigation'))
from transition_geometry import Geometry
root=Path(sys.argv[1]).resolve();geom=Geometry('smooth',Path(__file__).resolve().parents[2]/'config/collaboration.yaml');summaries=[];traces=[]
def load(p):return np.atleast_1d(np.genfromtxt(p,delimiter=',',names=True))
for name in ['A_01','B_01','A_02','B_02','A_03','B_03']:
 p=root/name
 if not(p/'mission_result.json').exists():continue
 r=json.loads((p/'mission_result.json').read_text());truth=load(p/'telemetry/truth.csv');lio=load(p/'telemetry/lio.csv');goal=load(p/'telemetry/goals.csv');begin=float(goal['stamp'][0]);end=begin+r['mission_seconds'];truth=truth[(truth['stamp']>=begin)&(truth['stamp']<=end)];lio=lio[(lio['stamp']>=truth['stamp'][0])&(lio['stamp']<=truth['stamp'][-1])]
 tp=np.column_stack([truth[k]for k in ['x','y','z']]);ep=np.column_stack([lio[k]for k in ['x','y','z']])+[2,0,1.2];ref=np.column_stack([np.interp(lio['stamp'],truth['stamp'],truth[k])for k in ['x','y','z']]);error=ep-ref;clear=geom.clearance(tp,.33)
 events=[json.loads(line)for line in (p/'recovery_events.jsonl').read_text().splitlines()]if(p/'recovery_events.jsonl').exists()else[]
 planning=load(p/'telemetry/planning.csv');resume=next((e for e in events if e['event']=='resume'),None);reset=next((e for e in events if e['event']=='reset'),None)
 maxheight=-1e9;plans=[]
 with rosbag.Bag(str(p/'states.bag'))as b:
  for topic,m,t in b.read_messages(topics=['/planning/bspline']):
   if not begin<=m.start_time.to_sec()<=end:continue
   sp=BSpline(m.knots,np.array([[v.x,v.y,v.z]for v in m.pos_pts]),m.order);ts=np.linspace(m.knots[m.order],m.knots[-m.order-1],1001);curve=sp(ts);height=float(curve[:,2].max()+1.2);maxheight=max(maxheight,height);plans.append(dict(stamp=m.start_time.to_sec(),id=m.traj_id,max_z=height,moving=bool(np.linalg.norm(np.ptp(curve,axis=0))>.1)))
 wall=[]
 for f in sorted((p/'scan_snapshots').glob('*.npz')):
  a=np.load(f);t=float(a['stamp'])
  if t<begin or t>end:continue
  scan=a['points']+[2,0,1.2];tx=float(np.interp(t,truth['stamp'],truth['x']));ex=float(np.interp(t,lio['stamp'],lio['x'])+2-tx);expected=65+ex
  mask=(abs(scan[:,0]-expected)<.3)&(scan[:,2]>.4)&(scan[:,2]<2.6)&(abs(scan[:,1])<3.8)
  if mask.sum()>=30:wall.append(dict(time_s=t-begin,wall_x_estimate=float(np.median(scan[mask,0])),wall_points=int(mask.sum()),goal_minus_wall_m=63-float(np.median(scan[mask,0]))))
 log=(p/'launch.log').read_text(errors='replace');baglog=(p/'record.log').read_text(errors='replace');stop=json.loads((p/'runner_stop.json').read_text())if(p/'runner_stop.json').exists()else{}
 final=r['truth_final'];goal_dist=float(np.linalg.norm(np.array(final)-[63,0,1.2]));outcome=stop.get('outcome',r['outcome'])
 subscribers=json.loads((p/'graph.json').read_text())[1]if(p/'graph.json').exists()else[]
 bad=[(topic,nodes)for topic,nodes in subscribers if topic in ['/sim/ground_truth','/transition/reference/cloud'] and any(any(k in n for k in ['ego_planner','predictor','laserMapping','so3_control','recovery_coordinator'])for n in nodes)]
 d=dict(input_goal_camera_init=[float(goal[k][0])for k in ['x','y','z']],goal_message_count=len(goal),run=name,group=name[0],outcome=outcome,collision=bool(clear.min()<=0 or r['outcome']=='collision'),true_goal_reached=bool(r['outcome']=='reached' and goal_dist<.5),ever_entered_true_goal_radius=bool(np.linalg.norm(tp-[63,0,1.2],axis=1).min()<.5),min_true_goal_distance_m=float(np.linalg.norm(tp-[63,0,1.2],axis=1).min()),position_rmse_m=float(np.sqrt(np.mean(np.sum(error**2,axis=1)))),axial_rmse_m=float(np.sqrt(np.mean(error[:,0]**2))),min_clearance_m=float(clear.min()),duration_s=r['mission_seconds'],true_final=final,estimated_final=r['estimate_world_final'],true_goal_distance_m=goal_dist,endpoint_position_error_m=float(np.linalg.norm(np.array(r['estimate_world_final'])-final)),max_published_plan_height_m=maxheight,ceiling_compliance=bool(maxheight<=2.67001),recovery_events=events,replan_success_after_resume=bool(resume and any(q['stamp']>resume['stamp']+.05 and q['moving'] for q in plans)),post_resume_plan_count=0 if not resume else sum(q['stamp']>resume['stamp']+.05 and q['moving'] for q in plans),published_plan_count=len(plans),optimizer_success_log_count=log.count('final_plan_success=1'),optimizer_failure_log_count=log.count('final_plan_success=0'),safety_rejections_logged=log.count('Recovery safety rejected'),wall_final=None if not wall else wall[-1],wall_expected_from_endpoint_drift_m=65+r['estimate_world_final'][0]-final[0],goal_minus_wall_expected_m=63-(65+r['estimate_world_final'][0]-final[0]),rosbag_closed=not(p/'states.bag.active').exists(),rosbag_buffer_overflow='buffer exceeded' in baglog,truth_input_violations=bad)
 if reset:
  j=int(np.searchsorted(lio['stamp'],reset['stamp']));d['lio_position_step_across_reset_m']=None if not 0<j<len(ep) else float(np.linalg.norm(ep[j]-ep[j-1]))
 (p/'evaluation.json').write_text(json.dumps(d,ensure_ascii=False,indent=2));(p/'wall_observations.json').write_text(json.dumps(wall,indent=2));summaries.append(d);traces.append((name,truth,ep,lio['stamp'],error,clear,events))
 np.savetxt(p/'evaluated_error.csv',np.column_stack([lio['stamp']-begin,error,np.linalg.norm(error,axis=1)]),delimiter=',',header='mission_s,ex_m,ey_m,ez_m,error3d_m',comments='')
(root/'comparison.json').write_text(json.dumps(summaries,ensure_ascii=False,indent=2))
if not summaries:raise RuntimeError('No completed runs')
fields=['run','outcome','collision','true_goal_reached','position_rmse_m','min_clearance_m','duration_s','true_goal_distance_m','endpoint_position_error_m','max_published_plan_height_m','replan_success_after_resume','post_resume_plan_count','min_true_goal_distance_m','ever_entered_true_goal_radius']
with(root/'comparison.csv').open('w')as f:
 w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows([{k:r[k]for k in fields}for r in summaries])
fig,ax=plt.subplots(2,2,figsize=(14,8),constrained_layout=True)
for name,t,ep,et,err,clear,events in traces:
 col='#d46d32'if name[0]=='A'else'#2479b4';ls='-'if name[0]=='A'else'--';begin=t['stamp'][0]
 ax[0,0].plot(t['x'],t['y'],color=col,ls=ls,alpha=.7,label=name);ax[0,1].plot(t['x'],t['z'],color=col,ls=ls,alpha=.7,label=name)
 ax[1,0].plot(et-begin,np.linalg.norm(err,axis=1),color=col,ls=ls,alpha=.7,label=name);ax[1,1].plot(t['stamp']-begin,clear,color=col,ls=ls,alpha=.7,label=name)
 for e in events:
  if e['event']=='reset':ax[1,0].axvline(e['stamp']-begin,color=col,alpha=.2,ls=':')
for panel in ax.ravel():panel.legend(fontsize=8);panel.grid(alpha=.2)
for x,y,r in geom.columns:ax[0,0].add_patch(plt.Circle((x,y),r,color='gray',alpha=.7))
ax[0,0].axvline(65,color='k',ls=':');ax[0,0].scatter([63],[0],color='red',marker='*');ax[0,0].set(xlim=(0,66),ylim=(-4.5,4.5),xlabel='真实x / m',ylabel='真实y / m',title='实际飞行轨迹：橙色A，蓝色B')
ax[0,1].axhline(3,color='k',ls=':',label='顶面');ax[0,1].axhline(2.67,color='red',ls=':',label='保守机体球心上限');ax[0,1].set(xlabel='真实x / m',ylabel='真实高度 / m',title='高度与顶面净距')
ax[1,0].set(xlabel='任务时间 / s',ylabel='三维定位误差 / m',title='清EGO地图不直接修正定位状态')
ax[1,1].axhline(0,color='red',ls='--');ax[1,1].set(xlabel='任务时间 / s',ylabel='实际机体最小净距 / m',title='负值表示几何碰撞')
fig.savefig(root/'rebuild_comparison.png',dpi=170);plt.close(fig)
fig,ax=plt.subplots(1,3,figsize=(14,4),constrained_layout=True)
labels=[d['run']for d in summaries];colors=['#d46d32'if x[0]=='A'else'#2479b4'for x in labels]
for panel,key,title in zip(ax,['position_rmse_m','min_clearance_m','true_goal_distance_m'],['整段定位RMSE / m','最小实际净距 / m','末端距真实目标 / m']):
 panel.bar(labels,[d[key]for d in summaries],color=colors);panel.set_title(title);panel.grid(axis='y',alpha=.2)
ax[1].axhline(0,color='red');fig.savefig(root/'metrics_comparison.png',dpi=170);plt.close(fig)
print(json.dumps([{k:d[k]for k in fields}for d in summaries],ensure_ascii=False,indent=2))
