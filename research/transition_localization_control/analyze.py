import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import json,csv,hashlib,tarfile
import numpy as np
import rosbag
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent;WS=Path(__file__).resolve().parents[2]
NAMES=['A_lio','B_accurate','C_consistent'];LABEL=['A: original localization','B: accurate odometry only','C: accurate odometry + scan registration'];result={}
fig,axes=plt.subplots(2,2,figsize=(14,9))
for n,label in zip(NAMES,LABEL):
 root=R/n;m=json.loads((root/'mission_result.json').read_text());a=np.genfromtxt(root/'flight.csv',names=True,delimiter=',');a=a[np.isfinite(a['mission_elapsed_s'])];a=a[a['mission_elapsed_s']<=m['mission_seconds']+.01]
 truth=[];lio=[]
 with rosbag.Bag(str(root/'states.bag')) as bag:
  for topic,msg,_ in bag.read_messages(topics=['/sim/ground_truth','/Odometry']):
   p=msg.pose.pose.position;item=[msg.header.stamp.to_sec(),p.x,p.y,p.z];(truth if topic=='/sim/ground_truth' else lio).append(item)
 truth=np.array(truth);lio=np.array(lio);ref=np.column_stack([np.interp(lio[:,0],truth[:,0],truth[:,j]) for j in range(1,4)])
 valid=(lio[:,0]>=truth[0,0])&(lio[:,0]<=truth[-1,0]);err=lio[:,1:]+[2.,0.,1.2]-ref;err=err[valid];ts=lio[:,0][valid]
 # Align the time axis using recorded truth/mission clocks; no fit of position.
 t0=a['stamp'][0]-a['mission_elapsed_s'][0];keep=(ts>=t0)&(ts<=t0+m['mission_seconds']);err=err[keep];t=ts[keep]-t0
 m.update(lio_position_rmse_m=float(np.sqrt(np.mean(np.sum(err**2,axis=1)))),lio_axial_error_last_m=float(err[-1,0]),lio_3d_error_last_m=float(np.linalg.norm(err[-1])))
 result[n]=m
 axes[0,0].plot(a['mission_elapsed_s'],a['truth_x'],label=label)
 axes[0,1].plot(t,err[:,0],label=label)
 axes[1,0].plot(a['truth_x'],a['truth_y'],label=label)
 axes[1,1].plot(a['mission_elapsed_s'],a['body_clearance_m'],label=label)
axes[0,0].axhline(63,c='gray',ls='--');axes[0,0].set(xlabel='Time from goal (s)',ylabel='Actual x (m)')
axes[0,1].set(xlabel='Time from goal (s)',ylabel='FAST-LIO x - actual x (m)')
axes[1,0].set(xlabel='Actual x (m)',ylabel='Actual y (m)');axes[1,0].set_ylim(-4,4)
from matplotlib.patches import Circle
for x,y,r in [[5,0,.35],[7,-1.8,.35],[8.5,1.8,.35],[53,0,.4],[56,1.5,.4],[59,-1.5,.4]]:axes[1,0].add_patch(Circle((x,y),r,color='gray',alpha=.5))
axes[1,1].axhline(0,c='r',ls='--');axes[1,1].set(xlabel='Time from goal (s)',ylabel='0.33 m body clearance (m)')
for ax in axes.flat:ax.grid(alpha=.2);ax.legend(fontsize=8)
fig.suptitle('Same scene / planner / controller; explicit localization substitutions');fig.tight_layout();fig.savefig(R/'comparison.png',dpi=160)
(R/'metrics.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
with (R/'metrics.csv').open('w') as f:
 fields=['variant','outcome','mission_seconds','truth_goal_distance_m','min_body_clearance_m','lio_position_rmse_m','lio_axial_error_last_m'];w=csv.DictWriter(f,fields);w.writeheader()
 for n,m in result.items():w.writerow(dict(variant=n,**{k:m[k] for k in fields[1:]}))
