#!/usr/bin/env python3
"""Read-only audit of sealed bags; outputs statistics, never prepared datasets."""
import csv, json, sys, time
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from research.readonly_dataset_audit import extract
from learning_compensation.data.features import build_window,validate_series
OUT=ROOT/'reports/validation_20261214_001'
PRIOR=Path('/media/butterfly/软件/第二篇小论文相关数据/data_check/20261210_full_001')
def save(name,obj):
    (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False))
rows=list(csv.DictReader((PRIOR/'final_trajectories.csv').open()))
stats=[]; fixture=False
for n,row in enumerate(rows,1):
    start=time.monotonic(); d=extract(Path(row['directory'])); m=d['manifest']; c=m['config']['window']
    for name,t,v in [('imu',d['imu_t'],d['imu']),('state',d['t'],d['state']),('truth',d['truth_t'],d['truth_all'])]:validate_series(t,v)
    t=d['t']; grid=t[:,None]-np.arange(c['samples']-1,-1,-1)[None,:]/c['rate_hz']
    valid=np.ones(len(t),bool)
    reasons={}
    for name,times,age in [('imu',d['imu_t'],c['max_imu_age_s']),('state',t,c['max_state_age_s'])]:
        ii=np.searchsorted(times,grid,side='right')-1
        ok=((ii>=0)&(grid-times[np.maximum(ii,0)]<=age)).all(axis=1)
        reasons[name+'_history_invalid']=int((~ok).sum());valid &=ok
    j=np.searchsorted(d['truth_t'],t)
    jc=np.clip(j,1,len(d['truth_t'])-1)
    truth_ok=(j>0)&(j<len(d['truth_t']))&((d['truth_t'][jc]-d['truth_t'][jc-1])<=c['max_truth_gap_s'])
    reasons['truth_invalid']=int((~truth_ok).sum());valid &=truth_ok
    valid &=np.arange(len(t))%c['stride_scans']==0
    s=d['state'][valid]; ref=d['truth'][valid]
    residual=np.einsum('nij,nj->ni',Rotation.from_quat(s[:,3:7]).as_matrix().transpose(0,2,1),ref[:,7:10]-s[:,7:10])
    gains=np.linalg.eigvalsh((s[:,19:28].reshape(-1,3,3)+s[:,19:28].reshape(-1,3,3).transpose(0,2,1))*.5)
    state=dict(run_id=row['run_id'],split=row['split'],scene=row['scene'],noise=row['noise'],raw_states=len(t),valid_windows=int(valid.sum()),skipped_windows=int((~valid).sum()),**reasons,
        window_first_s=float(t[valid][0]),window_last_s=float(t[valid][-1]),window_max_gap_s=float(np.diff(t[valid]).max()),
        velocity_residual_rmse_mps=float(np.sqrt(np.mean(np.sum(residual**2,axis=1)))),velocity_residual_p95_mps=float(np.quantile(np.linalg.norm(residual,axis=1),.95)),
        velocity_residual_max_mps=float(np.linalg.norm(residual,axis=1).max()),label_mean_mps=residual.mean(0).tolist(),label_std_mps=residual.std(0).tolist(),
        ratio_min=float(s[:,29].min()),ratio_median=float(np.median(s[:,29])),ratio_max=float(s[:,29].max()),
        valid_geometry_frames=int((s[:,28]>.5).sum()),weak_frames=int(((gains[:,0]<.99)&(s[:,28]>.5)).sum()),
        checked_seconds=round(time.monotonic()-start,2))
    stats.append(state)
    if not fixture and row['split']=='train':
        chosen=np.flatnonzero(valid)[::max(1,int(valid.sum())//8)][:8]
        xs=[];ys=[];label_error=0.
        for k in chosen:
            x,r=build_window(d['imu_t'],d['imu'],t,d['state'],t[k],c)
            y=r.T@(d['truth'][k,7:10]-d['state'][k,7:10]);xs.append(x);ys.append(y)
            label_error=max(label_error,float(np.max(np.abs(r@y-(d['truth'][k,7:10]-d['state'][k,7:10])))))
        np.savez_compressed(OUT/'real_batch_fixture.npz',x=np.stack(xs),y=np.stack(ys))
        save('fixture_metadata.json',dict(run_id=row['run_id'],split='train',samples=len(xs),coordinate_roundtrip_error_mps=label_error,source=str(Path(row['directory'])/'sensors.bag'),window=c))
        fixture=True
    save('window_census.json',dict(completed=len(stats),total=len(rows),rows=stats))
    print(f'{n}/120 {row["run_id"]}: {state["valid_windows"]} windows, {state["checked_seconds"]}s',flush=True)
summary=dict(completed=len(stats),valid_windows_by_split={s:sum(r['valid_windows'] for r in stats if r['split']==s) for s in ['train','validation','test']},valid_windows=sum(r['valid_windows'] for r in stats),skipped_windows=sum(r['skipped_windows'] for r in stats),gapped_evaluation_runs=[r['run_id'] for r in stats if r['window_max_gap_s']>.3])
save('window_census_summary.json',summary)
print(json.dumps(summary),flush=True)
