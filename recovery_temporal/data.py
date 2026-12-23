"""One-time raw extraction. Feature construction is truth-free; labels follow separately."""
import argparse,json,time,traceback,hashlib,shutil,os
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from recovery_learning.data import extract_inputs,vec
from recovery_overnight.common import read,write,sha,digest
from learning_compensation.data.ros_messages import audit_values,imu_row,odom_row

def read_raw(path,topics):
    from rosbags.highlevel import AnyReader
    a=[];it=[];im=[];tt=[];truth=[]
    with AnyReader([Path(path)]) as reader:
        con=[c for c in reader.connections if c.topic in [topics['audit'],topics['imu'],topics['truth']]]
        for c,_,raw in reader.messages(connections=con):
            m=reader.deserialize(raw,c.msgtype);stamp=float(m.header.stamp.sec)+float(m.header.stamp.nanosec)*1e-9
            if c.topic==topics['audit']:d=audit_values(m);d['stamp']=stamp;a.append(d)
            elif c.topic==topics['imu']:it.append(stamp);im.append(imu_row(m))
            else:tt.append(stamp);truth.append(odom_row(m))
    return a,np.array(it),np.array(im),np.array(tt),np.array(truth)

def extract(meta,rawroot,out):
    run=Path(rawroot)/meta['run_id'];candidates=[]
    for p in sorted(run.glob('attempt_*')):
        if (p/'sensors.bag').exists() and not(p/'sensors.bag.active').exists() and (p/'result.json').exists():candidates.append(p)
    if not candidates:raise FileNotFoundError('No closed raw attempt: '+meta['run_id'])
    directory=candidates[-1];spec=read(directory/'spec.json');top=spec['config']['topics']
    a,it,im,tt,truth=read_raw(directory/'sensors.bag',top)
    ev,episodes,rejected=extract_inputs(a,it,im,trigger='fixed20')
    match=[e for e in ev if e['meta']['start']==meta['start'] and e['meta']['recovery']==meta['recovery']]
    if not match:raise ValueError('Existing event not reproducible from raw audit')
    event=match[0];em=event.pop('meta');u=np.array(em['direction']);t=np.array([r['stamp']for r in a]);j=em['recovery'];k=em['trigger']
    # No truth influences event, axis, trigger or features. Recover history indices exactly.
    hi=np.array([np.argmin(abs(t-(t[em['start']]+v)))for v in event['history_time']]);ri=np.arange(j,k+1)
    rot=Rotation.from_quat(spec['config']['truth_to_estimate']['rotation_xyzw']).as_matrix();tr=np.array(spec['config']['truth_to_estimate']['translation_m'])
    if len(tt)<2 or np.any(np.diff(tt)<=0) or tt[0]>t[0] or tt[-1]<t[-1] or np.max(np.diff(tt))>.05:raise ValueError('Truth time coverage')
    gp=truth[:,:3]@rot.T+tr;gv=truth[:,7:10]@rot.T
    pgt=np.column_stack([np.interp(t,tt,gp[:,i])for i in range(3)]);vgt=np.column_stack([np.interp(t,tt,gv[:,i])for i in range(3)])
    pre_p,post_p,pre_v,post_v=[vec(a,x)for x in ('pre_position_','post_position_','pre_velocity_','post_velocity_')]
    error=post_p-pgt;dp=(post_p-pre_p)@u;dv=(post_v-pre_v)@u
    # Exact interval-mean propagation velocity residual, NOT adjacent-time post velocity difference.
    # q_i dt_i = truth displacement - sum of prior-position propagation increments.
    prop=np.zeros(len(t));prop[1:]=np.einsum('ij,j->i',pre_p[1:]-post_p[:-1],u);cumprop=np.cumsum(prop);cumdp=np.cumsum(dp)
    def intervals(indices,previous):
        prev=np.r_[previous,indices[:-1]];dt=t[indices]-t[prev];dt[indices==prev]=0
        delta=(pgt[indices]-pgt[prev])@u-(cumprop[indices]-cumprop[prev]);q=np.divide(delta,dt,out=np.zeros_like(delta),where=dt>0)
        cp=cumdp[indices]-cumdp[prev]
        return dt,q,cp
    hdt,hq,hcp=intervals(hi,int(hi[0]));rdt,rq,rcp=intervals(ri,int(hi[-1]))
    # First recovery interval can span the final historical sample to first recovered scan.
    c0=float(-error[hi[0]]@u);cp_h=np.cumsum(hcp);cp_r=np.cumsum(rcp)
    desired_h=-error[hi]@u;desired_r=-error[ri]@u
    reconstruct=c0+np.sum(hq*hdt)+np.cumsum(rq*rdt)-cp_h[-1]-cp_r
    closure=float(np.max(abs(reconstruct-desired_r)))
    if closure>1e-6:raise ValueError('Physical integral closure failed: '+str(closure))
    features=dict(event,history_dt=hdt.astype('f4'),recovery_dt=rdt.astype('f4'),history_cp=cp_h.astype('f4'),recovery_cp=cp_r.astype('f4'),direction=u.astype('f4'))
    # Targets in a separate namespace; batching forward has a strict input allowlist.
    labels=dict(target_history_velocity=hq.astype('f4'),target_recovery_velocity=rq.astype('f4'),target_recovery_pre=((vgt[ri]-pre_v[ri])@u).astype('f4'),target_recovery_post=((vgt[ri]-post_v[ri])@u).astype('f4'),target_initial=np.float32(c0),target_history_position=desired_h.astype('f4'),target_position=desired_r.astype('f4'),errors=error.astype('f4'),stamps=t,dv=dv[j:k+1].astype('f4'),dp=dp[j:k+1].astype('f4'),trigger=np.int64(k),recovery_index=np.int64(j))
    path=Path(out)/'events'/(meta['id']+'.npz');path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.next.npz');np.savez_compressed(tmp,**features,**labels);tmp.replace(path)
    instantaneous=(vgt[hi]-post_v[hi])@u
    return dict(meta,feature_sha256=sha(path),closure_max_m=closure,interval_vs_instant_velocity_rmse=float(np.sqrt(np.mean((hq[1:]-instantaneous[1:])**2))),history_samples=len(hi),raw_bag=str(directory/'sensors.bag'),raw_bag_bytes=(directory/'sensors.bag').stat().st_size,source_spec_sha256=sha(directory/'spec.json'),velocity_definition='interval mean true displacement minus same-scan prior propagation / actual dt; additive world weak-axis m/s')

def run(source,out,once=False,limit=None):
    source=Path(source);out=Path(out);out.mkdir(parents=True,exist_ok=True);rows=read(out/'events.json',[]);failed={};start=time.time()
    while not(out.parent/'STOP').exists():
        index=read(source/'incoming/events.json',[]);groups={}
        for e in index:
            if e['split']=='test':raise ValueError('Test sealed')
            g=e.get('group_id',e['run_id']);groups.setdefault(g,set()).add(e['split'])
        if any(len(v)>1 for v in groups.values()):raise ValueError('Cross-split motion group leakage')
        selected=index[:limit]if limit else index;done={r['id']for r in rows}
        for m in selected:
            if m['id']in done:continue
            write(out/'progress.json',dict(phase='extracting',completed=len(rows),available=len(index),current=m['run_id'],elapsed_s=time.time()-start,failed=failed))
            try:
                row=extract(m,source/'collection/runs',out);rows.append(row);write(out/'events.json',rows);failed.pop(m['id'],None)
                print('extracted',m['run_id'],len(rows),flush=True)
            except Exception:failed[m['id']]=traceback.format_exc();write(out/'extraction_errors.json',failed)
            if(out.parent/'STOP').exists():break
        write(out/'progress.json',dict(phase='watching_new_data',completed=len(rows),available=len(index),failed=len(failed),updated=time.time(),split_counts={s:sum(r['split']==s for r in rows)for s in ('train','validation')},versions=sorted({r['estimator_version']for r in rows})))
        if once:return
        time.sleep(60)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--out',required=True);p.add_argument('--once',action='store_true');p.add_argument('--limit',type=int);a=p.parse_args();run(a.source,a.out,a.once,a.limit)
