"""Raw-data audit and causal event extraction. Test payloads are never opened."""
import argparse, json, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src/lidar_nav_sim/scripts/collaboration'))
from recovery_backtrace import detect_episodes, backtrace
from recovery_trigger import find_trigger, TriggerConfig

HISTORY_DIM = 39
RECOVERY_DIM = 27
CONTEXT_DIM = 5

def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))

def vec(a, prefix):
    return np.array([[r[prefix+str(i)] for i in range(3)] for r in a])

def geometry(a):
    return np.array([[r['world_projection_%d_%d'%(i,j)] for i in range(3) for j in range(3)] for r in a])

def states(a):
    valid = np.array([r['scan_geometry_valid']>0 for r in a])
    weak = (np.any(vec(a,'scan_weak_')>0, axis=1) if 'scan_weak_0' in a[0] else np.min(vec(a,'scan_gain_'),axis=1)<=1e-9)
    gains = vec(a,'scan_gain_')
    s = np.where(~valid,0,np.where(weak,2,np.where(gains.min(1)<.999999,3,1)))
    return s, valid, gains

def extract_inputs(a, imu_t, imu, max_seconds=60., trigger="fixed20"):
    """No truth argument. Each event uses only data <= its trigger timestamp."""
    t=np.array([r['stamp'] for r in a]); s,valid,gains=states(a)
    episodes,rejected=detect_episodes(t,s,valid,vec(a,'scan_weak_world_'))
    vp,vo,pp,po=[vec(a,k) for k in ('pre_velocity_','post_velocity_','pre_position_','post_position_')]
    eig=vec(a,'scan_eigenvalue_'); P=geometry(a)
    events=[]
    for e in episodes:
        start,j=e['start'],e['recovery']; u=np.array(e['direction']); stop=min(j+60,len(t))
        dv=vo[j:stop]-vp[j:stop]; dp=po[j:stop]-pp[j:stop]
        if trigger=='fixed20':
            n=20 if stop-j>=20 and np.all(valid[j:j+20]) and np.all(np.isin(s[j:j+20],[1,3])) else None
        else:
            n,trace=find_trigger(t[j:stop],s[j:stop],valid[j:stop],gains[j:stop],dv@u,dp@u,e['T'])
        if n is None:
            rejected.append(dict(**e,reason=trigger+' trigger unavailable')); continue
        k=j+n-1
        if np.max(np.diff(t[start:k+1]))>.15 or e['max_direction_change_deg']>30:
            rejected.append(dict(**e,reason='scan gap or changing weak axis >30 degrees')); continue
        phy=backtrace(e['T'],u,vp[j:k+1],vo[j:k+1],pp[j:k+1],po[j:k+1])['extra_position_correction_m']
        # Causal 10 Hz history, retaining the most recent 60 seconds; T remains full duration.
        indices=np.arange(max(start,int(np.searchsorted(t,t[j]-max_seconds))),j)
        chosen=[]; last=-1e20
        for i in indices:
            if t[i]-last>=.099: chosen.append(i);last=t[i]
        indices=np.array(chosen[-600:],int)
        if len(indices)<2: continue
        imu_rows=[]; bad=False
        for i in indices:
            left=np.searchsorted(imu_t,t[i]-.1,side='right');right=np.searchsorted(imu_t,t[i],side='right')
            if right-left<5 or imu_t[right-1]<t[i]-.02: bad=True;break
            imu_rows.append(imu[left:right].mean(0))
        if bad:
            rejected.append(dict(**e,reason='missing causal IMU interval'));continue
        # SO(3) increments from estimator Euler XYZ, no reference attitude.
        rotations=Rotation.from_euler('xyz',vec(a,'post_euler_')[indices]/57.3)
        delta=np.zeros((len(indices),3));delta[1:]=(rotations[:-1].inv()*rotations[1:]).as_rotvec()
        H=np.column_stack([imu_rows,vo[indices],delta,vec(a,'post_gyro_bias_')[indices],
            vec(a,'post_acc_bias_')[indices],vec(a,'post_gravity_')[indices],P[indices],
            eig[indices],gains[indices],valid[indices],t[indices]-t[start],np.full(len(indices),e['T'])])
        R=np.column_stack([dv[:n],dp[:n],eig[j:k+1],gains[j:k+1],P[j:k+1],valid[j:k+1],
            t[j:k+1]-t[j],np.cumsum(dv[:n]@u),np.cumsum(dp[:n]@u),
            np.full(n,e['T']),np.full(n,phy)])
        context=np.r_[e['T'],phy,u]
        assert H.shape[1]==HISTORY_DIM and R.shape[1]==RECOVERY_DIM
        if not all(np.isfinite(x).all() for x in (H,R,context)): raise ValueError('Nonfinite input')
        events.append(dict(history=H.astype('float32'),recovery=R.astype('float32'),context=context.astype('float32'),
            history_time=(t[indices]-t[start]).astype('float32'),recovery_time=(t[j:k+1]-t[start]).astype('float32'),
            meta=dict(**e,trigger=k,trigger_frames=n,trigger_stamp=float(t[k]),c_phy=float(phy),history_last_stamp=float(t[indices[-1]]))))
    return events,episodes,rejected

def audit(dataset, output, trigger="fixed20", recovery_scenes_only=False):
    import rosbag
    from learning_compensation.data.ros_messages import audit_values, imu_row, odom_row
    out=Path(output);out.mkdir(parents=True,exist_ok=False);(out/'events').mkdir()
    rows=[];event_meta=[]
    for run in sorted((Path(dataset)/'runs').iterdir()):
        attempts=sorted(run.glob('attempt_*'))
        accepted=[p for p in attempts if (p/'complete.json').exists() and json.loads((p/'complete.json').read_text()).get('status')=='accepted']
        p=accepted[-1] if accepted else attempts[-1]
        spec=json.loads((p/'spec.json').read_text()); split=spec['run']['split']; bag=p/'sensors.bag'
        row=dict(run_id=run.name,split=split,scene=spec['run']['scene']['kind'],bag_bytes=bag.stat().st_size,accepted=bool(accepted))
        # Test split: filesystem inventory and metadata only, no bag content or labels.
        if split=='test': row['payload']='sealed';rows.append(row);continue
        if recovery_scenes_only and row['scene'] not in ('mixed','turn_mixed'):
            row['payload']='metadata only (separate full inventory available)';rows.append(row);continue
        a=[];it=[];im=[]
        topics=spec['config']['topics']
        with rosbag.Bag(str(bag)) as b:
            info=b.get_type_and_topic_info().topics
            row['topics']={k:dict(count=v.message_count,type=v.msg_type) for k,v in info.items()}
            for topic,m,_ in b.read_messages(topics=[topics['audit'],topics['imu']]):
                stamp=m.header.stamp.to_sec()
                if topic==topics['audit']:
                    d=audit_values(m);d['stamp']=stamp;a.append(d)
                else:it.append(stamp);im.append(imu_row(m))
        events,episodes,rejected=extract_inputs(a,np.array(it),np.array(im),trigger=trigger)
        row.update(trigger=trigger,complete_events=len(episodes),usable_events=len(events),rejected=rejected,
            audit_fields=sorted(a[0]),audit_frames=len(a),imu_frames=len(it),
            algorithm_sha=spec['provenance']['estimator']['source_sha256'])
        # Truth is opened only after all causal features and trigger decisions are fixed.
        if events:
            tt=[];truth=[]
            with rosbag.Bag(str(bag)) as b:
                for _,m,_ in b.read_messages(topics=[topics['truth']]):tt.append(m.header.stamp.to_sec());truth.append(odom_row(m)[:3])
            tt=np.array(tt);truth=np.array(truth)
            transform=spec['config']['truth_to_estimate']; rot=Rotation.from_quat(transform['rotation_xyzw']).as_matrix()
            truth=truth@rot.T+np.array(transform['translation_m'])
            t=np.array([r['stamp'] for r in a]);po=vec(a,'post_position_')
            if tt[0]>t[0] or tt[-1]<t[-1] or np.max(np.diff(tt))>.05: raise ValueError('Truth coverage/gap')
            ref=np.column_stack([np.interp(t,tt,truth[:,i]) for i in range(3)]);err=po-ref
            for eid,event in enumerate(events):
                meta=event.pop('meta');u=np.array(meta['direction']);k=meta['trigger']
                label=float(-err[k]@u-meta['c_phy'])
                ident='%s_event_%02d'%(run.name,eid)
                # labels/evaluation arrays are separate from the deployment feature API.
                np.savez_compressed(out/'events'/(ident+'.npz'),**event,label=np.float32(label),errors=err,
                    stamps=t,direction=u,trigger=np.int64(k),recovery_index=np.int64(meta['recovery']),c_phy=np.float32(meta['c_phy']))
                event_meta.append(dict(id=ident,run_id=run.name,split=split,scene=row['scene'],**meta))
        rows.append(row)
        dump(out/'inventory_partial.json',rows)
        print(run.name,'complete',len(episodes),'usable',len(events),flush=True)
    dump(out/'inventory.json',rows);dump(out/'events.json',event_meta)
    # Historic six bags are diagnostic only; verify their topic schemas without reading truth.
    historical=[]
    for p in sorted((ROOT/'runs/map_rebuild_20261219_001').glob('[AB]_*/states.bag')):
        with rosbag.Bag(str(p)) as b: topics=list(b.get_type_and_topic_info().topics)
        historical.append(dict(run=p.parent.name,topics=topics,has_raw_imu='/sim/imu' in topics,role='development diagnostic only'))
    dump(out/'historical_six.json',historical)
    print('AUDIT COMPLETE',len(rows),len(event_meta),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--output',required=True);p.add_argument('--trigger',choices=['fixed20','adaptive'],default='fixed20');p.add_argument('--recovery-scenes-only',action='store_true');args=p.parse_args();audit(args.dataset,args.output,args.trigger,args.recovery_scenes_only)
