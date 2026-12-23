"""Complete inventory reusing verified metadata; scan-only audit avoids duplicate IMU decoding."""
import argparse,json
from pathlib import Path
import numpy as np
from .data import ROOT,dump,vec,states,detect_episodes,find_trigger

def inventory(dataset,root):
    import rosbag
    from learning_compensation.data.ros_messages import audit_values
    root=Path(root);out=root/'data';out.mkdir(exist_ok=False)
    existing=json.loads((root/'adaptive_partial_unused/inventory_partial.json').read_text())
    previous={r['run_id']:r for r in existing};rows=[]
    for run in sorted((Path(dataset)/'runs').iterdir()):
        if run.name in previous:rows.append(previous[run.name]);continue
        ps=sorted(run.glob('attempt_*'));p=[p for p in ps if (p/'complete.json').exists() and json.loads((p/'complete.json').read_text()).get('status')=='accepted'][-1]
        spec=json.loads((p/'spec.json').read_text());bag=p/'sensors.bag';split=spec['run']['split']
        row=dict(run_id=run.name,split=split,scene=spec['run']['scene']['kind'],bag_bytes=bag.stat().st_size,accepted=True)
        if split=='test':row['payload']='sealed';rows.append(row);continue
        a=[]
        with rosbag.Bag(str(bag)) as b:
            info=b.get_type_and_topic_info().topics
            row['topics']={k:dict(count=v.message_count,type=v.msg_type) for k,v in info.items()}
            for _,m,_ in b.read_messages(topics=[spec['config']['topics']['audit']]):
                d=audit_values(m);d['stamp']=m.header.stamp.to_sec();a.append(d)
        t=np.array([r['stamp'] for r in a]);s,valid,gains=states(a)
        episodes,rejected=detect_episodes(t,s,valid,vec(a,'scan_weak_world_'))
        usable=0
        for e in episodes:
            j=e['recovery'];end=min(j+60,len(a));u=np.array(e['direction'])
            dv=(vec(a[j:end],'post_velocity_')-vec(a[j:end],'pre_velocity_'))@u
            dp=(vec(a[j:end],'post_position_')-vec(a[j:end],'pre_position_'))@u
            n,_=find_trigger(t[j:end],s[j:end],valid[j:end],gains[j:end],dv,dp,e['T'])
            if n is not None and e['max_direction_change_deg']<=30 and np.max(np.diff(t[e['start']:j+n]))<=.15:usable+=1
        row.update(complete_events=len(episodes),usable_events=usable,audit_frames=len(a),audit_fields=sorted(a[0]),imu_frames=info[spec['config']['topics']['imu']].message_count,adaptive_count_scope='trigger and scan checks; full IMU availability verified in fixed20 extraction',algorithm_sha=spec['provenance']['estimator']['source_sha256'])
        rows.append(row);print(run.name,len(episodes),usable,flush=True)
    dump(out/'inventory.json',rows)
    historical=[]
    for p in sorted((ROOT/'runs/map_rebuild_20261219_001').glob('[AB]_*/states.bag')):
        with rosbag.Bag(str(p)) as b:topics=list(b.get_type_and_topic_info().topics)
        historical.append(dict(run=p.parent.name,topics=topics,has_raw_imu='/sim/imu' in topics,role='development diagnostic only'))
    dump(out/'historical_six.json',historical)
    print('INVENTORY COMPLETE',len(rows),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--root',required=True);a=p.parse_args();inventory(a.dataset,a.root)
