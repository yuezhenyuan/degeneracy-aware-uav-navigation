"""Verify/finalize generated event cache, including the historical audit angle unit.

Only writes files inside the independently generated cache; originals stay read-only.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .data import dump,vec

def finalize(dataset,cache):
    import rosbag
    from learning_compensation.data.ros_messages import audit_values
    cache=Path(cache);meta=json.loads((cache/'events.json').read_text());by_run={}
    for m in meta:by_run.setdefault(m['run_id'],[]).append(m)
    verified=[]
    for run,events in by_run.items():
        root=Path(dataset)/'runs'/run
        accepted=[p for p in sorted(root.glob('attempt_*')) if (p/'complete.json').exists() and json.loads((p/'complete.json').read_text()).get('status')=='accepted']
        p=accepted[-1];spec=json.loads((p/'spec.json').read_text());a=[]
        with rosbag.Bag(str(p/'sensors.bag')) as bag:
            for _,msg,_ in bag.read_messages(topics=[spec['config']['topics']['audit']]):
                d=audit_values(msg);d['stamp']=msg.header.stamp.to_sec();a.append(d)
        t=np.array([r['stamp'] for r in a]);angles=vec(a,'post_euler_')/57.3
        for m in events:
            path=cache/'events'/(m['id']+'.npz')
            with np.load(path,allow_pickle=False) as z:e={k:z[k] for k in z.files}
            target=e['history_time'].astype(float)+t[m['start']]
            right=np.searchsorted(t,target);right=np.clip(right,1,len(t)-1)
            left=right-1;idx=np.where(abs(t[left]-target)<abs(t[right]-target),left,right)
            if np.max(abs(t[idx]-target))>1e-4:raise ValueError('History alignment failed')
            rot=Rotation.from_euler('xyz',angles[idx]);delta=np.zeros((len(idx),3));delta[1:]=(rot[:-1].inv()*rot[1:]).as_rotvec()
            e['history'][:,9:12]=delta
            np.savez_compressed(path,**e)
            verified.append(dict(id=m['id'],angle_unit='audit_angle/57.3 radians',latest_input_stamp=m['trigger_stamp'],sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    dump(cache/'feature_contract_verified.json',verified)
    print('Verified event cache',len(verified),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--cache',required=True);a=p.parse_args();finalize(a.dataset,a.cache)
