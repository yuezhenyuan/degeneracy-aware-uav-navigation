"""Metadata-only leakage and coverage checks, including sealed test specifications."""
import argparse,collections,hashlib,json
from pathlib import Path
from .data import dump

def audit(dataset,output):
    rows=[];groups={}
    for run in sorted((Path(dataset)/'runs').iterdir()):
        p=sorted(run.glob('attempt_*/spec.json'))[-1];s=json.loads(p.read_text());r=s['run']
        key=hashlib.sha256(json.dumps(dict(scene=r['scene'],motion=r['motion']),sort_keys=True).encode()).hexdigest()
        groups.setdefault(key,set()).add(r['split'])
        rows.append(dict(run_id=run.name,split=r['split'],scene=r['scene']['kind'],motion_group_sha256=key,
            noise_profile=r['noise']['profile'],imu_seed=r['noise']['seed'],bias_seed=r['noise']['bias_seed'],
            speed_mps=r['motion']['speed_mps'],heading_degrees=r['motion']['heading_degrees']))
    conflicts=[k for k,v in groups.items() if len(v)>1]
    if conflicts:raise ValueError('Repeated complete motion configuration across splits')
    dump(output,dict(rows=rows,motion_groups=len(groups),cross_split_conflicts=conflicts,test_access='specification only; no payload'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--output',required=True);a=p.parse_args();audit(a.dataset,a.output)
