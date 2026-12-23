"""Offline sign/physics-label audit; no fitting or change to the correction formula."""
import argparse,json
from pathlib import Path
import numpy as np
from .data import dump

def check(data,output):
    data=Path(data);meta=json.loads((data/'events.json').read_text());rows=[]
    for m in meta:
        with np.load(data/'events'/(m['id']+'.npz'),allow_pickle=False) as z:
            actual=float(-z['errors'][int(z['trigger'])]@z['direction']);phy=float(z['c_phy']);label=float(z['label'])
            assert abs((actual-phy)-label)<1e-4
            rows.append(dict(run_id=m['run_id'],split=m['split'],needed_correction_m=actual,physical_correction_m=phy,residual_label_m=label,
                physical_wrong_sign=bool(actual*phy<0),physical_absolute_overshoot=bool(abs(phy)>abs(actual)),T_s=m['T']))
    summary={}
    for split in ('train','validation'):
        r=[x for x in rows if x['split']==split]
        if not r:continue
        actual=np.array([x['needed_correction_m'] for x in r]);phy=np.array([x['physical_correction_m'] for x in r])
        summary[split]=dict(events=len(r),mean_abs_needed_correction_m=float(np.abs(actual).mean()),mean_abs_physical_correction_m=float(np.abs(phy).mean()),physical_wrong_sign=sum(x['physical_wrong_sign']for x in r),physical_absolute_overshoot=sum(x['physical_absolute_overshoot']for x in r),max_T_s=max(x['T_s'] for x in r))
    dump(output,dict(summary=summary,events=rows,label_sign_verified=True))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--output',required=True);a=p.parse_args();check(a.data,a.output)
