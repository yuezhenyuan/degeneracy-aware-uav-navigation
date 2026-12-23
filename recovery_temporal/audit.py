"""Read-only legacy usage/performance audit. Original test payload is never touched."""
from pathlib import Path
import collections,json,time,numpy as np
from recovery_overnight.common import read,write

def audit(source,out):
    source=Path(source);out=Path(out);out.mkdir(parents=True,exist_ok=True);trials=read(source/'trials.json',[]);new=read(source/'incoming/events.json',[]);cohorts=[];used=set()
    for p in sorted((source/'snapshots').glob('*/events.json')):
        es=read(p);ids={e['run_id']for e in es};used|=ids;cs=[r for r in trials if r['cohort']==p.parent.name];dur=[r['metrics'].get('elapsed_s',r.get('seconds',0))for r in cs if r['status']=='complete']
        cohorts.append(dict(cohort=p.parent.name,split_counts=dict(collections.Counter(e['split']for e in es)),versions=dict(collections.Counter(e['estimator_version']for e in es)),trials=len(cs),mean_trial_s=float(np.mean(dur))if dur else None,run_ids=sorted(ids)))
    legacy=[r for r in trials if r['cohort']=='legacy'];result=dict(created=time.time(),old_total_trials=len(trials),legacy_trials=len(legacy),new_events=len(new),new_splits=dict(collections.Counter(e['split']for e in new)),cohorts=cohorts,not_used=[e['run_id']for e in new if e['run_id']not in used],past_gpu_telemetry='Old progress overwrites samples; no continuous historical utilization trace. Do not infer average GPU utilization from one snapshot.',bottlenecks='Old engine rebuilds normalized tensors/padding and CPU-to-GPU transfer every minibatch, evaluates CPU trajectory metrics each epoch and writes JSON/checkpoints frequently; events per trial small, serial launches leave GPU underfed. Raw bags were NOT parsed each epoch.')
    write(out/'legacy_usage_audit.json',result);return result
