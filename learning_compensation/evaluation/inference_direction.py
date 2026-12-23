"""Common-truth-mask direction metrics for ALL validation runs, offline only."""
import json
from pathlib import Path
import numpy as np
from ..runtime.direction import geometry


def direction_metrics(run, entries):
    run=Path(run);saved=run/'validation_best_position'
    report=json.loads((saved/'metrics.json').read_text())
    by_id={e['trajectory_id']:e for e in entries}
    rows=[]
    for i,row in enumerate(report['trajectories']):
        entry=by_id[row['trajectory_id']];p=Path(entry['path'])
        x=np.load(p.parent/'x.npy',mmap_mode='r',allow_pickle=False)
        gains,basis,valid=geometry(np.asarray(x[:,-1,:]))
        weak=(basis*((1-gains)*valid[:,None])[:,None,:])@basis.transpose(0,2,1)
        with np.load(p,allow_pickle=False) as z:
            desired=np.einsum('nij,njk,nk->ni',z['rotation'],weak,z['y'])
        with np.load(saved/f'{i:02d}.npz',allow_pickle=False) as z:
            actual=z['weak_residual_world'];target_norm=np.linalg.norm(desired,axis=1);actual_norm=np.linalg.norm(actual,axis=1)
            active=target_norm>.001
            abstain=active&(actual_norm<=.001)
            comparable=active&(actual_norm>.001)
            wrong=comparable&(np.einsum('ni,ni->n',actual,desired)<0)
            rows.append(dict(trajectory=row['trajectory_id'],target_active=int(active.sum()),
                comparable=int(comparable.sum()),wrong=int(wrong.sum()),abstain=int(abstain.sum()),
                projected_velocity_error_sse=float(np.square(actual[active]-desired[active]).sum()),
                position_rmse_m=row['metrics']['weak']['position_rmse_3d_m'],
                uncompensated_position_rmse_m=row['metrics']['baseline']['position_rmse_3d_m']))
    totals={k:sum(r[k]for r in rows)for k in ['target_active','comparable','wrong','abstain']}
    totals.update(wrong_percent_of_common_target_frames=100*totals['wrong']/max(1,totals['target_active']),
        wrong_percent_of_comparable_frames=100*totals['wrong']/max(1,totals['comparable']),
        abstain_percent=100*totals['abstain']/max(1,totals['target_active']),
        threshold_mps=.001,definition='wrong = projected prediction dot projected truth residual < 0; both norms > threshold',
        trajectories=rows)
    return totals
