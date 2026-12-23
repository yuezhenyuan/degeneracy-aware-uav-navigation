"""Common offline metric definitions; truth is used only here and for labels."""
from pathlib import Path
import numpy as np
import torch
from recovery_overnight.common import write,csvwrite

METHODS={'A0':(), 'A1':(20,), 'A2':(10,), 'A3':(15,), 'A4':(20,), 'A5':(10,15,20),'A6':(15,20)}

def physical(e,n):return .5*float(e['context'][0])*float(np.sum(e['dv'][:n],dtype=np.float64))-float(np.sum(e['dp'][:n],dtype=np.float64))

def measure(e,corrections,method):
    error=e['errors'].astype(float).copy();j=int(e['recovery_index']);u=e['direction'].astype(float);ks={n:j+n-1 for n in (10,15,20)};applied=np.zeros(len(error))
    for n,c in sorted(corrections.items()):applied[ks[n]:]=float(c) # REPLACE cumulative offset, never re-add.
    error+=applied[:,None]*u;n=np.linalg.norm(error,axis=1);k=ks[20];raw=e['errors'];phy=raw.astype(float).copy();phy[k:]+=physical(e,20)*u
    rec=np.sqrt(np.mean(n[j:]**2));pbase=np.sqrt(np.mean(np.sum(phy[j:]**2,axis=1)))
    return dict(run_id=e['meta']['run_id'],split=e['meta']['split'],scene=e['meta']['scene'],method=method,recovery_rmse=float(rec),trigger_rmse=float(np.sqrt(np.mean(n[k:]**2))),full_rmse=float(np.sqrt(np.mean(n**2))),endpoint=float(n[-1]),worst_error=float(n.max()),waiting_rmse=float(np.sqrt(np.mean(n[j:k]**2))),waiting_mse_contribution=float(np.sum(n[j:k]**2)/(len(n)-j)),post_mse_contribution=float(np.sum(n[k:]**2)/(len(n)-j)),worse_than_physics=bool(rec>pbase+1e-8),physical_rmse=float(pbase),overcorrection=bool(float(raw[k]@u)*float(error[k]@u)<0),correction20=float(applied[-1]),trigger_stamp=float(e['stamps'][min(ks[n]for n in corrections)]if corrections else e['stamps'][j]))

def summary(rows):
    keys=('recovery_rmse','trigger_rmse','full_rmse','endpoint','waiting_rmse','waiting_mse_contribution','post_mse_contribution')
    result={k:float(np.mean([r[k]for r in rows]))for k in keys};result.update(count=len(rows),worse_count=sum(r['worse_than_physics']for r in rows),overcorrection_ratio=float(np.mean([r['overcorrection']for r in rows])),worst_trajectory=max(r['recovery_rmse']for r in rows),worst_position_error=max(r['worst_error']for r in rows))
    base=float(np.mean([r['physical_rmse']for r in rows]));result['improvement_over_physics_percent']=100*(base-result['recovery_rmse'])/max(base,1e-8)
    result['scenes']={s:{k:float(np.mean([r[k]for r in rows if r['scene']==s]))for k in keys}for s in {r['scene']for r in rows}}
    return result

def diagnostic(events,out):
    rows=[]
    for e in events:
        for method,stages in METHODS.items():rows.append(measure(e,{n:physical(e,n)for n in stages},method))
        j=int(e['recovery_index']);k=j+19;axis=e['errors'][k:]@e['direction'];c=-float(axis.mean())
        row=measure(e,{20:c},'ORACLE20_WEAK');row['oracle_correction']=c;rows.append(row)
        # Unrestricted world constant shift is a separate, less realistic 3D lower bound.
        err=e['errors'].astype(float).copy();err[k:]-=err[k:].mean(0);norm=np.linalg.norm(err,axis=1)
        rows.append(dict(measure(e,{},'ORACLE20_3D'),recovery_rmse=float(np.sqrt(np.mean(norm[j:]**2))),trigger_rmse=float(np.sqrt(np.mean(norm[k:]**2))),full_rmse=float(np.sqrt(np.mean(norm**2))),endpoint=float(norm[-1]),worst_error=float(norm.max()),post_mse_contribution=float(np.sum(norm[k:]**2)/(len(norm)-j)),overcorrection=bool(float(e['errors'][k]@e['direction'])*float(err[k]@e['direction'])<0),worse_than_physics=bool(np.sqrt(np.mean(norm[j:]**2))>rows[-1]['physical_rmse']),oracle_only=True))
    csvwrite(Path(out)/'physical_diagnostic_per_trajectory.csv',rows)
    sums={m:summary([r for r in rows if r['method']==m])for m in {r['method']for r in rows}}
    write(Path(out)/'physical_diagnostic.json',dict(methods=sums,notes='A1 equals A4: previous baseline already uses fixed20. Oracle uses truth ONLY as offline lower bound; weak-axis and unrestricted3D bounds distinguished. Waiting errors cannot be undone by a later constant shift.'))
    return sums

class PositionObjective:
    """GPU analytic trajectory RMSE, avoiding CPU arrays every epoch."""
    def __init__(self,events,device):
        self.device=device;self.base=[];self.count=[];self.coeff=[]
        for e in events:
            j=int(e['recovery_index']);error=e['errors'][j:].astype(float);u=e['direction'];coeff=[]
            for a,b in [(9,14),(14,19),(19,len(error))]:
                seg=error[a:b];coeff.append([len(seg),float((seg@u).sum())])
            self.base.append(np.sum(error**2));self.count.append(len(error));self.coeff.append(coeff)
        self.base=torch.tensor(self.base,dtype=torch.float32,device=device);self.count=torch.tensor(self.count,device=device);self.coeff=torch.tensor(self.coeff,dtype=torch.float32,device=device)
    def values(self,pred,staged):
        c=pred.reshape(-1,3)
        if not staged:c=torch.stack([torch.zeros_like(c[:,2]),torch.zeros_like(c[:,2]),c[:,2]],1)
        s=self.base+(self.coeff[:,:,0]*c.square()+2*self.coeff[:,:,1]*c).sum(1)
        return(s.clamp_min(0)/self.count).sqrt()
