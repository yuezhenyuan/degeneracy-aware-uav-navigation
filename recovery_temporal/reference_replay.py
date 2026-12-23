"""Offline DARD-Nav replay, Python 3 + numpy. One CSV per event.
python3 dard_replay.py event1.csv event2.csv > scores.csv
Required CSV columns: t,T,dv,dp,ex,ey,ez,ux,uy,uz
Start at first RECOVERING/HEALTHY scan after weak period; end at flight end.
t: actual scan seconds, T: fixed degraded duration in seconds.
dv,dp: signed weak-axis velocity and position posterior MINUS prior increments
of the SAME scan, projected on fixed unit u in world axes (not cumulative).
u from prior weak geometry ONLY. e = p_est - p_true, aligned world meters.
Optional net20: signed learned residual in meters on row 20 only (causal).
Use one estimator version and split per invocation. Offline only; no ROS writes.
"""
import sys,csv
import numpy as np

def plans(T,dv,dp,net=None):
    if not np.isfinite(T) or T<=0: raise ValueError('invalid duration')
    c=.5*T*np.cumsum(dv[:20])-np.cumsum(dp[:20])
    if len(c)!=20 or not np.isfinite(c).all(): raise ValueError('bad recovery')
    out={'raw':{}}
    for seq in [(10,),(15,),(20,),(10,15,20),(15,20)]:
        z={i:c[i-1] for i in seq}
        key='phy_'+'_'.join(map(str,seq))
        out[key]=z
        if net is not None and seq[-1]==20:
            if not np.isfinite(net): raise ValueError('bad residual')
            out[key+'_net']=dict(z)
            out[key+'_net'][20]+=net
    return out

def offsets(n,z):
    a=np.zeros(n)
    for i in sorted(z): a[i-1:]=z[i]  # replace, never add two cumulative estimates
    return a

def score(e,u,z):
    a=offsets(len(e),z)
    sq=np.sum((e+a[:,None]*u)**2,axis=1)
    return [np.sqrt(sq.mean()),np.sqrt(sq[19:].mean()),np.sqrt(sq[-1]),
            np.sqrt(sq[:19].sum()/len(e)),np.max(np.abs(np.diff(np.r_[0.,a])))]

def run(path):
    with open(path,encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    def col(k): return np.array([float(r[k]) for r in rows])
    t=col('t')
    if len(t)<20 or not np.isfinite(t).all() or np.any(np.diff(t)<=0) or np.any(np.diff(t)>.15+1e-8):
        raise ValueError('check length/timestamps')
    u=np.column_stack([col('u'+k) for k in 'xyz'])
    if not np.allclose(u,u[0],atol=1e-6) or not np.isclose(np.linalg.norm(u[0]),1):
        raise ValueError('need fixed unit axis')
    if not np.allclose(col('T'),col('T')[0]): raise ValueError('duration changed')
    net=rows[19].get('net20','')
    p=plans(col('T')[0],col('dv'),col('dp'),float(net) if net else None)
    e=np.column_stack([col('e'+k) for k in 'xyz'])
    if not np.isfinite(e).all(): raise ValueError('invalid scoring data')
    # Diagnostic lower bound: even the best possible constant shift at scan 20
    # cannot undo waiting errors. Truth used only in scoring, never in plans.
    oracle={20:-np.mean(e[19:]@u[0])}
    floor=score(e,u[0],oracle)[0]
    return {k:score(e,u[0],v)+[floor] for k,v in p.items()}

def test():
    d=np.arange(1.,31)/100
    p=plans(10,d,-d,.1)
    e=np.arange(90.).reshape(-1,3)/100
    u=np.array([1.,0.,0.])
    for k,v in p.items():
        flipped=plans(10,-d,d,-.1)[k]
        np.testing.assert_allclose(score(e,u,v),score(e,-u,flipped))
        for n in [9,10,14,15,19,20]:
            x=d.copy()
            x[n:]+=1
            q=plans(10,x,-x,9 if n<20 else .1)
            np.testing.assert_allclose(offsets(30,v)[:n],offsets(30,q[k])[:n])
    for suffix in ('','_net'):
        np.testing.assert_allclose(offsets(30,p['phy_20'+suffix])[19:],
                                   offsets(30,p['phy_10_15_20'+suffix])[19:])
    print('PASS: sign, future perturbation, final offset replacement')

if __name__=='__main__':
    if sys.argv[1:]==['--test']: test(); sys.exit()
    if len(sys.argv)<2: sys.exit(__doc__)
    w=csv.writer(sys.stdout)
    w.writerow(['flight','method','recovery_rmse','from20_rmse','end','first19_contribution_rmse','max_step','oracle_fixed20_floor'])
    failed=False
    for path in sys.argv[1:]:
        try:
            for k,m in run(path).items(): w.writerow([path,k,*m])
        except (ValueError,KeyError,OSError) as err:
            print(path,err,file=sys.stderr)
            failed=True
    sys.exit(int(failed))
