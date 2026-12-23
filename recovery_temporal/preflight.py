"""Real-data math/gradient/causality checks and measured GPU batch/AMP/concurrency."""
import argparse,copy,json,os,subprocess,time,traceback
from pathlib import Path
import numpy as np
import torch
from recovery_overnight.common import read,write,csvwrite
from .cache import load,Cache,normalization,stages,canonicalize
from .models import build
from .train import BASE,losses

def step(model,cache,ids,c,stats,opt):
    b=cache.batch(ids);opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=c['amp']):z=model(cache.inputs(b));loss,_=losses(z,b,c,stats)
    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();return loss

def benchmark_worker(data,out,bs,amp,seconds=6):
    torch.set_num_threads(2);es=[e for e in load(data)if e['meta']['split']=='train'][:32];stats=normalization(es);cache=Cache(es,stats,'cuda');c=dict(BASE,batch_size=bs,amp=amp);model=build(c).cuda();opt=torch.optim.AdamW(model.parameters());ids=torch.arange(bs,device='cuda')%len(cache.examples)
    for _ in range(2):step(model,cache,ids,c,stats,opt)
    torch.cuda.synchronize();start=time.time();count=0
    while time.time()-start<seconds:step(model,cache,ids,c,stats,opt);count+=bs
    torch.cuda.synchronize();elapsed=time.time()-start;r=dict(batch_size=bs,amp=amp,examples_per_s=count/elapsed,seconds=elapsed,memory_mib=torch.cuda.max_memory_allocated()/1024**2,pid=os.getpid());write(out,r);return r

def checks(data,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);es=load(data);tr=[e for e in es if e['meta']['split']=='train'][:4];stats=normalization(tr);cache=Cache(tr,stats,'cuda');b=cache.batch([2,5]);checks=[]
    # Verify truth-free forward cannot access target fields, and all physical closures are exact.
    assert set(cache.inputs(b)).isdisjoint({k for k in b if k.startswith('target')})
    for method in ('B1','B2','B3','B4','B5','B6','B7'):
        c=dict(BASE,method=method);m=build(c).cuda();z=m(cache.inputs(b));loss,parts=losses(z,b,c,stats);loss.backward();grads=[p.grad for p in m.parameters()if p.grad is not None];assert grads and all(torch.isfinite(g).all()for g in grads) and sum(float(g.abs().sum())for g in grads)>0
        m.eval()
        with torch.no_grad():
            old=m(cache.inputs(b))['correction'];perturbed=dict(b)
            for key in b:
                if key.startswith('target'):perturbed[key]=b[key]+1000
            torch.testing.assert_close(old,m(cache.inputs(perturbed))['correction'])
        checks.append(dict(method=method,loss=float(loss),finite_nonzero_gradients=True,parameters=sum(p.numel()for p in m.parameters())))
    for e in tr:
        h=e['target_history_velocity'];r=e['target_recovery_velocity'];pred=float(e['target_initial'])+float(np.sum(h*e['history_dt']))+np.cumsum(r*e['recovery_dt'])-float(e['history_cp'][-1])-e['recovery_cp']
        np.testing.assert_allclose(pred,e['target_position'],atol=3e-5,rtol=3e-5)
        np.testing.assert_allclose(e['target_recovery_post']-e['target_recovery_pre']+e['dv'],0,atol=2e-5)
        # Flipping the arbitrary weak axis and every projected scalar leaves world correction unchanged.
        c=float(pred[-1]);np.testing.assert_allclose(c*e['direction'],(-c)*(-e['direction']))
        flip=copy.deepcopy(e);flip['direction']*=-1;flip['context'][1:]*=-1;flip['recovery'][:,[23,24,26]]*=-1
        for key in ('history_cp','recovery_cp','dv','dp')+tuple(k for k in flip if k.startswith('target')):flip[key]*=-1
        restored=canonicalize(flip)
        for key in ('history','recovery','context','direction','history_cp','target_history_velocity'):np.testing.assert_equal(restored[key],e[key])
        ss=stages(e);e2=copy.deepcopy(e);e2['recovery'][15:]+=100;e2['dv'][15:]+=5;e2['dp'][15:]+=7
        for i in (0,1):
            s2=stages(e2)[i]
            for key in ('history','recovery','context'):np.testing.assert_equal(ss[i][key],s2[key])
    write(out/'functional_checks.json',dict(passed=True,methods=checks,closure=True,recovery_jump_identity=True,prefix_future_perturbation=True,truth_input_perturbation=True,axis_world_identity=True,axis_model_note='Direction is canonicalized before feature construction; no claim of raw network sign equivariance'))
    return checks

def run(data,out):
    out=Path(out);checks(data,out);rows=[]
    for amp in (False,True):
        for bs in (8,16,32,64,128):
            try:rows.append(benchmark_worker(data,out/('bench_%d_%s.json'%(bs,amp)),bs,amp,2))
            except torch.cuda.OutOfMemoryError:rows.append(dict(batch_size=bs,amp=amp,error='OOM'));torch.cuda.empty_cache();break
    csvwrite(out/'batch_amp_benchmark.csv',rows);best=max([r for r in rows if 'error'not in r],key=lambda r:r['examples_per_s'])
    # Separate processes include their own data cache; wall-clock steady training window is measured.
    concurrency=[]
    for n in (2,4,8):
        jobs=[];start=time.time()
        for i in range(n):
            dest=out/('parallel_%d_%d.json'%(n,i));cmd=[os.sys.executable,'-m','recovery_temporal.preflight','--data',str(data),'--out',str(dest),'--worker','--batch',str(best['batch_size'])]
            if best['amp']:cmd+=['--amp']
            f=(out/('parallel_%d_%d.log'%(n,i))).open('w');jobs.append((subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT),dest,f))
        results=[]
        for p,d,f in jobs:
            try:p.wait(timeout=120)
            except subprocess.TimeoutExpired:p.terminate();p.wait()
            f.close()
            if p.returncode==0:results.append(read(d))
        concurrency.append(dict(concurrency=n,successful=len(results),aggregate_examples_per_s=sum(r['examples_per_s']for r in results),wall_seconds=time.time()-start,aggregate_memory_mib=sum(r['memory_mib']for r in results)))
    csvwrite(out/'concurrency_benchmark.csv',concurrency);valid=[r for r in concurrency if r['successful']==r['concurrency']];peak=max([r['aggregate_examples_per_s']for r in valid]+[0]);choice=min([r for r in valid if r['aggregate_examples_per_s']>=.95*peak],key=lambda r:r['concurrency'])if valid else dict(concurrency=2)
    write(out/'recommended.json',dict(batch_size=best['batch_size'],amp=best['amp'],max_concurrency=choice['concurrency'],start_concurrency=2,selection='Measured steady-window examples/s. Startup overhead also recorded. Training repeats this cache per worker; model not enlarged just to occupy GPU.'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--worker',action='store_true');p.add_argument('--batch',type=int,default=32);p.add_argument('--amp',action='store_true');a=p.parse_args()
    if a.worker:benchmark_worker(a.data,a.out,a.batch,a.amp)
    else:run(a.data,a.out)
