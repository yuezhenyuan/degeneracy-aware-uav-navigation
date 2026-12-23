"""Trajectory-isolated preliminary comparison; no test data. One event per trajectory."""
import argparse,json,random,time,hashlib
from pathlib import Path
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from .data import dump
from .models import CrossTransformer,ResidualMLP

FEATURES=('history','recovery','context')

def load_events(root,split):
    meta=json.loads((Path(root)/'events.json').read_text());selected=[m for m in meta if m['split']==split]
    # Do not multiply apparent sample size with near-duplicate episodes from one flight.
    seen=set();result=[]
    for m in selected:
        if m['run_id'] in seen:continue
        seen.add(m['run_id'])
        with np.load(Path(root)/'events'/(m['id']+'.npz'),allow_pickle=False) as z:e={k:z[k].copy() for k in z.files}
        e['meta']=m;result.append(e)
    return result

def fit_normalization(events):
    stats={}
    for key in FEATURES:
        arrays=[e[key].reshape(-1,e[key].shape[-1]) for e in events]
        x=np.concatenate(arrays);stats[key]=dict(mean=x.mean(0).tolist(),std=np.maximum(x.std(0),1e-4).tolist())
    return stats

def batch(events,stats,device):
    out={}
    for key in FEATURES:
        mu=np.array(stats[key]['mean']);sd=np.array(stats[key]['std'])
        values=[torch.tensor((e[key]-mu)/sd,dtype=torch.float32) for e in events]
        out[key]=(torch.stack(values) if key=='context' else pad_sequence(values,batch_first=True)).to(device)
    for key in ('history','recovery'):
        lengths=torch.tensor([len(e[key]) for e in events],device=device)
        out[key+'_mask']=torch.arange(out[key].shape[1],device=device)[None,:]>=lengths[:,None]
        out[key+'_time']=pad_sequence([torch.tensor(e[key+'_time']) for e in events],batch_first=True).to(device)
    return out

def metrics(e,c):
    err=e['errors'].copy();k=int(e['trigger']);j=int(e['recovery_index']);u=e['direction'];before=float(err[k]@u)
    err[k:]+=c*u
    norm=np.linalg.norm(err,axis=1)
    # Overshoot: a signed weak error crossing zero at the actual trigger.
    return dict(full_rmse=float(np.sqrt(np.mean(norm**2))),recovery_rmse=float(np.sqrt(np.mean(norm[j:]**2))),endpoint=float(norm[-1]),
        trigger_error=float(norm[k]),overshoot=bool(before*(before+c)<0 and abs(before+c)>1e-3),correction=float(c))

@torch.no_grad()
def evaluate(model,events,stats,device):
    model.eval();pred=[]
    for i in range(0,len(events),16):pred.extend(model(batch(events[i:i+16],stats,device)).cpu().tolist())
    return pred

def run(data,output,epochs=100,seed=7,device='cuda',preflight=False):
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.set_num_threads(4)
    train=load_events(data,'train');val=load_events(data,'validation')
    if not train or not val:raise ValueError('No train or validation recovery events')
    if not preflight and (len(train)<20 or len(val)<5):
        raise ValueError('Insufficient independent events: need >=20 train and >=5 validation; use --preflight only')
    assert not ({e['meta']['run_id'] for e in train}&{e['meta']['run_id'] for e in val})
    stats=fit_normalization(train);dump(out/'normalization.json',stats)
    cfg=dict(seed=seed,epochs=epochs,batch_size=8,optimizer='AdamW',learning_rate=.001,weight_decay=.01,gradient_clip=1.,loss='Huber(delta=1 metre)',d_model=32,num_heads=4,num_layers=2,dropout=.1,history_frequency_hz=10,max_history_seconds=60,train_events=len(train),validation_events=len(val),device=device,test_used=False,trigger='fixed 20 recovery scans, predeclared from previous physics study',select_by='validation recovery-position RMSE',early_stopping=False)
    dump(out/'configuration.json',cfg)
    import platform
    dump(out/'environment.json',dict(python=platform.python_version(),torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0) if device.startswith('cuda') else None))
    dump(out/'source_hashes.json',{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')})
    dump(out/'split.json',{s:[e['meta']['run_id'] for e in es] for s,es in [('train',train),('validation',val)]})
    results={};latencies={};functional={}
    for kind,cls in [('C',ResidualMLP),('D',CrossTransformer)]:
        torch.manual_seed(seed);np.random.seed(seed)
        model=cls().to(device);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
        b=batch(train[:min(4,len(train))],stats,device)
        target=torch.tensor([float(e['label']) for e in train[:min(4,len(train))]],device=device)
        pred=model(b);loss=torch.nn.functional.huber_loss(pred,target,delta=1.);loss.backward()
        grads=[p.grad for p in model.parameters() if p.grad is not None]
        assert all(torch.isfinite(g).all() for g in grads) and sum(float(g.abs().sum()) for g in grads)>0
        functional[kind]=dict(history=list(b['history'].shape),recovery=list(b['recovery'].shape),output=list(pred.shape),loss=float(loss),finite_nonzero_gradients=True,parameters=sum(p.numel() for p in model.parameters()),)
        opt.zero_grad(set_to_none=True)
        if preflight:
            model.eval();one=batch(val[:1],stats,device)
            with torch.no_grad():
                sample=model(one)
                assert torch.isfinite(sample).all()
                functional[kind]['real_validation_forward_finite']=True
                for _ in range(5):model(one)
                if device.startswith('cuda'):torch.cuda.synchronize()
                start=time.perf_counter()
                for _ in range(50):model(one)
                if device.startswith('cuda'):torch.cuda.synchronize()
            functional[kind]['inference_ms']=(time.perf_counter()-start)*20
            continue
        best=float('inf');logs=[]
        for epoch in range(1,(1 if preflight else epochs)+1):
            start=time.perf_counter();model.train();order=np.random.permutation(len(train));losses=[]
            for offset in range(0,len(train),8):
                es=[train[i] for i in order[offset:offset+8]];x=batch(es,stats,device);y=torch.tensor([float(e['label']) for e in es],device=device)
                opt.zero_grad(set_to_none=True);pred=model(x);loss=torch.nn.functional.huber_loss(pred,y,delta=1.)
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();losses.append(float(loss))
            preds=evaluate(model,val,stats,device)
            score=float(np.mean([metrics(e,float(e['c_phy'])+p)['recovery_rmse'] for e,p in zip(val,preds)]))
            row=dict(epoch=epoch,loss=float(np.mean(losses)),validation_recovery_rmse=score,seconds=time.perf_counter()-start);logs.append(row)
            if score<best:
                best=score;torch.save(dict(model=model.state_dict(),epoch=epoch,normalization=stats,config=cfg),out/(kind+'_best.pt'))
            if epoch%10==0 or epoch==1:print(kind,row,flush=True)
        dump(out/(kind+'_training.json'),logs)
        checkpoint=torch.load(out/(kind+'_best.pt'),map_location=device,weights_only=False);model.load_state_dict(checkpoint['model']);model.eval()
        predictions=evaluate(model,val,stats,device);results[kind]=predictions
        one=batch(val[:1],stats,device)
        with torch.no_grad():
            for _ in range(10):model(one)
            if device.startswith('cuda'):torch.cuda.synchronize()
            start=time.perf_counter()
            for _ in range(100):model(one)
            if device.startswith('cuda'):torch.cuda.synchronize()
        latencies[kind]=dict(milliseconds=(time.perf_counter()-start)*10,parameters=sum(p.numel() for p in model.parameters()),best_epoch=checkpoint['epoch'])
    if preflight:
        dump(out/'functional_checks.json',functional)
        dump(out/'status.json',dict(mode='functional validation only',trained=False,test_used=False))
        print(json.dumps(functional,indent=2),flush=True)
        return
    rows=[]
    for i,e in enumerate(val):
        for method,c in [('A',0.),('B',float(e['c_phy'])),('C',float(e['c_phy'])+results['C'][i]),('D',float(e['c_phy'])+results['D'][i])]:
            rows.append(dict(run_id=e['meta']['run_id'],method=method,label=float(e['label']),trigger_frames=e['meta']['trigger_frames'],**metrics(e,c)))
    dump(out/'results.json',rows);dump(out/'functional_checks.json',functional);dump(out/'complexity.json',latencies)
    summarize(out,rows,val,results)

def summarize(out,rows,events,predictions):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    summary={}
    for method in 'ABCD':
        selected=[r for r in rows if r['method']==method]
        summary[method]={k:float(np.mean([r[k] for r in selected])) for k in ('full_rmse','recovery_rmse','endpoint','overshoot')}
        summary[method]['worse_than_physics']=sum(r['recovery_rmse']>next(b['recovery_rmse'] for b in rows if b['run_id']==r['run_id'] and b['method']=='B') for r in selected)
    b=summary['B']['recovery_rmse']
    for method in summary:summary[method]['improvement_over_B_percent']=100*(b-summary[method]['recovery_rmse'])/b
    dump(out/'summary.json',summary)
    fig,axs=plt.subplots(1,3,figsize=(13,4))
    for ax,key,label in zip(axs,['recovery_rmse','full_rmse','endpoint'],['Post-recovery position RMSE (m)','Whole-flight position RMSE (m)','Endpoint error (m)']):
        ax.bar(list('ABCD'),[summary[m][key] for m in 'ABCD'],color=['#aaa','#e6a23c','#4e9e72','#4676b8']);ax.set_ylabel(label);ax.grid(axis='y',alpha=.25)
    fig.tight_layout();fig.savefig(out/'comparison.png',dpi=180);plt.close(fig)
    n=len(events);fig,axs=plt.subplots(n,1,figsize=(10,max(3,n*2.1)),squeeze=False)
    for ax,e in zip(axs[:,0],events):
        t=e['stamps']-e['stamps'][0];k=int(e['trigger']);u=e['direction']
        for method in 'ABCD':
            row=next(r for r in rows if r['run_id']==e['meta']['run_id'] and r['method']==method)
            err=e['errors'].copy();err[k:]+=row['correction']*u
            ax.plot(t,np.linalg.norm(err,axis=1),label=method,lw=1)
        ax.axvline(t[k],ls=':',color='black');ax.set_title(e['meta']['run_id'],fontsize=9);ax.set_ylabel('Error (m)');ax.grid(alpha=.2)
    axs[0,0].legend(ncol=4);axs[-1,0].set_xlabel('Time (s)');fig.tight_layout();fig.savefig(out/'all_validation_curves.png',dpi=160);plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--output',required=True);p.add_argument('--epochs',type=int,default=100);p.add_argument('--seed',type=int,default=7);p.add_argument('--device',default='cuda');p.add_argument('--preflight',action='store_true');a=p.parse_args();run(a.data,a.output,a.epochs,a.seed,a.device,a.preflight)
