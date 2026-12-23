"""Train/internal-development only. Independent review is a separate fixed-epoch API."""
import copy,hashlib,json,math,random,time
from pathlib import Path
import numpy as np
import torch
from recovery_learning.training import fit_normalization,batch
from .common import read,write,sha,stopped
from .models import build

BASE=dict(architecture='cross',d_model=32,num_heads=4,num_layers=2,dropout=.1,learning_rate=.001,weight_decay=.01,batch_size=8,huber_delta=1.,direction_weight=0.,balanced=False,amplitude_weight=False,dual=False,confidence=False,pure=False,history_seconds=60,max_epochs=200,patience=25,deadzone_m=.03,seed=7)

def canonical(e):
    e={k:v.copy()if isinstance(v,np.ndarray)else copy.deepcopy(v)for k,v in e.items()}
    u=e['direction'];s=1. if u[np.argmax(abs(u))]>=0 else-1.
    e['direction']*=s;e['context'][1:]*=s;e['recovery'][:,[23,24,26]]*=s;e['c_phy']=np.array(float(e['c_phy'])*s);e['label']=np.array(float(e['label'])*s)
    return e

def load(root,split=None):
    root=Path(root);index=read(root/'events.json',[]);events=[];seen=set()
    for m in index:
        if split is not None and m['split']!=split:continue
        if m['split']=='test':raise ValueError('Test payload is sealed')
        if m['run_id']in seen:continue
        seen.add(m['run_id']);p=root/'events'/(m['id']+'.npz')
        if m.get('feature_sha256')and sha(p)!=m['feature_sha256']:raise ValueError('Feature hash mismatch')
        with np.load(p,allow_pickle=False)as z:e={k:z[k].copy()for k in z.files}
        e['meta']=m;events.append(canonical(e))
    return events

def internal_split(events):
    by={}
    for e in events:
        group=e['meta'].get('group_id',e['meta']['run_id']);by.setdefault(e['meta']['scene'],{}).setdefault(group,[]).append(e)
    train=[];dev=[]
    for scene,groups in by.items():
        keys=sorted(groups,key=lambda k:hashlib.sha256(('dard44-dev7'+k).encode()).hexdigest());n=max(1,round(len(keys)*.2))
        for i,k in enumerate(keys):(dev if i<n else train).extend(groups[k])
    return train,dev

def cropped(e,c):
    e=dict(e);end=float(e['history_time'][-1]);keep=e['history_time']>=end-c['history_seconds']
    e['history']=e['history'][keep];e['history_time']=e['history_time'][keep]
    if c.get('pure'):
        e['context']=e['context'].copy();e['context'][1]=0;e['recovery']=e['recovery'].copy();e['recovery'][:,26]=0
    return e

def target(e,c):return float(e['label'])+(float(e['c_phy'])if c.get('pure')else 0.)
def correction(e,p,c):return p+(0. if c.get('pure')else float(e['c_phy']))

def criterion(pred,y,c,model):
    huber=torch.nn.functional.huber_loss(pred,y,reduction='none',delta=c['huber_delta'])
    if c.get('amplitude_weight'):
        weight=(y.abs()/(c['amplitude_scale_m']+1e-6)).clamp(.5,3.);huber=huber*weight
    loss=huber.mean();mask=(y.abs()>c['deadzone_m']).float();continuous=(y.abs()-c['deadzone_m']).clamp_min(0)/(y.abs()+.1)
    if c.get('direction_weight',0)>0:
        direction=torch.nn.functional.softplus(-y.sign()*pred/.1)*continuous
        loss=loss+c['direction_weight']*direction.mean()
    if c.get('dual'):
        bce=torch.nn.functional.binary_cross_entropy_with_logits(model.logit,(y>0).float(),reduction='none')
        loss=loss+.1*(bce*mask).sum()/mask.sum().clamp_min(1)
    return loss

@torch.no_grad()
def _predict(model,events,stats,c,device='cuda'):
    model.eval();values=[];gates=[]
    # Consistent fixed seed: MC uncertainty depends only on prefix features, never on labels.
    for i in range(0,len(events),16):
        es=events[i:i+16];b=batch(es,stats,device)
        if c.get('confidence'):
            model.train();samples=torch.stack([model(b)for _ in range(8)]);model.eval();mu=samples.mean(0);sd=samples.std(0)
            gate=(mu.abs()/(mu.abs()+2*sd+.05)).clamp(0,1);p=mu*gate
        else:p=model(b);gate=torch.ones_like(p)
        values.extend(p.cpu().tolist());gates.extend(gate.cpu().tolist())
    return values,gates

def predict(model,events,stats,c,device='cuda'):
    devices=[torch.cuda.current_device()] if str(device).startswith('cuda') else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(int(c.get('inference_seed',1707)))
        return _predict(model,events,stats,c,device)

def metrics(e,corr,pred=None,deadzone=.03):
    error=e['errors'].copy();j=int(e['recovery_index']);k=int(e['trigger']);u=e['direction'];initial=float(error[k]@u)
    error[k:]+=corr*u;n=np.linalg.norm(error,axis=1);end=float(n[-1]);post=error[k:]@u
    label=float(e['label']);direction=None if abs(label)<=deadzone or pred is None else bool(label*pred>0)
    baseline=np.linalg.norm(e['errors'][j:],axis=1);physical=e['errors'].copy();physical[k:]+=float(e['c_phy'])*u
    phy_rmse=float(np.sqrt(np.mean(np.sum(physical[j:]**2,axis=1))))
    return dict(run_id=e['meta']['run_id'],scene=e['meta']['scene'],recovery_rmse=float(np.sqrt(np.mean(n[j:]**2))),trigger_rmse=float(np.sqrt(np.mean(n[k:]**2))),full_rmse=float(np.sqrt(np.mean(n**2))),endpoint=end,max_position_error=float(n.max()),physical_rmse=phy_rmse,worse_than_physics=bool(np.sqrt(np.mean(n[j:]**2))>phy_rmse+1e-9),direction_correct=direction,overshoot=bool(initial*(initial+corr)<0 and abs(initial+corr)>.001),overshoot_m=abs(initial+corr)if initial*(initial+corr)<0 else 0.,correction=float(corr),network_residual=None if pred is None else float(pred),label=label,trigger_stamp=float(e['stamps'][k]))

def aggregate(rows):
    if not rows:return{}
    result={key:float(np.mean([r[key]for r in rows]))for key in ('recovery_rmse','trigger_rmse','full_rmse','endpoint','overshoot','overshoot_m')}
    result['worse_count']=sum(r['worse_than_physics']for r in rows);result['count']=len(rows);result['worst_recovery_rmse']=max(r['recovery_rmse']for r in rows);result['worst_position_error']=max(r['max_position_error']for r in rows)
    direction=[r['direction_correct']for r in rows if r['direction_correct']is not None];result['direction_accuracy']=float(np.mean(direction))if direction else None
    return result

def score(summary):return summary['recovery_rmse']+.05*summary['worst_recovery_rmse']+.03*summary['worse_count']/summary['count']+.02*summary['overshoot_m']

def train(train_events,dev_events,c,out,device,stop_root=None,callback=None,fixed_epochs=None,prune_limit=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if (out/'result.json').exists():return read(out/'result.json')
    c=dict(BASE,**c);torch.manual_seed(c['seed']);np.random.seed(c['seed']);random.seed(c['seed']);torch.set_num_threads(4)
    train_events=[cropped(e,c)for e in train_events];dev_events=[cropped(e,c)for e in dev_events]
    stats=fit_normalization(train_events);c['amplitude_scale_m']=max(.05,float(np.median([abs(target(e,c))for e in train_events])))
    write(out/'config.json',c);write(out/'normalization.json',stats);write(out/'split.json',dict(train=[e['meta']['run_id']for e in train_events],development=[e['meta']['run_id']for e in dev_events],test_used=False))
    model=build(c).to(device);opt=torch.optim.AdamW(model.parameters(),lr=c['learning_rate'],weight_decay=c['weight_decay']);scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=8,factor=.5,min_lr=1e-6)
    best=float('inf');best_epoch=0;logs=[];t0=time.time();limit=fixed_epochs or c['max_epochs'];start_epoch=1
    if (out/'last.pt').exists():
        checkpoint=torch.load(out/'last.pt',map_location=device,weights_only=False)
        model.load_state_dict(checkpoint['model']);opt.load_state_dict(checkpoint['optimizer']);scheduler.load_state_dict(checkpoint['scheduler'])
        torch.set_rng_state(checkpoint['torch_rng'].cpu());np.random.set_state(checkpoint['numpy_rng']);random.setstate(checkpoint['python_rng'])
        if str(device).startswith('cuda') and checkpoint.get('cuda_rng') is not None:torch.cuda.set_rng_state_all(checkpoint['cuda_rng'])
        start_epoch=checkpoint['epoch']+1;best=checkpoint['best_score'];best_epoch=checkpoint['best_epoch'];logs=read(out/'training.json',[])[:start_epoch-1]
    label=np.array([target(e,c)for e in train_events]);sign=np.where(abs(label)<=c['deadzone_m'],0,np.sign(label));weights=np.ones(len(sign))
    if c.get('balanced'):
        for s in (-1,1):weights[sign==s]=len(sign)/(2*max(1,sum(sign==s)))
        weights[sign==0]=.5
    weights/=weights.sum();last_exception=None
    for epoch in range(start_epoch,limit+1):
        if stop_root and stopped(stop_root):break
        if callback:callback(dict(epoch=epoch,max_epochs=limit,batch=0,batches=math.ceil(len(train_events)/c['batch_size'])))
        model.train();order=np.random.choice(len(train_events),len(train_events),replace=True,p=weights)if c.get('balanced')else np.random.permutation(len(train_events));losses=[]
        for off in range(0,len(order),c['batch_size']):
            es=[train_events[i]for i in order[off:off+c['batch_size']]];b=batch(es,stats,device);y=torch.tensor([target(e,c)for e in es],dtype=torch.float32,device=device)
            opt.zero_grad(set_to_none=True);p=model(b);loss=criterion(p,y,c,model)
            if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            if not torch.isfinite(norm):raise ValueError('Nonfinite gradients')
            opt.step();losses.append(float(loss.detach()))
            if callback:callback(dict(epoch=epoch,max_epochs=limit,batch=off//c['batch_size']+1,batches=math.ceil(len(train_events)/c['batch_size'])))
        # Independent review runs are fixed-epoch: evaluation truth cannot choose their weights.
        if fixed_epochs:
            val_score=float(np.mean(losses));summary={}
        else:
            pred,gates=predict(model,dev_events,stats,c,device);rows=[metrics(e,correction(e,p,c),p if not c.get('pure')else p-float(e['c_phy']))for e,p in zip(dev_events,pred)];summary=aggregate(rows);val_score=score(summary);scheduler.step(val_score)
        logs.append(dict(epoch=epoch,training_loss=float(np.mean(losses)),development_score=val_score,development_recovery_rmse=summary.get('recovery_rmse'),learning_rate=opt.param_groups[0]['lr'],elapsed_s=time.time()-t0))
        if fixed_epochs or val_score<best-1e-6:
            best=val_score;best_epoch=epoch
            torch.save(dict(model=model.state_dict(),config=c,normalization=stats,epoch=epoch),out/'best.pt')
        write(out/'training.json',logs)
        if epoch%10==0 or fixed_epochs or epoch==limit:
            torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),config=c,normalization=stats,epoch=epoch,best_score=best,best_epoch=best_epoch,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if str(device).startswith('cuda') else None,numpy_rng=np.random.get_state(),python_rng=random.getstate()),out/'last.pt')
        if not fixed_epochs and ((epoch>=25 and prune_limit is not None and val_score>prune_limit)or epoch-best_epoch>=c['patience']):break
    if not(out/'best.pt').exists():raise RuntimeError('Stopped before first epoch')
    check=torch.load(out/'best.pt',map_location=device,weights_only=False);model.load_state_dict(check['model']);model.eval();pred,gates=predict(model,dev_events,stats,c,device)
    rows=[dict(gate=float(g),**metrics(e,correction(e,p,c),p if not c.get('pure')else p-float(e['c_phy'])))for e,p,g in zip(dev_events,pred,gates)];summary=aggregate(rows)
    one=batch(dev_events[:1],stats,device)
    for _ in range(5):predict(model,dev_events[:1],stats,c,device)
    if str(device).startswith('cuda'):torch.cuda.synchronize()
    t=time.perf_counter()
    for _ in range(20):predict(model,dev_events[:1],stats,c,device)
    if str(device).startswith('cuda'):torch.cuda.synchronize()
    summary.update(score=score(summary),best_epoch=best_epoch,epochs=len(logs),elapsed_s=time.time()-t0,parameters=sum(p.numel()for p in model.parameters()),inference_ms=(time.perf_counter()-t)*50,train_events=len(train_events),development_events=len(dev_events),fixed_epoch_review=bool(fixed_epochs))
    write(out/'per_trajectory.json',rows);write(out/'result.json',summary)
    return summary
