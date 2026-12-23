"""Cached FP32/BF16 training worker, isolated checkpoints and group-safe evaluation."""
import argparse,copy,os,time,random,math,traceback
from pathlib import Path
import numpy as np
import torch
from recovery_overnight.common import read,write,sha
from .models import build
from .cache import load,normalization,Cache
from .evaluation import measure,summary,PositionObjective

def atomic_save(value,path):
    path=Path(path);temporary=path.with_name(path.name+'.next');torch.save(value,temporary);os.replace(temporary,path)

BASE=dict(method='B6',d_model=64,num_heads=4,num_layers=2,ff_multiplier=2,dropout=.1,batch_size=32,learning_rate=.001,weight_decay=.01,max_epochs=120,patience=20,seed=7,amp=False,w_velocity=1.,w_position=1.,w_recovery=.1,w_smooth=.001,no_cross=False)

def masked_huber(x,y,mask,scale=1.):
    z=torch.nn.functional.huber_loss(x/scale,y/scale,reduction='none',delta=1.);w=(~mask).to(z.dtype);return(z*w).sum()/w.sum().clamp_min(1)

def losses(output,b,c,stats):
    corr=output['correction'];ps=stats['position_scale'];vs=stats['velocity_scale'];zero=corr.sum()*0
    p=torch.nn.functional.huber_loss(corr/ps,b['target_correction']/ps,delta=1.);v=zero;r=zero;s=zero
    if 'history_velocity'in output:
        v=masked_huber(output['history_velocity'],b['target_history_velocity'],b['history_mask']|(b['history_dt']<=0),vs)
        v=v+masked_huber(output['recovery_velocity'],b['target_recovery_velocity'],b['recovery_mask'],vs)
        v=v+.25*(masked_huber(output['recovery_pre'],b['target_recovery_pre'],b['recovery_mask'],vs)+masked_huber(output['recovery_post'],b['target_recovery_post'],b['recovery_mask'],vs))
        initial_loss=.1*torch.nn.functional.huber_loss(output['initial']/ps,b['target_initial']/ps,delta=1.)
        # Exact same-scan identity q_post-q_pre = -(v_post-v_pre). Δv is NOT a true error label.
        r=masked_huber(output['recovery_post']-output['recovery_pre']+b['dv'],torch.zeros_like(b['dv']),b['recovery_mask'],vs)
        dt=b['history_dt'][:,1:].clamp_min(.02);derivative=(output['history_velocity'][:,1:]-output['history_velocity'][:,:-1])/dt
        s=masked_huber(derivative,torch.zeros_like(derivative),b['history_mask'][:,1:]|(b['history_dt'][:,1:]<=0),.1)
    loss=(c['w_position']*p+c['w_velocity']*v+c['w_recovery']*r+c['w_smooth']*s+initial_loss)if 'history_velocity'in output else p
    return loss,dict(position=p.detach(),velocity=v.detach(),recovery=r.detach(),smooth=s.detach())

class Trainer:
    def __init__(self,data,ids_train,ids_dev,c,device='cuda'):
        self.c=dict(BASE,**c);torch.set_num_threads(int(os.environ.get('DARD_CPU_THREADS','2')));torch.manual_seed(c.get('seed',7));np.random.seed(c.get('seed',7));random.seed(c.get('seed',7));self.device=device
        all_events=load(data);by={e['meta']['run_id']:e for e in all_events};self.train=[by[x]for x in ids_train];self.dev=[by[x]for x in ids_dev]
        assert not(set(ids_train)&set(ids_dev));self.stats=normalization(self.train);self.tc=Cache(self.train,self.stats,device);self.vc=Cache(self.dev,self.stats,device);self.objective=PositionObjective(self.dev,device)
        self.model=build(self.c).to(device);self.opt=torch.optim.AdamW(self.model.parameters(),lr=self.c['learning_rate'],weight_decay=self.c['weight_decay']);self.scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(self.opt,patience=6,factor=.5,min_lr=1e-6);self.amp=bool(self.c['amp'] and str(device).startswith('cuda'));self.loaded=time.time()
    def autocast(self):return torch.autocast(device_type='cuda'if str(self.device).startswith('cuda')else'cpu',dtype=torch.bfloat16,enabled=self.amp)
    @torch.no_grad()
    def predict(self,cache):
        self.model.eval();out=[];vel_sse=torch.tensor(0.,device=self.device);vel_n=0
        for start in range(0,len(cache.examples),self.c['batch_size']):
            b=cache.batch(list(range(start,min(len(cache.examples),start+self.c['batch_size']))))
            with self.autocast():z=self.model(cache.inputs(b))
            out.append(z['correction'].float())
            if 'history_velocity'in z:
                mask=(~b['history_mask'])&(b['history_dt']>0);vel_sse+=((z['history_velocity'].float()-b['target_history_velocity']).square()*mask).sum();vel_n+=int(mask.sum())
        return torch.cat(out),float((vel_sse/max(vel_n,1)).sqrt())if vel_n else None
    def run(self,out,stop_root,deadline,fixed_epochs=None):
        out=Path(out);out.mkdir(parents=True,exist_ok=True);write(out/'placement.json',dict(physical_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),gpu_name=torch.cuda.get_device_name(0)));write(out/'source_version.json',{p.name:sha(p)for p in Path(__file__).parent.glob('*.py')});c=self.c;write(out/'config.json',c);write(out/'normalization.json',self.stats)
        write(out/'split.json',dict(train=[e['meta']['run_id']for e in self.train],development=[e['meta']['run_id']for e in self.dev],fixed_epochs=fixed_epochs,test_used=False))
        best=float('inf');best_epoch=0;logs=[];first=1;start=time.time();steps=0
        if(out/'last.pt').exists():
            ck=torch.load(out/'last.pt',map_location=self.device,weights_only=False);self.model.load_state_dict(ck['model']);self.opt.load_state_dict(ck['optimizer']);self.scheduler.load_state_dict(ck['scheduler']);first=ck['epoch']+1;best=ck['best'];best_epoch=ck['best_epoch'];logs=read(out/'training.json',[])[:first-1];torch.set_rng_state(ck['torch_rng'].cpu());torch.cuda.set_rng_state(ck['cuda_rng'].cpu());np.random.set_state(ck['numpy_rng']);random.setstate(ck['python_rng'])
        limit=fixed_epochs or c['max_epochs']
        for epoch in range(first,limit+1):
            if time.time()>deadline or(Path(stop_root)/'STOP').exists():break
            t=time.time();self.model.train();order=torch.randperm(len(self.tc.examples),device=self.device);sums=torch.zeros(5,device=self.device);batches=0
            for start_id in range(0,len(order),c['batch_size']):
                b=self.tc.batch(order[start_id:start_id+c['batch_size']]);self.opt.zero_grad(set_to_none=True)
                with self.autocast():pred=self.model(self.tc.inputs(b));loss,terms=losses(pred,b,c,self.stats)
                if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
                loss.backward();grad=torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.)
                if not torch.isfinite(grad):raise ValueError('Nonfinite gradients')
                self.opt.step();sums+=torch.stack([loss.detach().float()]+[terms[k].float()for k in ('position','velocity','recovery','smooth')]);batches+=1;steps+=1
            p,vr=self.predict(self.vc)if not fixed_epochs else(None,None)
            if fixed_epochs:val=float((sums[0]/max(batches,1)).cpu())
            else:
                vals=self.objective.values(p,c['method']=='B7');val=float((vals.mean()+.03*vals.max()).cpu());self.scheduler.step(val)
            terms=(sums/max(batches,1)).cpu().tolist();logs.append(dict(epoch=epoch,loss=terms[0],loss_position=terms[1],loss_velocity=terms[2],loss_recovery=terms[3],loss_smooth=terms[4],development_score=val,development_velocity_rmse=vr,seconds=time.time()-t,examples_per_s=len(self.tc.examples)/max(time.time()-t,1e-6),learning_rate=self.opt.param_groups[0]['lr']))
            if fixed_epochs or val<best-1e-6:
                best=val;best_epoch=epoch;atomic_save(dict(model=self.model.state_dict(),config=c,normalization=self.stats,epoch=epoch),out/'best.pt')
            write(out/'progress.json',dict(epoch=epoch,max_epochs=limit,batches=batches,examples_per_s=logs[-1]['examples_per_s'],elapsed=time.time()-start,best=best,best_epoch=best_epoch,updated=time.time(),gpu_memory_mib=torch.cuda.max_memory_allocated()/1024**2))
            if epoch%5==0 or epoch==limit:
                write(out/'training.json',logs);atomic_save(dict(model=self.model.state_dict(),optimizer=self.opt.state_dict(),scheduler=self.scheduler.state_dict(),epoch=epoch,best=best,best_epoch=best_epoch,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate()),out/'last.pt')
            if not fixed_epochs and epoch-best_epoch>=c['patience']:break
        write(out/'training.json',logs)
        if not(out/'best.pt').exists():raise RuntimeError('No completed epoch')
        checkpoint=torch.load(out/'best.pt',map_location=self.device,weights_only=False);self.model.load_state_dict(checkpoint['model']);p,velocity=self.predict(self.vc);p=p.cpu().numpy().reshape(-1,3);np.savez_compressed(out/'predictions.npz',corrections=p,stages=np.array([10,15,20]),run_ids=np.array([e['meta']['run_id']for e in self.dev]));rows=[]
        for i,e in enumerate(self.dev):
            corrections={n:float(p[i,j])for j,n in enumerate((10,15,20))if c['method']=='B7'or n==20};rows.append(measure(e,corrections,c['method']))
        result=summary(rows);result.update(velocity_rmse=velocity,best_epoch=best_epoch,epochs=len(logs),seconds=time.time()-start,parameters=sum(p.numel()for p in self.model.parameters()),train_trajectories=len(self.train),development_trajectories=len(self.dev),train_examples=len(self.tc.examples),throughput_examples_per_s=float(np.mean([r['examples_per_s']for r in logs])),seed=c['seed'],fixed_epochs=fixed_epochs)
        b=self.vc.inputs(self.vc.batch([2]));self.model.eval()
        with torch.no_grad():
            for _ in range(3):self.model(b)
            torch.cuda.synchronize();ts=time.perf_counter()
            for _ in range(20):
                with self.autocast():self.model(b)
            torch.cuda.synchronize();result['inference_ms']=(time.perf_counter()-ts)*50
        write(out/'per_trajectory.json',rows);write(out/'result.json',result);return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--spec',required=True);a=p.parse_args();spec=read(a.spec);out=Path(spec['output']);out.mkdir(parents=True,exist_ok=True)
    try:
        t=Trainer(spec['data'],spec['train'],spec['development'],spec['config']);r=t.run(out,spec['root'],spec['deadline'],spec.get('fixed_epochs'));print(r,flush=True)
    except Exception:
        write(out/'failure.json',dict(error=traceback.format_exc(),updated=time.time()));raise
if __name__=='__main__':main()
