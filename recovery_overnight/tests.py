import argparse,copy,json,unittest
from pathlib import Path
import numpy as np
import torch
from recovery_learning.training import fit_normalization,batch
from .engine import load,canonical,cropped,criterion
from .models import build
from .search import config,METHODS
from .common import write

def run(data,out,device='cpu'):
    events=load(data,'train')[:3];stats=fit_normalization(events);torch.set_num_threads(2);results=[]
    e=copy.deepcopy(events[0]);e['direction']*=-1;e['context'][1:]*=-1;e['recovery'][:,[23,24,26]]*=-1;e['c_phy']=-e['c_phy'];e['label']=-e['label'];flip=canonical(e)
    for key in ('history','recovery','context','direction','label','c_phy'):assert np.allclose(events[0][key],flip[key]),key
    for method in METHODS:
        c=config(method);c['amplitude_scale_m']=.2;m=build(c).to(device);b=batch(events,stats,device);p=m(b);y=torch.tensor([float(e['label'])for e in events],device=device);loss=criterion(p,y,c,m);loss.backward()
        grads=[x.grad for x in m.parameters()if x.grad is not None];assert grads and all(torch.isfinite(g).all()for g in grads)
        m.eval()
        with torch.no_grad():
            a=m(batch([events[0]],stats,device));f=m(batch([flip],stats,device));assert torch.allclose(a,f,atol=1e-6)
            original=m(batch(events,stats,device));altered=batch(events,stats,device)
            for k in ('history','recovery'):altered[k][altered[k+'_mask']]=1234
            assert torch.allclose(original,m(altered),atol=1e-5)
        results.append(dict(method=method,loss=float(loss.detach()),parameters=sum(p.numel()for p in m.parameters()),finite_gradients=True,weak_axis_flip_invariant=True,padding_invariant=True))
    write(out,dict(passed=True,device=device,real_training_examples=len(events),results=results));print(json.dumps(results,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--output',required=True);p.add_argument('--device',default='cpu');a=p.parse_args();run(a.data,a.output,a.device)
