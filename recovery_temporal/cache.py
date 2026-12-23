"""Immutable per-snapshot GPU tensors; bags/CSV are never accessed by training epochs."""
from pathlib import Path
import numpy as np
import torch
from recovery_learning.training import fit_normalization
from recovery_overnight.common import read,sha
from .models import INPUTS

TARGETS=('target_history_velocity','target_recovery_velocity','target_recovery_pre','target_recovery_post','target_initial','target_history_position','target_position')

def canonicalize(e):
    u=e['direction'];sign=1. if u[np.argmax(abs(u))]>=0 else -1.
    if sign<0:
        e={k:v.copy()if isinstance(v,np.ndarray)else v for k,v in e.items()}
        e['direction']*=-1;e['context'][1:]*=-1;e['recovery'][:,[23,24,26]]*=-1
        for key in ('history_cp','recovery_cp','dv','dp')+TARGETS:e[key]*=-1
    return e

def load(root):
    es=[]
    for m in read(Path(root)/'events.json',[]):
        if m['split']=='test':raise ValueError('Test payload sealed')
        path=Path(root)/'events'/(m['id']+'.npz')
        if sha(path)!=m['feature_sha256']:raise ValueError('Feature checksum changed')
        with np.load(path,allow_pickle=False)as z:e={k:z[k].copy()for k in z.files}
        e['meta']=m;es.append(canonicalize(e))
    return es

def stages(e):
    out=[]
    for n in (10,15,20):
        d={k:v.copy()if isinstance(v,np.ndarray)else v for k,v in e.items()};d['stage']=n
        for k in ('recovery','recovery_time','recovery_dt','recovery_cp','dv','dp','target_recovery_velocity','target_recovery_pre','target_recovery_post','target_position'):d[k]=d[k][:n]
        phy=.5*float(d['context'][0])*float(d['dv'].sum())-float(d['dp'].sum())
        d['c_phy']=np.float32(phy);d['context'][1]=phy;d['recovery'][:,26]=phy
        out.append(d)
    return out

def normalization(train):
    s=fit_normalization(train);q=np.concatenate([e['target_history_velocity'][1:]for e in train]);pos=np.array([e['target_position'][-1]for e in train])
    s['velocity_scale']=max(.05,float(np.std(q)));s['position_scale']=max(.25,float(np.std(pos)));return s

class Cache:
    def __init__(self,events,stats,device):
        self.events=events;self.examples=[s for e in events for s in stages(e)];self.device=device;self.tensors={};n=len(self.examples);self.max_h=max(len(e['history'])for e in events)
        for key in ('history','recovery'):
            length=self.max_h if key=='history'else 20;dim=39 if key=='history'else 27
            x=np.zeros((n,length,dim),'f4');mask=np.ones((n,length),bool);times=np.zeros((n,length),'f4')
            mu=np.array(stats[key]['mean']);sd=np.array(stats[key]['std'])
            for i,e in enumerate(self.examples):
                l=len(e[key]);x[i,:l]=(e[key]-mu)/sd;mask[i,:l]=False;times[i,:l]=e[key+'_time']
            for k,a in ((key,x),(key+'_mask',mask),(key+'_time',times)):self.tensors[k]=torch.as_tensor(a,device=device)
        context=np.stack([(e['context']-np.array(stats['context']['mean']))/np.array(stats['context']['std'])for e in self.examples]).astype('f4');self.tensors['context']=torch.as_tensor(context,device=device)
        for key in ('history_dt','recovery_dt','history_cp','recovery_cp','dv')+TARGETS:
            if key=='target_initial':arr=np.array([e[key]for e in self.examples],'f4')
            else:
                length=self.max_h if key.startswith('history')or key.startswith('target_history')else 20;arr=np.zeros((n,length),'f4')
                for i,e in enumerate(self.examples):arr[i,:len(e[key])]=e[key]
            self.tensors[key]=torch.as_tensor(arr,device=device)
        self.tensors['c_phy']=torch.tensor([e['c_phy']for e in self.examples],device=device)
        self.target_correction=torch.tensor([e['target_position'][-1]for e in self.examples],device=device)
    def batch(self,ids):
        if not isinstance(ids,torch.Tensor):ids=torch.tensor(ids,device=self.device)
        b={k:v[ids]for k,v in self.tensors.items()};b['target_correction']=self.target_correction[ids]
        return b
    def inputs(self,b):return {k:b[k]for k in INPUTS}
