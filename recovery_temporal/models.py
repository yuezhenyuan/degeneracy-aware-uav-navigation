"""Forward allowlist contains measured/estimated prefixes only, never labels or truth."""
import torch
from torch import nn
from recovery_learning.models import TimeEncoding
from recovery_overnight.models import build as original_build

INPUTS=('history','recovery','context','history_time','recovery_time','history_mask','recovery_mask','history_dt','recovery_dt','history_cp','recovery_cp','dv','c_phy')

def pool(x,mask):
    w=(~mask).unsqueeze(-1);return(x*w).sum(1)/w.sum(1).clamp_min(1)

class AttentionBlock(nn.Module):
    def __init__(self,d,h,ff,drop):
        super().__init__();self.attn=nn.MultiheadAttention(d,h,dropout=drop,batch_first=True);self.n1=nn.LayerNorm(d);self.n2=nn.LayerNorm(d);self.ff=nn.Sequential(nn.Linear(d,ff*d),nn.GELU(),nn.Dropout(drop),nn.Linear(ff*d,d));self.drop=nn.Dropout(drop)
    def forward(self,q,kv,mask):
        a,_=self.attn(q,kv,kv,key_padding_mask=mask,need_weights=False);q=self.n1(q+self.drop(a));return self.n2(q+self.drop(self.ff(q)))

class Temporal(nn.Module):
    def __init__(self,c):
        super().__init__();d=c['d_model'];heads=c['num_heads'];drop=c['dropout'];self.recurrent=c['method']=='B4';self.cross=not c.get('no_cross',False)
        self.h=nn.Sequential(nn.Linear(39,d),nn.LayerNorm(d));self.r=nn.Sequential(nn.Linear(27,d),nn.LayerNorm(d));self.ctx=nn.Linear(5,d);self.time=TimeEncoding(d)
        if self.recurrent:self.encoder=nn.GRU(d,d,num_layers=c['num_layers'],batch_first=True,dropout=drop if c['num_layers']>1 else 0)
        else:self.encoder=nn.ModuleList([AttentionBlock(d,heads,c['ff_multiplier'],drop)for _ in range(c['num_layers'])])
        self.r_to_h=AttentionBlock(d,heads,c['ff_multiplier'],drop);self.h_to_r=AttentionBlock(d,heads,c['ff_multiplier'],drop)
        self.qh=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,1));self.qr=nn.Linear(d,3)
        self.initial=nn.Sequential(nn.Linear(3*d,d),nn.GELU(),nn.Linear(d,1))
    def forward(self,b):
        h=self.h(b['history'])+self.time(b['history_time']);r=self.r(b['recovery'])+self.time(b['recovery_time'])
        if self.recurrent:h=self.encoder(h)[0]
        else:
            for layer in self.encoder:h=layer(h,h,b['history_mask'])
        if self.cross:
            r=self.r_to_h(r,h,b['history_mask']);h=self.h_to_r(h,r,b['recovery_mask'])
        qh=self.qh(h).squeeze(-1);qr=self.qr(r);initial=self.initial(torch.cat([pool(h,b['history_mask']),pool(r,b['recovery_mask']),self.ctx(b['context'])],-1)).squeeze(-1)
        wh=(~b['history_mask']);wr=(~b['recovery_mask']);h_integral=(qh*b['history_dt']*wh).sum(1);r_integral=(qr[:,:,0]*b['recovery_dt']*wr).sum(1)
        cp=b['history_cp'].gather(1,(wh.sum(1)-1)[:,None]).squeeze(1)
        cp=cp+b['recovery_cp'].gather(1,(wr.sum(1)-1)[:,None]).squeeze(1)
        correction=initial+h_integral+r_integral-cp
        return dict(correction=correction,history_velocity=qh,recovery_velocity=qr[:,:,0],recovery_pre=qr[:,:,1],recovery_post=qr[:,:,2],initial=initial)

class Scalar(nn.Module):
    def __init__(self,c):
        super().__init__();kind={'B1':'mlp','B2':'gru','B3':'cross'}[c['method']];self.net=original_build(dict(c,architecture=kind,dual=False))
    def forward(self,b):return dict(correction=self.net(b)+b['c_phy'])

def build(c):return Scalar(c) if c['method']in ('B1','B2','B3')else Temporal(c)
