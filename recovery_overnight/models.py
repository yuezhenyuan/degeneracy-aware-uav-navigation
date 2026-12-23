"""E0-E6 and matched-budget controls; no truth-bearing tensor enters forward."""
import torch
from torch import nn
from recovery_learning.models import CrossTransformer,ResidualMLP

class DualCross(CrossTransformer):
    def __init__(self,**kwargs):
        super().__init__(**kwargs);d=kwargs.get('d_model',32)
        self.out=nn.Sequential(nn.Linear(2*d,d),nn.GELU())
        self.direction=nn.Linear(d,1);self.amplitude=nn.Linear(d,1);self.logit=None
    def forward(self,b):
        h=super().forward(b);self.logit=self.direction(h).squeeze(-1)
        return torch.tanh(self.logit)*torch.nn.functional.softplus(self.amplitude(h).squeeze(-1))

class Recurrent(nn.Module):
    def __init__(self,d=32,dropout=.1):
        super().__init__();self.h=nn.GRU(39,d,batch_first=True);self.r=nn.GRU(27,d,batch_first=True)
        self.out=nn.Sequential(nn.Linear(2*d+5,d),nn.GELU(),nn.Dropout(dropout),nn.Linear(d,1))
    def encode(self,net,x,mask):
        lengths=(~mask).sum(1).cpu()
        pack=nn.utils.rnn.pack_padded_sequence(x,lengths,batch_first=True,enforce_sorted=False)
        _,h=net(pack);return h[-1]
    def forward(self,b):return self.out(torch.cat([self.encode(self.h,b['history'],b['history_mask']),self.encode(self.r,b['recovery'],b['recovery_mask']),b['context']],-1)).squeeze(-1)

class NoCross(nn.Module):
    def __init__(self,d=32,dropout=.1):
        super().__init__();self.h=nn.Sequential(nn.Linear(39,d),nn.LayerNorm(d),nn.GELU());self.r=nn.Sequential(nn.Linear(27,d),nn.LayerNorm(d),nn.GELU());self.out=nn.Sequential(nn.Linear(2*d+5,d),nn.GELU(),nn.Dropout(dropout),nn.Linear(d,1))
    def pool(self,x,mask):
        w=(~mask).unsqueeze(-1);return(x*w).sum(1)/w.sum(1)
    def forward(self,b):return self.out(torch.cat([self.pool(self.h(b['history']),b['history_mask']),self.pool(self.r(b['recovery']),b['recovery_mask']),b['context']],-1)).squeeze(-1)

def build(c):
    kind=c.get('architecture','cross')
    if kind=='mlp':return ResidualMLP()
    if kind=='gru':return Recurrent(c['d_model'],c['dropout'])
    if kind=='no_cross':return NoCross(c['d_model'],c['dropout'])
    cls=DualCross if c.get('dual')else CrossTransformer
    return cls(d_model=c['d_model'],num_heads=c['num_heads'],num_layers=c['num_layers'],dropout=c['dropout'])
