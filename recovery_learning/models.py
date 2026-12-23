"""Small causal-prefix models. No target, truth or evaluation arrays enter forward()."""
import math
import torch
from torch import nn
from .data import HISTORY_DIM, RECOVERY_DIM, CONTEXT_DIM

class TimeEncoding(nn.Module):
    def __init__(self,d=32):
        super().__init__(); self.register_buffer('frequencies',torch.exp(torch.arange(0,d,2)*(-math.log(10000.)/d)))
    def forward(self,t):
        phase=t[...,None]*self.frequencies
        return torch.stack([phase.sin(),phase.cos()],dim=-1).flatten(-2)

class CrossBlock(nn.Module):
    def __init__(self,d,heads,dropout):
        super().__init__()
        self.attention=nn.MultiheadAttention(d,heads,dropout=dropout,batch_first=True)
        self.n1=nn.LayerNorm(d);self.n2=nn.LayerNorm(d)
        self.ff=nn.Sequential(nn.Linear(d,2*d),nn.GELU(),nn.Dropout(dropout),nn.Linear(2*d,d))
        self.drop=nn.Dropout(dropout)
    def forward(self,q,h,history_mask):
        z,_=self.attention(q,h,h,key_padding_mask=history_mask,need_weights=False)
        q=self.n1(q+self.drop(z));return self.n2(q+self.drop(self.ff(q)))

class CrossTransformer(nn.Module):
    def __init__(self,d_model=32,num_heads=4,num_layers=2,dropout=.1):
        super().__init__()
        self.history=nn.Sequential(nn.Linear(HISTORY_DIM,d_model),nn.LayerNorm(d_model))
        self.recovery=nn.Sequential(nn.Linear(RECOVERY_DIM,d_model),nn.LayerNorm(d_model))
        self.context=nn.Linear(CONTEXT_DIM,d_model)
        self.time=TimeEncoding(d_model)
        self.layers=nn.ModuleList([CrossBlock(d_model,num_heads,dropout) for _ in range(num_layers)])
        self.out=nn.Sequential(nn.Linear(2*d_model,d_model),nn.GELU(),nn.Linear(d_model,1))
    def forward(self,b):
        h=self.history(b['history'])+self.time(b['history_time'])
        q=self.recovery(b['recovery'])+self.time(b['recovery_time'])
        for layer in self.layers:q=layer(q,h,b['history_mask'])
        weights=(~b['recovery_mask']).unsqueeze(-1)
        pooled=(q*weights).sum(1)/weights.sum(1)
        return self.out(torch.cat([pooled,self.context(b['context'])],-1)).squeeze(-1)

class ResidualMLP(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(2*(HISTORY_DIM+RECOVERY_DIM)+CONTEXT_DIM,64),nn.GELU(),nn.Dropout(.1),nn.Linear(64,32),nn.GELU(),nn.Linear(32,1))
    @staticmethod
    def pool(x,mask):
        w=(~mask).unsqueeze(-1);n=w.sum(1);mean=(x*w).sum(1)/n
        std=(((x-mean[:,None])**2*w).sum(1)/n+1e-6).sqrt()
        return torch.cat([mean,std],-1)
    def forward(self,b):
        return self.net(torch.cat([self.pool(b['history'],b['history_mask']),self.pool(b['recovery'],b['recovery_mask']),b['context']],-1)).squeeze(-1)
