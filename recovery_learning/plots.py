"""Reproducible static figures from saved validation results; no new inference."""
import argparse,json
from pathlib import Path
import numpy as np

def plot(root):
    import matplotlib
    matplotlib.use('Agg');import matplotlib.pyplot as plt
    root=Path(root);rows=json.loads((root/'results.json').read_text());names=list(dict.fromkeys(r['run_id'] for r in rows));by={n:{r['method']:r for r in rows if r['run_id']==n}for n in names}
    target=np.array([by[n]['D']['label']for n in names]);pred=np.array([by[n]['D']['correction']-by[n]['B']['correction']for n in names]);wrong=target*pred<0
    x=np.arange(len(names));fig,ax=plt.subplots(figsize=(12,4))
    for i in np.flatnonzero(wrong):ax.axvspan(i-.45,i+.45,color='#e47474',alpha=.18)
    ax.bar(x-.18,target,.36,label='Required residual (offline label)',color='#4e9e72');ax.bar(x+.18,pred,.36,label='Transformer prediction',color='#4676b8');ax.axhline(0,color='black',lw=.8)
    labels=[('T'if n.startswith('turn_')else'M')+n[-3:]for n in names]
    ax.set_xticks(x);ax.set_xticklabels(labels);ax.set_ylabel('Signed weak-axis residual (m)');ax.set_xlabel('Validation flight (red background: wrong residual direction)');ax.legend();ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(root/'residual_direction.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4));summary=json.loads((root/'summary.json').read_text())
    for m in 'CD':
        data=json.loads((root/(m+'_training.json')).read_text());ep=[r['epoch']for r in data]
        axs[0].plot(ep,[r['loss']for r in data],label=m)
        axs[1].plot(ep,[r['validation_recovery_rmse']for r in data],label=m)
    axs[0].set_ylabel('Training Huber loss');axs[0].set_yscale('log');axs[1].set_ylabel('Validation recovery RMSE (m)');axs[1].axhline(summary['B']['recovery_rmse'],color='#e6a23c',ls='--',label='B physics')
    for ax in axs:ax.set_xlabel('Epoch');ax.legend();ax.grid(alpha=.2)
    fig.suptitle('C: physics + MLP; D: physics + cross-attention');fig.tight_layout();fig.savefig(root/'training_curves.png',dpi=180);plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args();plot(a.root)
