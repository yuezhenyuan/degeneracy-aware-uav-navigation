"""Read-only teacher-input/condition probes and a real GPU backward benchmark."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from ..data.dataset import load_split
from ..models import make_model
from .formal import configure, atomic_json
from .inference_supervision import InferenceSupervision
from .displacement import SequenceDisplacement


def probe(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    config=json.loads(Path(args.config).read_text());configure(config['seed']);torch.set_num_threads(4)
    device=torch.device('cuda');entries=load_split(args.split,names=('train','validation'))
    baseline=Path(args.baseline)
    ckpt=torch.load(baseline/'best_position.pt',map_location='cpu',weights_only=True)
    norm={k:np.asarray(v,dtype=np.float32)for k,v in ckpt['normalization'].items()}
    samples={}
    for split in ('train','validation'):
        xx=[];yy=[]
        for entry in entries[split]:
            p=Path(entry['path']);x=np.load(p.parent/'x.npy',mmap_mode='r',allow_pickle=False)
            indices=np.linspace(0,len(x)-1,8).astype(int)
            xx.append(np.array(x[indices]))
            with np.load(p,allow_pickle=False) as z:yy.append(z['y'][indices])
        samples[split]=(torch.as_tensor((np.concatenate(xx)-norm['x_mean'])/norm['x_std'],device=device),
                        torch.as_tensor((np.concatenate(yy).astype('float32')-norm['y_mean'])/norm['y_std'],device=device))
    diagnostic=[]
    for name in ('best_position.pt','last.pt'):
        ckpt=torch.load(baseline/name,map_location='cpu',weights_only=True)
        model=make_model(config['model'],38).to(device);model.load_state_dict(ckpt['state_dict']);model.eval()
        with torch.inference_mode():
            for split,(x,y) in samples.items():
                context=torch.cat([model.encoder(x[s:s+256])[1][-1]for s in range(0,len(x),256)])
                generator=torch.Generator(device=device).manual_seed(91)
                noise=torch.randn(y.shape,generator=generator,device=device)
                permutation=torch.randperm(len(y),generator=generator,device=device)
                rows=[]
                for t in [0,10,25,50,75,90,99]:
                    alpha=model.alpha_bar[t];noisy=alpha.sqrt()*y+(1-alpha).sqrt()*noise
                    wrong_label=alpha.sqrt()*y[permutation]+(1-alpha).sqrt()*noise
                    steps=torch.full((len(x),),t,dtype=torch.long,device=device)
                    mse=lambda a:float(torch.mean((a-y).square()))
                    rows.append(dict(step=t,alpha_bar=float(alpha),
                        correct_condition_mse=mse(model.clean_prediction(noisy,steps,context)),
                        shuffled_condition_mse=mse(model.clean_prediction(noisy,steps,context[permutation])),
                        wrong_label_noisy_input_mse=mse(model.clean_prediction(wrong_label,steps,context))))
                inference=torch.cat([model.predict(x[s:s+256],seed=17)for s in range(0,len(x),256)])
                diagnostic.append(dict(checkpoint=name,epoch=ckpt['epoch'],split=split,samples=len(x),steps=rows,
                    deployment_unprojected_normalized_mse=float((inference-y).square().mean()),
                    sample_rule='8 evenly spaced endpoints per complete trajectory; no test data'))
        del model
    atomic_json(out/'teacher_condition_probe.json',dict(results=diagnostic,
        interpretation='Low-noise labels contain signal by DDPM design, not automatically a defect or leakage. Shuffling probes dependence, not unique causal proof.'))
    # Three timed forward/backward passes on 256 real training endpoints.
    configure(7);model=make_model(config['model'],38).to(device)
    seq=SequenceDisplacement(entries['train'],norm,config['displacement'],7,17,device)
    helper=InferenceSupervision(norm,17,device)
    x,y=samples['train'];index=torch.arange(256,device=device)*len(x)//256;x,y=x[index],y[index]
    measurements=[]
    for mode in ['A','B']:
        for iteration in range(3):
            model.zero_grad(set_to_none=True);torch.cuda.synchronize();start=time.perf_counter()
            rec=model.loss(x,y);disp=seq.loss(model,iteration)
            infer=helper.loss(model,x,y)if mode=='B'else x.new_zeros(())
            total=rec+disp+infer;total.backward();torch.cuda.synchronize()
            grads=[p.grad for p in model.parameters()]
            if not torch.isfinite(total) or not all(g is not None and torch.isfinite(g).all()for g in grads):
                raise FloatingPointError('Nonfinite loss/gradients')
            measurements.append(dict(mode=mode,iteration=iteration,reconstruction=float(rec.detach()),
                displacement=float(disp.detach()),inference=float(infer.detach()),total=float(total.detach()),
                seconds=time.perf_counter()-start,gradient_norm=float(torch.sqrt(sum(g.square().sum()for g in grads))),
                peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20))
    atomic_json(out/'gpu_benchmark.json',dict(passed=True,weights_saved=False,measurements=measurements,
        inference_weight=1.,displacement_weight=1.,variance_m2ps2=helper.variance,
        shape=list(x.shape),parameters=sum(p.numel()for p in model.parameters()),
        candidate_diagnostic_window_counts={k:len(v[0])for k,v in samples.items()}))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['split','baseline','config','output']:p.add_argument('--'+k,required=True)
    probe(p.parse_args())
