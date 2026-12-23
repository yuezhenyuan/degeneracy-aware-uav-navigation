from pathlib import Path
import json,numpy as np,torch
from learning_compensation.models import make_model
from learning_compensation.runtime.direction import geometry
from learning_compensation.training.formal import configure
ROOT=Path('/home/yunqi/DARD-Nav/inference_supervision_20261215_001')
BASE=Path('/home/yunqi/DARD-Nav/training_runs/displacement_ablation_20261215_001/displacement')
SPLIT=Path('/home/yunqi/DARD-Nav/data_preparation_20261214_001/fixed_split.json')
configure(7);torch.set_num_threads(4);device='cuda';splits=json.loads(SPLIT.read_text())['splits'];results=[]
for name in ['best_position.pt','last.pt']:
 c=torch.load(BASE/name,map_location='cpu',weights_only=True);norm={k:np.asarray(v,dtype='float32')for k,v in c['normalization'].items()}
 model=make_model(c['model_config'],38).to(device);model.load_state_dict(c['state_dict']);model.eval()
 std=torch.as_tensor(norm['y_std'],device=device);variance=float(np.mean(norm['y_std']**2))
 for split in ['train','validation']:
  xs=[];ys=[]
  for e in splits[split]:
   p=Path(e['path']);x=np.load(p.parent/'x.npy',mmap_mode='r');idx=np.linspace(0,len(x)-1,8).astype(int);xs.append(np.array(x[idx]))
   with np.load(p)as z:ys.append(z['y'][idx])
  raw=np.concatenate(xs);g,b,v=geometry(raw[:,-1]);w=(b*((1-g)*v[:,None])[:,None,:])@b.transpose(0,2,1);weak=torch.as_tensor(w,dtype=torch.float32,device=device)
  x=torch.as_tensor((raw-norm['x_mean'])/norm['x_std'],device=device);y=torch.as_tensor((np.concatenate(ys).astype('float32')-norm['y_mean'])/norm['y_std'],device=device)
  def loss(pred):return float(torch.einsum('bij,bj->bi',weak,(pred-y)*std).square().mean()/variance)
  with torch.inference_mode():
   context=torch.cat([model.encoder(x[s:s+256])[1][-1]for s in range(0,len(x),256)])
   gen=torch.Generator(device=device).manual_seed(91);noise=torch.randn(y.shape,generator=gen,device=device);perm=torch.randperm(len(y),generator=gen,device=device);rows=[]
   for step in [0,10,25,50,75,90,99]:
    a=model.alpha_bar[step];noisy=a.sqrt()*y+(1-a).sqrt()*noise;wrong=a.sqrt()*y[perm]+(1-a).sqrt()*noise;ts=torch.full((len(x),),step,dtype=torch.long,device=device)
    rows.append(dict(step=step,correct=loss(model.clean_prediction(noisy,ts,context)),shuffled_condition=loss(model.clean_prediction(noisy,ts,context[perm])),wrong_noisy_label=loss(model.clean_prediction(wrong,ts,context))))
   pred=torch.cat([model.predict(x[s:s+256],seed=17)for s in range(0,len(x),256)])
   results.append(dict(checkpoint=name,epoch=c['epoch'],split=split,samples=len(x),steps=rows,deployed_weak_normalized_mse=loss(pred)))
(ROOT/'preflight/physical_weak_probe.json').write_text(json.dumps(dict(results=results,scale='mean projected physical squared error / train scalar velocity variance; same as B supervision'),indent=2))
print(json.dumps(results))
