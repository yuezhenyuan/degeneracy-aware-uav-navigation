#!/usr/bin/env python3
"""One forward/backward/DDIM pass; no optimizer step or weight output."""
import sys,json,time,hashlib
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from learning_compensation.data.dataset import load_split,Windows
from learning_compensation.models import make_model
from learning_compensation.runtime.predictor import Predictor
from learning_compensation.runtime.direction import restrict_body_residual
OUT=ROOT/'reports/validation_20261214_001'; old=ROOT/'runs/learning_diffusion_smoke_001'
torch.set_num_threads(1);torch.manual_seed(7);torch.use_deterministic_algorithms(True)
splits=load_split(old/'split.json');train=Windows(splits['train']);norm=train.fit_normalization();train.normalization=norm
legacy_x,legacy_y=next(iter(DataLoader(train,batch_size=8,shuffle=False)))
with np.load(OUT/'real_batch_fixture.npz') as d: raw=d['x'];raw_y=d['y']
x=torch.tensor(((raw-norm['x_mean'])/norm['x_std']).astype('float32'));y=torch.tensor(((raw_y-norm['y_mean'])/norm['y_std']).astype('float32'))
c=json.loads((ROOT/'learning_compensation/configs/diffusion.json').read_text());model=make_model(c['model'],38)
_,hidden=model.encoder(x);step=torch.arange(len(x),dtype=torch.long)*13;alpha=model.alpha_bar[step,None];noise=torch.randn_like(y);noisy=alpha.sqrt()*y+(1-alpha).sqrt()*noise
pred=model.clean_prediction(noisy,step,hidden[-1]);explicit_loss=torch.nn.functional.mse_loss(pred,y)
loss=model.loss(x,y);loss.backward();grads=[p.grad for p in model.parameters()]
assert all(g is not None and torch.isfinite(g).all() for g in grads)
normgrad=float(torch.sqrt(sum((g*g).sum() for g in grads)));clip=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True))
model.eval();start=time.perf_counter()
with torch.inference_mode(): sample=model.predict(x,seed=17); repeated=model.predict(x,seed=17);one=model.predict(x[:1],seed=17)
denorm=sample.numpy()*norm['y_std']+norm['y_mean'];weak=restrict_body_residual(denorm,raw[:,-1])
assert np.isfinite(denorm).all() and np.isfinite(weak).all()
checkpoint=old/'diffusion_002/best.pt'; sha=lambda:hashlib.sha256(checkpoint.read_bytes()).hexdigest();before=sha();existing=Predictor(checkpoint);existing_result=existing.predict(raw);after=sha();assert before==after
result=dict(torch_version=str(torch.__version__),device='cpu',cuda_available=torch.cuda.is_available(),configuration=c,
 fixture=json.loads((OUT/'fixture_metadata.json').read_text()),normalization_source='Historical smoke training split only (3 trajectories); test fixture, NOT formal 80-run statistics',
 legacy_split_windows={s:len(Windows(v)) for s,v in splits.items()},legacy_batch_shapes=[list(legacy_x.shape),list(legacy_y.shape)],
 real_batch_shapes={'input':list(x.shape),'target':list(y.shape),'context':list(hidden[-1].shape),'time_embedding':[8,16],'noisy_variable':list(noisy.shape),'denoiser_concat':[8,83],'prediction':list(pred.shape),'DDIM':list(sample.shape)},
 total_parameters=sum(p.numel() for p in model.parameters()),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
 encoder_parameters=sum(p.numel() for p in model.encoder.parameters()),denoiser_parameters=sum(p.numel() for p in model.denoiser.parameters()),
 raw_fp32_parameter_bytes=sum(p.numel()*p.element_size() for p in model.parameters()),buffer_bytes=sum(p.numel()*p.element_size() for p in model.buffers()),
 existing_checkpoint_bytes=checkpoint.stat().st_size,existing_checkpoint_sha256=before,existing_checkpoint_unchanged=before==after,
 explicit_forward_loss=float(explicit_loss.detach()),production_loss=float(loss.detach()),gradient_norm_before_clip=normgrad,gradient_norm_returned_by_clip=clip,all_gradients_finite=True,
 alpha_bar_first=float(model.alpha_bar[0]),alpha_bar_last=float(model.alpha_bar[-1]),sampling_indices=torch.linspace(99,0,10).long().tolist(),
 same_seed_repeat_max_difference=float((sample-repeated).abs().max()),batch_partition_max_difference=float((sample[:1]-one).abs().max()),
 denormalization_roundtrip_error=float(np.max(np.abs((denorm-norm['y_mean'])/norm['y_std']-sample.numpy()))),
 fresh_model_physical_output_max_mps=float(np.linalg.norm(denorm,axis=1).max()),existing_checkpoint_physical_output_max_mps=float(np.linalg.norm(existing_result,axis=1).max()),
 finite_physical_output=True,optimizer_steps=0,weights_saved=False,seconds_predict_checks=time.perf_counter()-start)
(OUT/'minimal_check.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)); print(json.dumps(result,ensure_ascii=False,indent=2))
