"""One fixed, validation-only ablation. No test trajectories are opened."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from ..common import sha256
from ..data.dataset import load_split
from ..models import make_model
from .formal import train, atomic_json, configure
from .displacement import SequenceDisplacement


def audit(split, baseline, output, device):
    entries = load_split(split, names=('train', 'validation'))
    checkpoint_path = baseline/'best_position.pt'
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if checkpoint['epoch'] != 4 or checkpoint['split_sha256'] != sha256(split):
        raise ValueError('Baseline must be unchanged epoch 4 with the same split')
    norm={k:np.asarray(v,dtype=np.float32) for k,v in checkpoint['normalization'].items()}
    model=make_model(checkpoint['model_config'],38).to(device)
    model.load_state_dict(checkpoint['state_dict']);model.eval()
    saved=json.loads((baseline/'validation_best_position/metrics.json').read_text())
    maximum=0.;counts={};comparison=[]
    for split_name in ('train','validation'):
        n=0
        for entry in entries[split_name]:
            p=Path(entry['path'])
            with np.load(p,allow_pickle=False) as z:
                target=np.einsum('nji,nj->ni',z['rotation'],z['truth_velocity']-z['velocity'])
                maximum=max(maximum,float(abs(target-z['y']).max()));n+=len(target)
                if entry['trajectory_id'] not in ('mixed_validation_001','mixed_validation_004','mixed_validation_006'):
                    continue
                x=np.load(p.parent/'x.npy',mmap_mode='r',allow_pickle=False)
                index=next(i for i,r in enumerate(saved['trajectories']) if r['trajectory_id']==entry['trajectory_id'])
                with np.load(baseline/'validation_best_position'/f'{index:02d}.npz') as d:
                    axis=d['truth_position'][-1]-d['truth_position'][0];axis/=np.linalg.norm(axis)
                    world_label=np.einsum('nij,nj->ni',z['rotation'],z['y'])
                    weak=d['weak_mask'];label_axis=world_label@axis;raw_axis=d['raw_residual_world']@axis
                    predictions=[]
                    with torch.inference_mode():
                        for start in range(0,len(x),256):
                            batch=torch.as_tensor((np.array(x[start:start+256])-norm['x_mean'])/norm['x_std'],device=device)
                            predictions.append(model.predict(batch,seed=checkpoint['inference_seed']).cpu().numpy()*norm['y_std']+norm['y_mean'])
                    predicted_world=np.einsum('nij,nj->ni',z['rotation'],np.concatenate(predictions))
                    replay_error=float(abs(predicted_world-d['raw_residual_world']).max())
                    comparison.append(dict(trajectory=entry['trajectory_id'],label_mean_axial_cmps=float(label_axis[weak].mean()*100),
                        raw_prediction_mean_axial_cmps=float(raw_axis[weak].mean()*100),
                        replay_saved_prediction_max_error_mps=replay_error))
                    if replay_error>2e-5:raise ValueError('Baseline prediction replay mismatch')
        counts[split_name]=n
    if maximum>2e-5:raise ValueError('Prepared labels disagree with target convention')
    result=dict(baseline_epoch=4,label_definition='R_est.T @ (truth_velocity - estimated_velocity), m/s',
        max_label_definition_error_mps=maximum,windows_checked=counts,prediction_comparison=comparison,
        baseline_checkpoint_sha256=sha256(checkpoint_path),test_files_opened=False)
    atomic_json(output/'label_audit.json',result)
    return checkpoint


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--split',required=True);parser.add_argument('--baseline',required=True)
    parser.add_argument('--config',required=True);parser.add_argument('--output',required=True);args=parser.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    config=json.loads(Path(args.config).read_text());device=torch.device(config['device'])
    configure(config['seed']);torch.set_num_threads(config.get('cpu_threads',4))
    baseline=Path(args.baseline)
    original_hash=sha256(baseline/'best_position.pt')
    checkpoint=audit(args.split,baseline,out,device)
    # Real training-sequence GPU backward check before the formal contrast run.
    entries=load_split(args.split,names=('train','validation'))
    seq=SequenceDisplacement(entries['train'],checkpoint['normalization'],config['displacement'],7,17,device)
    model=make_model(config['model'],38).to(device)
    loss=seq.loss(model,0);loss.backward()
    if not torch.isfinite(loss) or not all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()):
        raise FloatingPointError('Displacement backward failed')
    atomic_json(out/'gradient_check.json',dict(passed=True,loss=float(loss.detach()),parameters=sum(p.numel()for p in model.parameters()),contract=seq.contract))
    del model,seq
    train(args.split,args.config,out/'displacement')
    from ..evaluation.displacement_comparison import compare
    compare(baseline,out)
    if sha256(baseline/'best_position.pt')!=original_hash:raise RuntimeError('Baseline altered')
    atomic_json(out/'experiment_complete.json',dict(complete=True,baseline_checkpoint_unchanged=True,test_evaluated=False))


if __name__=='__main__':main()
