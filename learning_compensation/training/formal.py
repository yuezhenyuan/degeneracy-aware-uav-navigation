"""Formal trainer: original diffusion loss, validation-only model selection.

Adds trajectory metrics, epoch-boundary exact resume, provenance and telemetry.
No estimator/model/feature/direction equations are changed here.
"""
import argparse
import json
import os
import platform
import random
import shutil
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from ..common import read_json, sha256
from ..data.dataset import Windows, load_split
from ..data.features import FEATURE_NAMES
from ..models import make_model
from .checkpoints import atomic_torch_save, capture_rng, restore_rng
from .trajectory_validation import TrajectoryValidation


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    os.replace(temporary, path)


def gpu_snapshot():
    identity = os.environ.get('DARD_GPU_UUID')
    if not identity:
        return {}
    try:
        text = subprocess.check_output(['nvidia-smi', '-i', identity,
            '--query-gpu=index,uuid,name,utilization.gpu,memory.used,memory.total',
            '--format=csv,noheader,nounits'], text=True, timeout=5).strip().split(', ')
        return dict(index=int(text[0]), uuid=text[1], name=text[2], utilization_percent=float(text[3]),
                    used_mib=float(text[4]), total_mib=float(text[5]))
    except (OSError, ValueError, subprocess.SubprocessError):
        return {}


def configure(seed):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_default_dtype(torch.float32)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def source_contract():
    base = Path(__file__).resolve().parents[2]
    names = ['models/diffusion.py', 'data/features.py', 'data/dataset.py',
             'runtime/direction.py', 'training/formal.py', 'training/checkpoints.py',
             'training/trajectory_validation.py', 'training/summary.py']
    names += ['training/displacement.py']
    names += ['training/inference_supervision.py']
    return {name: sha256(base / 'learning_compensation' / name) for name in names}


def train(split_path, config_path, output, resume=False, stop_after_epoch=None, finalize=True):
    c = read_json(config_path)
    if c['model']['kind'] != 'diffusion' or c.get('precision', 'fp32') != 'fp32':
        raise ValueError('This run requires the unchanged diffusion model and FP32')
    for key in ('epochs', 'batch_size', 'learning_rate', 'gradient_clip'):
        if c[key] <= 0:
            raise ValueError('Invalid ' + key)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if not resume and any((output / f).exists() for f in ('config.json', 'last.pt', 'normalization.json')):
        raise FileExistsError('Existing run; use --resume with the same config')
    configure(c['seed'])
    torch.set_num_threads(int(c.get('cpu_threads', 4)))
    device = torch.device(c['device'])
    progress = dict(stage='checking_data', pid=os.getpid(), total_epochs=c['epochs'], epoch=0,
                    batch=0, completed_epochs=0, gpu=gpu_snapshot())
    atomic_json(output / 'progress.json', progress)
    split_names = ('train', 'validation') if c.get('train_validation_only') else ('train', 'validation', 'test')
    splits = load_split(split_path, names=split_names)
    if 'expected_trajectory_counts' in c:
        if {k: len(splits[k]) for k in split_names} != {k: c['expected_trajectory_counts'][k] for k in split_names}:
            raise ValueError('Fixed trajectory counts changed')
    train_data = Windows(splits['train'])
    if 'expected_window_counts' in c:
        counts = {name: sum(read_json(Path(e['path']).parent / 'manifest.json')['valid_windows']
                           for e in splits[name]) for name in split_names}
        if counts != {k: c['expected_window_counts'][k] for k in split_names}:
            raise ValueError('Fixed window counts changed')
    signature = source_contract()
    start_epoch = global_step = 0
    elapsed_before = 0.
    history = []
    best = {name: dict(value=None, epoch=None) for name in ('velocity', 'position')}
    checkpoint = None
    if resume:
        checkpoint = torch.load(output / 'last.pt', map_location='cpu', weights_only=True)
        if checkpoint['training_config'] != c or checkpoint['split_sha256'] != sha256(split_path):
            raise ValueError('Resume config/split mismatch')
        if checkpoint['source_contract'] != signature:
            raise ValueError('Training source changed; refusing in-place resume')
        norm = {k: np.asarray(v) for k, v in checkpoint['normalization'].items()}
        start_epoch, global_step = checkpoint['epoch'], checkpoint['global_step']
        best, history = checkpoint['best'], checkpoint['history']
        elapsed_before = checkpoint['elapsed_training_seconds']
        # Reconcile a crash between the atomic checkpoint and JSONL write.
        (output / 'history.jsonl').write_text(''.join(json.dumps(r, allow_nan=False) + '\n' for r in history))
    else:
        progress['stage'] = 'fitting_train_normalization'
        atomic_json(output / 'progress.json', progress)
        norm = train_data.fit_normalization()  # ONLY the 80 training trajectories.
        atomic_json(output / 'config.json', c)
        atomic_json(output / 'split.json', read_json(split_path))
        atomic_json(output / 'normalization.json', {k: v.tolist() for k, v in norm.items()})
        atomic_json(output / 'source_version.json', signature)
        source = Path(__file__).resolve().parents[2]
        shutil.copytree(source / 'learning_compensation', output / 'code_snapshot' / 'learning_compensation',
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        provenance = source / 'deployment_provenance.json'
        if provenance.exists():
            shutil.copyfile(provenance, output / 'deployment_provenance.json')
        atomic_json(output / 'environment.json', dict(python=sys.version, torch=str(torch.__version__),
            cuda_build=torch.version.cuda, cudnn=torch.backends.cudnn.version(), numpy=np.__version__,
            platform=platform.platform(), precision='FP32', deterministic=True, tf32=False, gpu=gpu_snapshot()))
        with (output / 'requirements.lock').open('w') as stream:
            subprocess.run([sys.executable, '-m', 'pip', 'freeze'], stdout=stream, check=True)
    train_data.normalization = norm
    generator = torch.Generator().manual_seed(c['seed'])
    loader = DataLoader(train_data, batch_size=c['batch_size'], shuffle=True,
                        num_workers=0, generator=generator, drop_last=False)
    validation = TrajectoryValidation(splits['validation'], c.get('max_integration_gap_s', .3))
    model = make_model(c['model'], len(FEATURE_NAMES)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=c['learning_rate'], weight_decay=c['weight_decay'])
    displacement = None
    if c.get('displacement', {}).get('weight', 0) > 0:
        from .displacement import SequenceDisplacement
        displacement = SequenceDisplacement(splits['train'], norm, c['displacement'],
                                            c['seed'], c['inference_seed'], device)
        atomic_json(output / 'displacement_contract.json', displacement.contract)
    inference_supervision = None
    if c.get('inference_supervision_weight', 0) > 0:
        from .inference_supervision import InferenceSupervision
        inference_supervision = InferenceSupervision(norm, c['inference_seed'], device)
        atomic_json(output / 'inference_supervision_contract.json', dict(
            weight=c['inference_supervision_weight'], variance_m2ps2=inference_supervision.variance,
            equation='mean(||(I-P_body)(DDIM(x)*y_std+y_mean-label_body)||^2)/3/variance',
            sampler='same shuffled training batch as reconstruction, all training endpoints once per epoch',
            initial_latent='original model.predict fixed pure Gaussian seed 17; no labels',
            ddim_steps=c['model']['sampling_steps']))
    if checkpoint:
        model.load_state_dict(checkpoint['state_dict'], strict=True)
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        for state in optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value) and key != 'step':
                    state[key] = value.to(device)
        restore_rng(checkpoint['rng_state'], generator)
    first = read_json(Path(splits['train'][0]['path']).parent / 'manifest.json')
    base = dict(schema_version=1, model_config=c['model'],
                normalization={k: v.tolist() for k, v in norm.items()}, feature_names=FEATURE_NAMES,
                window=first['config']['window'], estimator_lock=first['estimator_lock'],
                required_ros_params=first['config']['estimator']['required_ros_params'],
                split_sha256=sha256(split_path), inference_seed=c['inference_seed'], training_config=c,
                torch_version=str(torch.__version__), numpy_version=np.__version__,
                source_contract=signature, primary_mode='weak')
    stop = {'requested': False}
    def request_stop(_sig, _frame):
        stop['requested'] = True
        print('Stop requested: finishing this epoch before saving a resumable checkpoint.', flush=True)
    previous_handlers = {}
    for sig in (signal.SIGTERM, signal.SIGINT):
        previous_handlers[sig] = signal.signal(sig, request_stop)
    run_start = time.perf_counter()
    total_steps = c['epochs'] * len(loader)
    try:
        for epoch in range(start_epoch, c['epochs']):
            epoch_start = time.perf_counter()
            if device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(device)
            model.train()
            loss_sum = count = reconstruction_sum = displacement_sum = inference_sum = 0
            for batch, (x, y) in enumerate(loader, 1):
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad(set_to_none=True)
                reconstruction = model.loss(x, y)  # Original clean-residual MSE, unchanged.
                displacement_loss = displacement.loss(model, global_step) if displacement else x.new_zeros(())
                inference_loss = inference_supervision.loss(model, x, y) if inference_supervision else x.new_zeros(())
                loss = (reconstruction + c.get('displacement', {}).get('weight', 0) * displacement_loss
                        + c.get('inference_supervision_weight', 0) * inference_loss)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite training loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), c['gradient_clip'], error_if_nonfinite=True)
                optimizer.step()
                loss_sum += loss.item() * len(x)
                reconstruction_sum += reconstruction.item() * len(x)
                displacement_sum += displacement_loss.item() * len(x)
                inference_sum += inference_loss.item() * len(x)
                count += len(x)
                global_step += 1
                if batch % c.get('progress_interval_batches', 10) == 0 or batch == 1 or batch == len(loader):
                    elapsed = elapsed_before + time.perf_counter() - run_start
                    progress.update(stage='training', epoch=epoch + 1, completed_epochs=epoch,
                        batch=batch, total_batches=len(loader), global_step=global_step,
                        total_steps=total_steps, overall_fraction=global_step / total_steps,
                        training_loss_running=loss_sum / count, elapsed_seconds=elapsed,
                        eta_seconds=elapsed / global_step * (total_steps - global_step), best=best,
                        gpu_allocated_mib=torch.cuda.memory_allocated(device) / 2**20 if device.type=='cuda' else 0.)
                    atomic_json(output / 'progress.json', progress)
            validation_start = time.perf_counter()
            def report_validation(done, total, name):
                progress.update(stage='validation', validation_trajectory=done,
                                validation_trajectories=total, validation_current=name)
                atomic_json(output / 'progress.json', progress)
            scores = validation.evaluate(model, norm, device, c['batch_size'], c['inference_seed'],
                                          progress=report_validation)
            weak, raw = scores['metrics']['weak'], scores['metrics']['raw']
            row = dict(epoch=epoch + 1, training_loss=loss_sum / count,
                training_reconstruction_mse=reconstruction_sum / count,
                training_displacement_mse=displacement_sum / count,
                training_inference_mse=inference_sum / count,
                validation_velocity_rmse_mps=weak['velocity_rmse_3d_mps'],
                validation_position_rmse_m=weak['position_rmse_3d_m'],
                validation_endpoint_error_m=weak['endpoint_error_mean_m'],
                raw_validation_velocity_rmse_mps=raw['velocity_rmse_3d_mps'],
                raw_validation_position_rmse_m=raw['position_rmse_3d_m'],
                raw_validation_endpoint_error_m=raw['endpoint_error_mean_m'],
                learning_rate=optimizer.param_groups[0]['lr'], epoch_duration_s=time.perf_counter()-epoch_start,
                validation_duration_s=time.perf_counter()-validation_start,
                gpu_allocated_mib=torch.cuda.memory_allocated(device)/2**20 if device.type=='cuda' else 0.,
                gpu_reserved_mib=torch.cuda.memory_reserved(device)/2**20 if device.type=='cuda' else 0.,
                gpu_peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else 0.,
                gpu=gpu_snapshot(), metrics=scores['metrics'])
            history.append(row)
            metrics_dir = output / 'validation_epochs'
            metrics_dir.mkdir(exist_ok=True)
            atomic_json(metrics_dir / ('epoch_%03d.json' % (epoch + 1)), scores)
            payload = dict(base, state_dict=model.state_dict(), epoch=epoch + 1)
            for criterion, metric in [('velocity', weak['velocity_rmse_3d_mps']), ('position', weak['position_rmse_3d_m'])]:
                if best[criterion]['value'] is None or metric < best[criterion]['value']:
                    best[criterion] = dict(value=metric, epoch=epoch + 1)
                    atomic_torch_save(output / ('best_' + criterion + '.pt'),
                                      dict(payload, selection_metric='weak_validation_' + criterion, selection_value=metric))
            elapsed = elapsed_before + time.perf_counter() - run_start
            atomic_torch_save(output / 'last.pt', dict(payload, optimizer_state_dict=optimizer.state_dict(),
                rng_state=capture_rng(generator), global_step=global_step, best=best, history=history,
                elapsed_training_seconds=elapsed, resume_boundary='completed_epoch'))
            with (output / 'history.jsonl').open('a') as stream:
                stream.write(json.dumps(row, allow_nan=False) + '\n')
            progress.update(stage='epoch_complete', epoch=epoch+1, completed_epochs=epoch+1,
                            best=best, latest_validation=weak, elapsed_seconds=elapsed)
            atomic_json(output / 'progress.json', progress)
            print(json.dumps({k:v for k,v in row.items() if k not in ('metrics','gpu')}, allow_nan=False), flush=True)
            if stop['requested'] or (stop_after_epoch and epoch + 1 >= stop_after_epoch):
                break
        completed = history[-1]['epoch'] if history else start_epoch
        if completed == c['epochs'] and finalize:
            progress['stage'] = 'generating_reports'
            atomic_json(output / 'progress.json', progress)
            from .summary import finalize_run
            finalize_run(output, validation, device, c)
        progress.update(stage='complete' if completed == c['epochs'] else 'stopped_after_epoch',
                        completed_epochs=completed, best=best)
        atomic_json(output / 'progress.json', progress)
        return history
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--resume', action='store_true', help='Resume last completed epoch, including optimizer and all RNG states')
    args = parser.parse_args()
    try:
        train(args.split, args.config, args.output, args.resume)
    except Exception as error:
        out = Path(args.output)
        if out.exists():
            (out / 'failure.txt').write_text(traceback.format_exc())
            atomic_json(out / 'failure.json', dict(stage='failed', error=str(error), pid=os.getpid()))
        raise


if __name__ == '__main__':
    main()
