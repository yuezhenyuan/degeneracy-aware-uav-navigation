import random
import os
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from ..common import new_directory, read_json, sha256, write_json
from ..data.dataset import Windows, load_split
from ..data.features import FEATURE_NAMES
from ..models import make_model


def train(split_path, config_path, output):
    c = read_json(config_path)
    if c['epochs'] < 1 or c['batch_size'] < 1 or c['learning_rate'] <= 0 or c['gradient_clip'] <= 0:
        raise ValueError('Invalid training hyperparameters')
    seed = c['seed']
    # Required by deterministic CUDA matrix operations; set before CUDA init.
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    device = torch.device(c['device'])
    splits = load_split(split_path)
    training = Windows(splits['train'])
    norm = training.fit_normalization()
    training.normalization = norm
    validation = Windows(splits['validation'], norm)
    first_manifest = read_json(Path(splits['train'][0]['path']).parent / 'manifest.json')
    loader = DataLoader(training, batch_size=c['batch_size'], shuffle=True, num_workers=0,
                        generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(validation, batch_size=c['batch_size'], shuffle=False, num_workers=0)
    model = make_model(c['model'], len(FEATURE_NAMES)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=c['learning_rate'])
    directory = new_directory(output)
    write_json(directory / 'config.json', c)
    write_json(directory / 'split.json', read_json(split_path))
    write_json(directory / 'normalization.json', {k: v.tolist() for k, v in norm.items()})
    best = float('inf')
    for epoch in range(c['epochs']):
        model.train()
        loss_sum = count = 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = model.loss(x, y)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), c['gradient_clip'], error_if_nonfinite=True)
            optimizer.step()
            loss_sum += loss.item() * len(x)
            count += len(x)
        model.eval()
        val_error = val_count = 0
        with torch.no_grad():
            scale = torch.tensor(norm['y_std'], dtype=torch.float32, device=device)
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                predicted = model.predict(x, seed=c['inference_seed'])
                error = ((predicted - y) * scale).square().sum()
                if not torch.isfinite(error):
                    raise FloatingPointError('Nonfinite validation prediction')
                val_error += error.item()
                val_count += len(x)
        metric = (val_error / val_count) ** .5
        log = dict(epoch=epoch + 1, training_loss=loss_sum / count, validation_velocity_rmse_mps=metric)
        with (directory / 'history.jsonl').open('a') as stream:
            import json
            stream.write(json.dumps(log, allow_nan=False) + '\n')
        print(log, flush=True)
        if metric < best:
            best = metric
            torch.save(dict(schema_version=1, model_config=c['model'], state_dict=model.state_dict(),
                            normalization={k: v.tolist() for k, v in norm.items()},
                            feature_names=FEATURE_NAMES, window=first_manifest['config']['window'],
                            estimator_lock=first_manifest['estimator_lock'],
                            required_ros_params=first_manifest['config']['estimator']['required_ros_params'],
                            split_sha256=sha256(split_path), epoch=epoch + 1,
                            inference_seed=c['inference_seed'], training_config=c,
                            torch_version=str(torch.__version__), numpy_version=np.__version__),
                       directory / 'best.pt')
