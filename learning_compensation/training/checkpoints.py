"""Atomic checkpoints and complete RNG state; does not alter model equations."""
import os
import random
from pathlib import Path
import numpy as np
import torch


def atomic_torch_save(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('wb') as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def capture_rng(generator):
    ns = np.random.get_state()
    return dict(python=random.getstate(), numpy=dict(kind=ns[0], keys=ns[1].tolist(),
                position=ns[2], has_gauss=ns[3], cached_gaussian=ns[4]),
                torch_cpu=torch.get_rng_state(),
                torch_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                loader_generator=generator.get_state())


def restore_rng(state, generator):
    random.setstate(state['python'])
    ns = state['numpy']
    np.random.set_state((ns['kind'], np.asarray(ns['keys'], dtype=np.uint32),
                         ns['position'], ns['has_gauss'], ns['cached_gaussian']))
    torch.set_rng_state(state['torch_cpu'].cpu())
    if state['torch_cuda']:
        torch.cuda.set_rng_state_all([x.cpu() for x in state['torch_cuda']])
    generator.set_state(state['loader_generator'].cpu())
