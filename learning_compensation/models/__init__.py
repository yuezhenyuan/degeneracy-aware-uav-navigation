"""Both models expose loss(x, normalized_target) and predict(x, ...)."""
from .gru import GRUResidual
from .diffusion import ConditionalDiffusion


def make_model(config, input_dim):
    kind = config['kind']
    if kind == 'gru':
        return GRUResidual(input_dim, config['hidden_dim'])
    if kind == 'diffusion':
        return ConditionalDiffusion(input_dim, config['hidden_dim'], config['diffusion_steps'], config['sampling_steps'])
    raise ValueError('Unknown model kind: ' + kind)
