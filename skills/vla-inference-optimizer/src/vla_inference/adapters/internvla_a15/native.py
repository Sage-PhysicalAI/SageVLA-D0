"""Load the target's original policy and service without installing acceleration."""

from importlib import util
from pathlib import Path
import sys


def load_service_module(target):
    target = Path(target).resolve()
    deployment = target / 'EmbodiedDeployment'
    source = deployment / 'playground/policy/internvla_a15_server.py'
    if not source.is_file():
        raise ValueError(f'Missing target service entry: {source}')
    sys.path.insert(0, str(deployment))
    spec = util.spec_from_file_location('vla_readaptation_native_service', source)
    module = util.module_from_spec(spec)
    previous = sys.modules.get(spec.name)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        if previous is None:
            sys.modules.pop(spec.name, None)
        else:
            sys.modules[spec.name] = previous
        sys.path.remove(str(deployment))
        raise
    return module


def load_policy(wire, model, *, checkpoint=None, source=None, vlm_path=None):
    if model not in ('revo2_base', 'revo2_force'):
        raise ValueError('Select revo2_base or revo2_force explicitly')
    missing = [name for name, value in (('checkpoint', checkpoint), ('source', source),
                                       ('vlm_path', vlm_path)) if not value]
    if missing:
        raise ValueError('Explicit model resources required: ' + ', '.join(missing))
    adapter = wire.InternVLAPolicyAdapter.from_checkpoint(
        Path(checkpoint),
        internvla_src=Path(source),
        vlm_path=Path(vlm_path),
        inference_backend='standard',
    )
    if adapter.policy.model.config.inference_backend != 'standard':
        raise ValueError('Target loader did not select the standard native backend')
    return adapter


def configure_validation_noise(adapter, path):
    """Explicit offline fixture only; public results own their initial-noise storage."""
    import numpy as np
    import torch

    value = np.load(path, allow_pickle=False)
    if value.shape != (1, 50, 32) or value.dtype != np.float32 or not np.isfinite(value).all():
        raise ValueError('Validation noise must be finite float32 [1,50,32]')
    model = adapter.policy.model
    noise = torch.from_numpy(value.copy()).to(next(model.parameters()).device)
    original = model.sample_actions

    def sample(*args, **kwargs):
        if len(args) > 7 or 'noise' in kwargs:
            raise ValueError('Validation fixture already supplies the initial noise')
        return original(*args, **dict(kwargs, noise=noise.clone()))

    model.sample_actions = sample
    adapter.validation_noise = True
