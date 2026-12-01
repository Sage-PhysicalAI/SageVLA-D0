import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vla_inference.adapters.internvla_a15.native import (
    configure_validation_noise, load_policy, load_service_module,
)


def test_native_loader_requires_explicit_resources_and_preserves_standard_backend():
    calls = []
    result = SimpleNamespace(policy=SimpleNamespace(model=SimpleNamespace(
        config=SimpleNamespace(inference_backend='standard'))))

    def checkpoint(*args, **kwargs):
        calls.append((args, kwargs))
        return result

    wire = SimpleNamespace(InternVLAPolicyAdapter=SimpleNamespace(from_checkpoint=checkpoint))
    with pytest.raises(ValueError, match='Explicit model resources required'):
        load_policy(wire, 'revo2_base')
    assert not calls
    assert load_policy(wire, 'revo2_base', checkpoint='/base',
                       source='/native-source', vlm_path='/processor') is result
    assert load_policy(wire, 'revo2_force', checkpoint='/force',
                       source='/explicit-source', vlm_path='/other-processor') is result
    assert calls[0] == ((Path('/base'),), {'internvla_src': Path('/native-source'),
        'vlm_path': Path('/processor'), 'inference_backend': 'standard'})
    assert calls[1][0] == (Path('/force'),)
    assert calls[1][1]['internvla_src'] == Path('/explicit-source')
    assert calls[1][1]['vlm_path'] == Path('/other-processor')
    with pytest.raises(ValueError, match='explicitly'):
        load_policy(wire, 'guess')
    result.policy.model.config.inference_backend = 'optimized'
    with pytest.raises(ValueError, match='standard native'):
        load_policy(wire, 'revo2_base', checkpoint='/base',
                    source='/native-source', vlm_path='/processor')


def test_service_module_is_loaded_from_requested_file_and_cleans_up_failed_import(tmp_path):
    source = tmp_path / 'EmbodiedDeployment/playground/policy/internvla_a15_server.py'
    source.parent.mkdir(parents=True)
    source.write_text('from dataclasses import dataclass\n@dataclass\nclass Fixture:\n    native: bool = True\n')
    original_path = list(sys.path)
    original_module = sys.modules.get('vla_readaptation_native_service')
    try:
        wire = load_service_module(tmp_path)
        assert Path(wire.__file__) == source
        assert wire.Fixture().native
        previous_path = list(sys.path)
        source.write_text('raise RuntimeError("fixture import failed")\n')
        with pytest.raises(RuntimeError, match='fixture import failed'):
            load_service_module(tmp_path)
        assert sys.path == previous_path
        assert sys.modules['vla_readaptation_native_service'] is wire
    finally:
        sys.path[:] = original_path
        if original_module is None:
            sys.modules.pop('vla_readaptation_native_service', None)
        else:
            sys.modules['vla_readaptation_native_service'] = original_module


def test_validation_noise_is_owned_and_does_not_silently_override_supplied_noise(tmp_path):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))

        def sample_actions(self, *args, noise):
            return noise

    adapter = SimpleNamespace(policy=SimpleNamespace(model=Model()))
    path = tmp_path / 'noise.npy'
    np.save(path, np.ones((1, 50, 32), dtype=np.float32))
    configure_validation_noise(adapter, path)
    adapter.policy.model.sample_actions().zero_()
    assert torch.equal(adapter.policy.model.sample_actions(), torch.ones(1, 50, 32))
    with pytest.raises(ValueError, match='already supplies'):
        adapter.policy.model.sample_actions(noise=torch.zeros(1))
    with pytest.raises(ValueError, match='already supplies'):
        adapter.policy.model.sample_actions(*range(8))
    np.save(path, np.ones((50, 32), dtype=np.float32))
    with pytest.raises(ValueError, match='float32'):
        configure_validation_noise(adapter, path)


def test_active_adapter_cannot_install_archived_complete_routes():
    for name in ('graph', 'execution', 'config'):
        assert importlib.util.find_spec('vla_inference.adapters.internvla_a15.' + name) is None
