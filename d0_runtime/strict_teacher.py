"""Independent fail-closed teacher factory. Original production files stay intact."""
from contextlib import contextmanager
import json
from pathlib import Path
import threading

import torch
from torch import nn
from safetensors import safe_open
from lerobot.policies.internvla_a1_5.wan_model import WanVideoModel
from lerobot.policies.internvla_a1_5.wan.modules.model import WanModel
from lerobot.policies.internvla_a1_5.wan.modules import vae2_2

VERSION = 'wan22-ti2v5b-strict-local-v1'
from release_paths import WAN as ROOT
LOCK = threading.RLock()

def validate_paths(checkpoint_path, vae_path, config_path):
    root = Path(checkpoint_path)
    config = Path(config_path or checkpoint_path)
    vae = Path(vae_path)
    if root != ROOT or config != ROOT or vae != ROOT / 'Wan2.2_VAE.pth':
        raise ValueError('Teacher paths must match the explicit staged GPFS contract')
    if not (root / 'config.json').is_file() or not vae.is_file():
        raise FileNotFoundError('Explicit teacher config/VAE missing')
    index = json.loads((root / 'diffusion_pytorch_model.safetensors.index.json').read_text())
    files = sorted(set(index['weight_map'].values()))
    if len(files) != 3 or len(index['weight_map']) != 825:
        raise ValueError('Teacher index population differs from bound model')
    for name in files:
        if Path(name).name != name or not (root / name).is_file():
            raise ValueError('Unsafe or missing teacher shard')
    return root, vae, index, files

def strict_vae_factory(pretrained_path=None, z_dim=16, dim=160, device='cpu', **kwargs):
    # Same production architecture defaults, safe tensor-only checkpoint load.
    cfg = dict(dim=dim, z_dim=z_dim, dim_mult=[1, 2, 4, 4], num_res_blocks=2,
               attn_scales=[], temperal_downsample=[True, True, True], dropout=0.0)
    cfg.update(kwargs)
    if Path(pretrained_path) != ROOT / 'Wan2.2_VAE.pth':
        raise ValueError('VAE path contract mismatch')
    with torch.device('meta'):
        model = vae2_2.WanVAE_(**cfg)
    weights = torch.load(pretrained_path, map_location=device, weights_only=True, mmap=True)
    if not isinstance(weights, dict) or not all(isinstance(v, torch.Tensor) for v in weights.values()):
        raise ValueError('VAE checkpoint is not a tensor-only state dictionary')
    model.load_state_dict(weights, strict=True, assign=True)
    if any(p.is_meta for p in model.parameters()):
        raise RuntimeError('Unmaterialized VAE parameter')
    return model

@contextmanager
def _strict_vae_loading():
    # Process-local bounded substitution only around the existing wrapper ctor;
    # reuse its unchanged 48-channel scale constants and encode/decode methods.
    with LOCK:
        previous = vae2_2._video_vae
        vae2_2._video_vae = strict_vae_factory
        try:
            yield
        finally:
            vae2_2._video_vae = previous

class StrictWanVideoModel(WanVideoModel):
    @classmethod
    def from_pretrained(cls, checkpoint_path, vae_path, config_path=None,
                        device='cuda', precision='bfloat16'):
        if device not in ('cpu', 'cuda') and not str(device).startswith('cuda:'):
            raise ValueError('Explicit supported teacher device required')
        if precision not in ('float32', 'float16', 'bfloat16'):
            raise ValueError('Unsupported teacher precision')
        root, vae_path, index, files = validate_paths(checkpoint_path, vae_path, config_path)
        config = json.loads((root / 'config.json').read_text())
        dtype = {'float32': torch.float32, 'float16': torch.float16, 'bfloat16': torch.bfloat16}[precision]
        with torch.device('meta'):
            wan = WanModel(**config)
        expected = wan.state_dict()
        if set(expected) != set(index['weight_map']):
            raise ValueError('Wan checkpoint/model key mismatch')
        state = {}
        for name in files:
            with safe_open(str(root / name), framework='pt', device='cpu') as f:
                keys = set(f.keys())
                if keys != {k for k, v in index['weight_map'].items() if v == name}:
                    raise ValueError('Wan shard/index key mismatch')
                for key in sorted(keys):
                    tensor = f.get_tensor(key)
                    if tuple(tensor.shape) != tuple(expected[key].shape):
                        raise ValueError('Wan checkpoint/model shape mismatch: ' + key)
                    state[key] = tensor
        wan.load_state_dict(state, strict=True, assign=True)
        del expected, state
        wan.to(device=device, dtype=dtype)
        with _strict_vae_loading():
            vae = vae2_2.Wan2_2_VAE(vae_pth=str(vae_path), device=torch.device(device))
        result = cls.__new__(cls)
        nn.Module.__init__(result)
        result.device, result.precision = torch.device(device), dtype
        result.wan_model, result.vae = wan, vae
        result.pretrained_load_contract = {
            'version': VERSION, 'checkpoint_path': str(root), 'config_path': str(root),
            'vae_path': str(vae_path), 'wan_strict_keys_shapes': True,
            'vae_strict_state_dict': True, 'random_fallback': False,
        }
        return result

@contextmanager
def strict_teacher_factory_for_model():
    """Opt-in factory wiring for a future authorized full-model constructor."""
    from lerobot.policies.internvla_a1_5 import modeling_internvla_a1_5 as module
    with LOCK:
        previous = module.WanVideoModel
        module.WanVideoModel = StrictWanVideoModel
        try:
            yield
        finally:
            module.WanVideoModel = previous
