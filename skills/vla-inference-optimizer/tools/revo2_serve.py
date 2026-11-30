"""Serve a declared new adaptation through the target's unchanged PolicyServer."""

import argparse
import asyncio
import json
from _revo2_cli import add_model_arguments, parse_model_arguments, file_path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    add_model_arguments(p)
    p.add_argument('--backend',choices=('native','graph'),required=True)
    p.add_argument('--config',type=file_path)
    p.add_argument('--native-plans',type=file_path)
    p.add_argument('--validation-noise',type=file_path)
    p.add_argument('--port',type=int,default=18851)
    args=parse_model_arguments(p)
    config = None
    if args.backend == 'graph':
        if args.config is None:
            p.error('--backend graph requires an explicit --config')
        try:
            config = json.loads(args.config.read_text())
            if config['model'] != args.model:
                p.error('configuration/checkpoint model mismatch')
            if not isinstance(config['structures'], list) or not isinstance(config['operators'], list):
                p.error('configuration structures and operators must be lists')
        except (ValueError, KeyError, TypeError) as error:
            p.error(f'invalid --config: {error}')
    import torch
    torch.set_num_threads(4)
    from vla_inference.adapters.internvla_a15.native import load_policy,load_service_module,configure_validation_noise
    wire=load_service_module(args.target)
    adapter=load_policy(wire,args.model,source=args.source,checkpoint=args.checkpoint,vlm_path=args.vlm_path)
    if args.native_plans:
        from vla_inference.validation.autotune import restore_native_plans
        restore_native_plans(json.loads(args.native_plans.read_text()))
    if args.validation_noise:
        configure_validation_noise(adapter,args.validation_noise)
        # Keep native noise injection across independently switchable sample routes.
        import numpy as np
        import torch
        noise=torch.from_numpy(np.load(args.validation_noise,allow_pickle=False)).to(adapter.device)
        adapter.policy.model.sample_noise=lambda shape,device:noise.clone()
    deployment=None
    if args.backend=='graph':
        from vla_inference.adapters.internvla_a15.deployment import Deployment
        deployment=Deployment(adapter.policy.model,structures=config['structures'],
                              operators=config['operators'],capacity=config.get('capacity',4))
        deployment.enable()
    server=wire.PolicyServer(adapter)
    server.metadata.update(acceleration=args.backend,config=str(args.config) if args.config else None,
                           validation_noise=bool(args.validation_noise))
    try:
        asyncio.run(wire.serve_forever(server,'127.0.0.1',args.port))
    finally:
        if deployment:
            deployment.disable()


if __name__=='__main__':
    main()
