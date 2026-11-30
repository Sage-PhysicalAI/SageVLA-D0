"""Serve the target's standard policy on loopback; no acceleration is installed."""

import argparse
import asyncio
from _revo2_cli import add_model_arguments, parse_model_arguments, file_path


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(result)
    result.add_argument('--port', type=int, default=8800)
    result.add_argument('--validation-noise', type=file_path, help='fixed FP32 fixture for offline checks only')
    return result


def main():
    args = parse_model_arguments(parser())
    from vla_inference.adapters.internvla_a15.native import (
        configure_validation_noise, load_policy, load_service_module,
    )
    wire = load_service_module(args.target)
    adapter = load_policy(wire, args.model, checkpoint=args.checkpoint,
                          source=args.source, vlm_path=args.vlm_path)
    if args.validation_noise:
        configure_validation_noise(adapter, args.validation_noise)
    server = wire.PolicyServer(adapter)
    server.metadata.update(acceleration='native', validation_noise=bool(args.validation_noise))
    asyncio.run(wire.serve_forever(server, '127.0.0.1', args.port))


if __name__ == '__main__':
    main()
