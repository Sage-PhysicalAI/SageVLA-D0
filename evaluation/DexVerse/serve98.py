"""A1.5 action98 inference through the official Bench2Dex JSON protocol."""
from release_paths import WAN
import argparse
import json
import os
import socket
import time
from pathlib import Path

import numpy as np
import torch
from data98 import ROBOT, INSTRUCTIONS
from pipeline98 import EvalPipeline98, collate_eval
from ego98_joint_text.policy import construct
from ego98_joint_text.contract import require_complete_student_shapes
from ego98_posttrain.data98 import TaskNormalization
from policy_rpc import json_to_numpy, send_message


def receive(sock):
    def exact(n):
        chunks = bytearray()
        while len(chunks) < n:
            chunk = sock.recv(n - len(chunks))
            if not chunk:
                if not chunks:
                    return None
                raise ConnectionError('truncated message')
            chunks.extend(chunk)
        return bytes(chunks)
    header = exact(4)
    if header is None:
        return None
    n = int.from_bytes(header, 'big')
    if not 0 < n < 32 * 1024**2:
        raise ValueError('unexpected RPC length')
    payload = exact(n)
    if payload is None:
        raise ConnectionError('missing message body')
    return json_to_numpy(payload.decode())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--expected-step', type=int, default=60000)
    parser.add_argument('--port', type=int, default=19020)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--execute-steps', type=int, default=10)
    args = parser.parse_args()
    if not 1 <= args.execute_steps <= 50:
        raise ValueError('invalid receding horizon')
    args.output.mkdir(exist_ok=False)
    complete = json.loads((args.checkpoint.parent / 'COMPLETE.json').read_text())
    if not complete['passed'] or complete['step'] != args.expected_step:
        raise ValueError('incomplete or wrong checkpoint')
    torch.set_num_threads(2)
    policy = construct(os.environ['INTERNVLA_QWEN_PATH'],
                       str(WAN), 'cuda')
    payload = torch.load(args.checkpoint, mmap=True, map_location='cpu', weights_only=False)
    if payload['step'] != args.expected_step or payload['schema'] != 'dexverse_eef_faas98_text_complete_v1':
        raise ValueError('not the fixed benchmark posttraining checkpoint')
    source, target = payload['model'], policy.state_dict()
    require_complete_student_shapes({k:v.shape for k,v in source.items()}, {k:v.shape for k,v in target.items()})
    with torch.no_grad():
        for key, value in target.items():
            if value.dtype != source[key].dtype:
                raise ValueError('checkpoint dtype mismatch')
            value.copy_(source[key])
    stats = payload['statistics']
    del source, target, payload
    policy.eval()
    pipeline = EvalPipeline98(os.environ['INTERNVLA_QWEN_PATH'], stats)
    norm = TaskNormalization(stats[ROBOT])
    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(('127.0.0.1', args.port))
    listener.listen(1)
    listener.settimeout(3600)
    connect_address = '127.0.0.1'
    (args.output / 'READY.json').write_text(json.dumps(dict(passed=True, checkpoint=str(args.checkpoint),
        step=args.expected_step, port=args.port, execute_steps=args.execute_steps, prediction_horizon=50,
        connect_address=connect_address, timestamp=time.time())))
    queries = 0
    while True:
        connection, _ = listener.accept()
        connection.settimeout(1800)
        with connection:
            while True:
                request = receive(connection)
                if request is None:
                    break
                try:
                    command = request['command']
                    if command == 'close':
                        send_message(connection, {'result': None})
                        break
                    if command == 'finish_evaluation':
                        (args.output/'FINISHED.json').write_text(json.dumps(dict(queries=queries, timestamp=time.time())))
                        send_message(connection, {'result': None})
                        return
                    if command == 'reset':
                        seed = request.get('seed')
                        torch.manual_seed(42 if seed is None else int(seed))
                        policy.reset()
                        result = None
                    elif command == 'update_after_action':
                        result = None
                    elif command == 'get_action_chunk':
                        started = time.monotonic()
                        observation = request['observation']
                        if observation['task_id'] not in INSTRUCTIONS or observation.get('protocol') != 'dexverse98_v0_v1':
                            raise ValueError('unexpected evaluation task/protocol')
                        state=np.asarray(observation['state98'],np.float32)
                        state_mask=np.asarray(observation['state_mask'],bool)
                        images=[np.asarray(v) for v in observation['images']]
                        if state.shape!=(98,) or state_mask.shape!=(98,) or state_mask[:16].any() or len(images) not in (2,3):
                            raise ValueError('invalid state98 or camera contract')
                        if not np.isfinite(state).all() or np.any(state[~state_mask]):raise ValueError('invalid masked state')
                        if any(v.dtype!=np.uint8 or v.ndim!=3 or v.shape[2]!=3 or np.ptp(v)<10 for v in images):
                            raise ValueError('real RGB required')
                        mask=np.broadcast_to(state_mask,(50,98)).copy()
                        sample={'observation.state':state,'state_mask':state_mask,'action_mask':mask,
                                'images':images,'task':INSTRUCTIONS[observation['task_id']],
                                'sides':observation['sides'],'camera_names':observation['camera_names']}
                        batch = {k: v.cuda() for k,v in collate_eval([pipeline(sample)]).items()}
                        with torch.inference_mode():
                            predicted = policy.predict_action_chunk(batch).cpu()[0]
                        physical = norm.transform('action', predicted, torch.as_tensor(mask), inverse=True)
                        result=physical[:args.execute_steps].numpy().astype(np.float32)
                        if not np.isfinite(result).all() or result.shape!=(args.execute_steps,98):
                            raise ValueError('invalid action98 chunk')
                        queries += 1
                        with (args.output / 'queries.jsonl').open('a') as out:
                            out.write(json.dumps(dict(query=queries, seconds=time.monotonic()-started, timestamp=time.time()))+'\n')
                    else:
                        raise ValueError('unsupported command')
                    send_message(connection, {'result': result})
                except Exception as exc:
                    send_message(connection, {'error': type(exc).__name__+':'+str(exc)})
                    raise


if __name__ == '__main__':
    main()
