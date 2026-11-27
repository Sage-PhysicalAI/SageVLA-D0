"""A1.5 action98 inference through the official Bench2Dex JSON protocol."""
from release_paths import CHECKPOINT_ROOT, WAN
import argparse
import json
import os
import socket
import time
from pathlib import Path

import numpy as np
import torch
import adapter98 as native_module
from adapter98 import ROBOT, canonical_mapping
NativeAdapter = getattr(native_module, "Native98", None) or getattr(native_module, "Sharpa98")
from data98 import CAMERAS
from pipeline98 import EvalPipeline98, collate_eval
from ego98_joint_text.policy import construct
from ego98_joint_text.contract import require_complete_student_shapes
from ego98_posttrain.data98 import TaskNormalization
from policy_rpc import json_to_numpy, send_message as raw_send_message
from rpc_transport import Disconnected, session, receive_or_disconnect, send_or_disconnect
OUTPUT_ROOT = None
def send_message(sock, value):
    return send_or_disconnect(raw_send_message, sock, value)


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
    parser.add_argument('--expected-step', type=int, default=10000)
    parser.add_argument('--port', type=int, default=19000)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--execute-steps', type=int, default=10)
    args = parser.parse_args()
    global OUTPUT_ROOT
    OUTPUT_ROOT = args.output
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
    if payload['step'] != args.expected_step or payload['schema'] != 'bench2dex_joint98_text_complete_v1':
        raise ValueError('not the fixed benchmark posttraining checkpoint')
    source, target = payload['model'], policy.state_dict()
    require_complete_student_shapes({k:v.shape for k,v in source.items()}, {k:v.shape for k,v in target.items()})
    with torch.no_grad():
        for key, value in target.items():
            if value.dtype != source[key].dtype:
                raise ValueError('checkpoint dtype mismatch')
            value.copy_(source[key])
            if not torch.equal(value.cpu(),source[key]):raise ValueError('student copy differs:'+key)
    plan=json.loads((Path(__file__).resolve().parents[1]/'PLAN.json').read_text())
    assert plan['single'] and not plan['joint'] and plan['id']=='60' and args.expected_step==10000 and args.checkpoint.resolve()==(CHECKPOINT_ROOT / plan['checkpoint']).resolve()
    assert payload['recipe']['action_video_fast_weights']==[1,1,0.1] and payload['recipe']['initialization_step']==310000 and payload['recipe']['tokenize_state'] is True
    stats = payload['statistics']
    del source, target, payload
    policy.eval()
    pipeline = EvalPipeline98(os.environ['INTERNVLA_QWEN_PATH'], stats)
    norm = TaskNormalization(stats[ROBOT])
    active = [n for n, (_, enabled) in canonical_mapping().items() if enabled]
    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(('127.0.0.1', args.port))
    listener.listen(1)
    listener.settimeout(3600)
    connect_address = '127.0.0.1'
    (args.output / 'READY.json').write_text(json.dumps(dict(passed=True, checkpoint=str(args.checkpoint),
        task_id='60',pretraining_step=310000,loss_action_video_fast=[1,1,0.1],student_entries=951,statistics_task='60',step=args.expected_step, port=args.port, copied_student_exact=True, model_cuda_bytes=torch.cuda.memory_allocated(), execute_steps=args.execute_steps, prediction_horizon=50,
        connect_address=connect_address, timestamp=time.time())))
    queries = 0
    while True:
        try:
            connection, _ = listener.accept()
        except socket.timeout:
            continue
        connection.settimeout(1800)
        with connection, session(args.output/'TRANSPORT_ERRORS.jsonl'):
            while True:
                request = receive_or_disconnect(receive, connection)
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
                        adapter = NativeAdapter(observation['joint_names'], active)
                        state, state_mask = adapter.pack(observation['joint_action']['vector'])
                        images = [np.asarray(observation['observation'][c]['rgb']) for c in CAMERAS]
                        if any(v.dtype != np.uint8 or v.ndim != 3 or v.shape[2] != 3 or v.max() == v.min() for v in images):
                            raise ValueError('four real RGB observations required')
                        task = request.get('instruction') or observation['language']
                        if not task.strip():
                            raise ValueError('missing instruction')
                        mask = np.broadcast_to(np.asarray(adapter.action_mask), (50,98)).copy()
                        sample = {'observation.state': np.asarray(state, np.float32),
                                  'state_mask': np.asarray(state_mask), 'action_mask': mask,
                                  'images': images, 'task': task}
                        batch = {k: v.cuda() for k,v in collate_eval([pipeline(sample)]).items()}
                        with torch.inference_mode():
                            predicted = policy.predict_action_chunk(batch).cpu()[0]
                        physical = norm.transform('action', predicted, torch.as_tensor(mask), inverse=True)
                        result = np.asarray([adapter.unpack_action(row.tolist()) for row in physical[:args.execute_steps]], np.float32)
                        if not np.isfinite(result).all() or result.shape != (args.execute_steps,len(observation['joint_names'])):
                            raise ValueError('invalid native action chunk')
                        queries += 1
                        with (args.output / 'queries.jsonl').open('a') as out:
                            out.write(json.dumps(dict(query=queries, seconds=time.monotonic()-started, timestamp=time.time()))+'\n')
                    else:
                        raise ValueError('unsupported command')
                    send_message(connection, {'result': result})
                except Disconnected:
                    raise
                except Exception as exc:
                    try:
                        send_message(connection, {'error': type(exc).__name__+':'+str(exc)})
                    except Disconnected:
                        pass
                    raise


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        import traceback
        root=OUTPUT_ROOT
        if root is not None and root.is_dir():
            (root/'PRIMARY.json').write_text(json.dumps(dict(error=type(exc).__name__+':'+str(exc),
                primary=traceback.format_exc()[-10000:],timestamp=time.time()),indent=2))
        raise
