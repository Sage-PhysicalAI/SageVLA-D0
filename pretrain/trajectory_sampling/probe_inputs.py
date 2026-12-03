"""New wiring checks only. One source per fresh CPU process, no retries.

Uses new middle-of-episode training windows, not archived successful probes.
Exports model-facing tensors only for subsequent joint-model qualification.
"""
from lerobot.datasets.pretraining_layout import asset_name
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
B = Path(os.environ["D0_TRAIN_ADAPTER_ROOT"])
GROUPS = dict(panda_gripper=asset_name("gr00t/panda_gripper"),
              panda_hand=asset_name("gr00t/panda_hand"),
              single_panda_eef=asset_name("gr00t/single_panda_eef"),
              r1pro_default=asset_name("gr00t/r1pro"))
ARM_NAMES = ('gr1_arms_only.CanSort', 'gr1_full_upper_body.Coffee',
             'gr1_full_upper_body.Pouring', 'unitree_g1.LMPnPAppleToPlateDC')


def build(name):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    sys.path[:0] = [str(B / asset_name("source_profiles"))]
    if name in GROUPS:
        directory = B / GROUPS[name]
        sys.path.insert(0, str(directory))
        spec = importlib.util.spec_from_file_location('candidate', directory/'candidate.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules['candidate'] = module
        spec.loader.exec_module(module)
        return module.Candidate(candidate_only=True)
    if name in ('arm_profiles', 'gr1_arms'):
        from config_bridge import build
        return build(name).Candidate(candidate_only=True)
    from legacy_config_bridge import build
    module = build(name)
    return module.Candidate() if name == 'FMB' else module.Candidate(candidate_only=True)


def main(name, attempt):
    dest = ROOT/'input-probes'/f'{name}-{attempt}'
    dest.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    candidate = None
    try:
        import torch
        torch.set_num_threads(1)
        candidate = build(name)
        choices = [(i, r) for i, r in enumerate(candidate.refs)
                   if r['split'] == 'train'
                   and (name != 'arm_profiles' or r['name'] in ARM_NAMES)]
        if name == 'r1pro_default' and attempt == 'bound-episodes':
            bound = json.loads((B / GROUPS[name] / 'bound-episodes.json').read_text())
            choices = [(i,r) for i,r in choices if r['episode_index'] in bound[r['name']]]
        assert choices
        index, ref = choices[len(choices)//2]
        if 'valid_start_runs' in ref:
            a, b = max(ref['valid_start_runs'], key=lambda x: x[1]-x[0])
        else:
            a, b = 0, ref.get('valid_starts', ref.get('eligible_windows'))
        assert b-a >= 4
        base = a + (b-a-4)//2
        values = []
        records = []
        for offset in range(4):
            start = base+offset
            if name in GROUPS or name in ('arm_profiles', 'gr1_arms'):
                out, _ = candidate.read(ref['name'], ref['episode_index'], start, 'train')
            elif name == 'FMB':
                out, _ = candidate.read(ref['episode_index'], start, 'train', draw_ordinal=offset)
            else:
                out, _ = candidate.read(index, start, split='train')
            sequence, state = out['trajectory_sequence_audit'], out['state_text_audit']
            assert sequence['protected_prefix_complete'] and not sequence['synthetic_eos']
            assert sequence['kept_tokens'] <= 1536 and state['full_state_visible']
            assert state['state_dimensions'] == 98 and tuple(out['action'].shape) == (50, 98)
            assert tuple(out['action_mask'].shape) == (50, 98)
            if name == 'r1pro_default' and attempt == 'bound-episodes':
                assert int(out['state_mask'].sum()) == 34
            values.append(out)
            records.append(dict(reference=index, episode=ref.get('episode_index',ref.get('episode')), start=start,
                                name=ref.get('name'), active_state_slots=out['state_mask'].nonzero().flatten().tolist(), sequence=sequence, state=state))
        # Reuse the production mixed join and exact model key allow-list.
        sys.path.insert(0, str(ROOT.parent / "multimodal_batches"))
        from mixed_join import join, MODEL_KEYS
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(os.environ["INTERNVLA_QWEN_PATH"], local_files_only=True)
        batch = join(values,
                     pad_token_id=tokenizer.pad_token_id, padding_side=tokenizer.padding_side)
        assert batch['action'].shape == (4, 50, 98)
        assert batch['observation.input_ids'].shape == (4, 1536)
        assert not torch.cuda.is_initialized()
        with (dest/'batch.pt').open('xb') as f:
            torch.save(batch, f)
        result = dict(passed=True, source=name, records=records, seconds=time.monotonic()-started,
                      batch_shape=[4,50,98], CUDA_used=False, GPU_verified=False,
                      source_semantics_changed=False, statistics_recomputed=False,
                      model_tensor_keys=list(batch), batch_bytes=(dest/'batch.pt').stat().st_size)
        with (dest/'RESULT.json').open('x') as f:
            json.dump(result, f, indent=2)
        print(json.dumps(result), flush=True)
    except BaseException:
        with (dest/'PRIMARY.json').open('x') as f:
            json.dump(dict(passed=False, source=name, traceback=traceback.format_exc()[-12000:]), f)
        raise
    finally:
        if candidate is not None:
            candidate.close()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('source', choices=list(GROUPS)+['arm_profiles','gr1_arms','FMB','Dexora','T-DEX','LabDex'])
    ap.add_argument('--attempt', default='joint-batch')
    args = ap.parse_args()
    main(args.source, args.attempt)
