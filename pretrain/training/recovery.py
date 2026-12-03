"""Complete-state validation, variable accepted save, exact issued RNG handoff."""
import json
from pathlib import Path
from full_pool_sampler import migrate_frontier

def validate_bound_payload(payload,binding):
    step=binding['start_step'];saved=binding['saved_counters']
    assert binding['passed'] and binding['metadata_accepted']
    assert 200000<=step<600000 and step%5000==0
    assert payload['recipe']==binding['source_recipe'] and payload['versions']==binding['source_recipe']['versions']
    assert payload['step']==step and payload['drained'] is True
    assert len(payload['model'])==951 and len(payload['optimizer']['state'])==949
    assert len(payload['rank_rng'])==64 and len(payload['loader_rng'])==64
    assert [r['rank'] for r in payload['rank_rng']]==list(range(64))
    assert all(r['pending']==0 for r in payload['rank_rng'])
    assert payload['scheduler']['last_epoch']==step
    assert all(int(s['step'])==step for s in payload['optimizer']['state'].values())
    s=payload['sampler']
    assert [s['step'],s['route_origin'],s['trajectory']['origin'],s['m1_count']]==saved
    assert s['step']==s['route_origin']+step

def validate_restore_recipe(payload,expected,path):
    root=Path(__file__).resolve().parent
    binding=json.loads((root/'RESUME_BINDING.json').read_text())
    assert str(path)==expected['resume_checkpoint']==binding['resume_checkpoint']
    assert expected['start_step']==binding['start_step']
    validate_bound_payload(payload,binding)

def validate_handoff_state(saved,root):
    root=Path(root)
    binding=json.loads((root/'RESUME_BINDING.json').read_text())
    proof=json.loads((root/'FRONTIER_CAPTURE.json').read_text())
    issued=json.loads((root/'ISSUED_FRONTIER.json').read_text())
    start=json.loads((root/'START_STATE.json').read_text())
    assert proof['passed'] and proof['owned_zero'] and proof['all8_terminal'] and proof['input_replay'] is False
    assert [saved['step'],saved['route_origin'],saved['trajectory']['origin'],saved['m1_count']]==binding['saved_counters']
    assert issued['step']==proof['input_route_start']
    assert issued['route_origin']==binding['source_recipe']['route_start']
    assert proof['unreplayed_batches']==issued['step']-saved['step']
    for k in ('catalog','world_size','microbatch','accum','gbs','vqa_fraction','total_steps','trajectory_end'):
        assert json.dumps(saved[k])==json.dumps(issued[k]),k
    assert (issued['trajectory']['origin']-saved['trajectory']['origin']+
        issued['m1_count']-saved['m1_count']==proof['unreplayed_batches']*256)
    migrated = migrate_frontier(issued, optimizer_step=binding['start_step'],
                                route_origin=binding['source_recipe']['route_start'])
    assert start == json.loads(json.dumps(migrated))
    return start
