"""Recover Dexora instructions without modifying the original dataset.

Merged annotation JSONL files retain export order but restart episode_index
inside each source export. A dictionary keyed by that local ID loses records.
Bind each ordered annotation to its global episode and verify the stored action
name before accepting its instruction.
"""
from collections import defaultdict
from pathlib import Path
import json


def episode_tasks(root, episodes, tasks):
    path = Path(root) / 'meta/episode_instruction_mapping.jsonl'
    annotations = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len(annotations) != len(episodes):
        raise ValueError('Dexora ordered annotation count differs from episode count')
    by_text = defaultdict(list)
    for row in tasks:
        by_text[row['task']].append(row['task_index'])
    texts, output, remaps = {}, [], {}
    for ordinal, (episode, annotation) in enumerate(zip(episodes, annotations)):
        if episode['episode_index'] != ordinal:
            raise ValueError('Dexora ordered annotations require contiguous global episode indices')
        text = annotation.get('instruction')
        action = annotation.get('action_name')
        if not isinstance(text, str) or not text.strip() or not isinstance(action, str) or not action:
            raise ValueError(f'Dexora annotation {ordinal} lacks an instruction or action name')
        source_ids = set(by_text.get(action, []) + by_text.get(text, []))
        if not source_ids:
            raise ValueError(f'Dexora annotation {ordinal} cannot be bound to its stored task')
        if text not in texts:
            texts[text] = len(output)
            output.append({'task_index': texts[text], 'task': text})
        remaps[ordinal] = {source_id: texts[text] for source_id in source_ids}
        episode['tasks'] = [text]
    return output, remaps
