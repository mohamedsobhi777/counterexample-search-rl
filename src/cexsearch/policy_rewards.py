"""Validate grouped training samples and distinguish policy from judge failures."""
import math
from collections import defaultdict
from .episodes import INFRASTRUCTURE, feedback_from_judgment


def sample_key(row):
    return row['group_id'], row['sample_index']


def validate_samples(requests, samples, config):
    requested = {sample_key(r): r for r in requests}
    sampled = {sample_key(r): r for r in samples}
    if len(requested) != len(requests) or len(sampled) != len(samples):
        raise ValueError('Duplicate training request or sample')
    if not requested or requested.keys() != sampled.keys(): raise ValueError('Incomplete training sample coverage')
    groups = defaultdict(list)
    for key, request in requested.items():
        row = sampled[key]
        for field in ['id', 'source_sha256', 'split', 'group_id', 'sample_index', 'seed', 'request_sha256']:
            if row[field] != request[field]: raise ValueError('Sample/request mismatch: '+field)
        if row['split'] != 'train': raise ValueError('Held-out sample in policy training')
        for field, count in [('prompt_ids', 'prompt_tokens'), ('completion_ids', 'generated_tokens')]:
            if not isinstance(row[field], list) or any(type(x) is not int or x < 0 for x in row[field]):
                raise ValueError('Invalid token IDs')
            if type(row[count]) is not int or len(row[field]) != row[count]:
                raise ValueError('Token count differs from IDs')
        if not row['prompt_ids'] or len(row['completion_ids']) > config['max_new_tokens']:
            raise ValueError('Empty prompt or exceeded generation cap')
        if type(row['seconds']) not in (int, float) or not math.isfinite(row['seconds']) or row['seconds'] < 0:
            raise ValueError('Invalid sample duration')
        if not isinstance(row['response'], str): raise ValueError('Non-text response')
        if row['status'] == 'generated':
            if not row['completion_ids'] or row['prompt_tokens']+config['max_new_tokens'] > config['max_context_tokens']:
                raise ValueError('Generated sample violates context protocol')
            if row['truncated'] is not (row['generated_tokens'] == config['max_new_tokens']):
                raise ValueError('Generation-cap flag differs')
        elif row['status'] == 'context_limit':
            if row['completion_ids'] or row['response'] or row['seconds'] != 0:
                raise ValueError('Context-limited row contains an action')
            if row['prompt_tokens']+config['max_new_tokens'] <= config['max_context_tokens']:
                raise ValueError('False context-limit claim')
        else:
            raise ValueError('Unknown sampling status')
        groups[row['group_id']].append(row)
    for rows in groups.values():
        if sorted(r['sample_index'] for r in rows) != list(range(config['samples_per_source'])):
            raise ValueError('Incomplete training group')
        if any((r['id'], r['source_sha256'], r['prompt_ids']) !=
               (rows[0]['id'], rows[0]['source_sha256'], rows[0]['prompt_ids']) for r in rows):
            raise ValueError('Training group mixes sources or prompts')
    return sampled


def assign_group_rewards(samples, judgments):
    by_key = {sample_key(j): j for j in judgments}
    if len(by_key) != len(judgments) or by_key.keys() != {sample_key(r) for r in samples}:
        raise ValueError('Judgment coverage differs')
    labeled = []; groups = defaultdict(list)
    for sample in samples:
        judgment = by_key[sample_key(sample)]
        feedback_from_judgment(judgment)  # Enforce known status and consistent success flag.
        status = judgment['status']
        reward = None if status in INFRASTRUCTURE | {'context_limit'} else int(judgment['found'])
        row = dict(sample, judge_status=status, reward=reward)
        labeled.append(row); groups[row['group_id']].append(row)
    summaries = []
    for group_id, rows in sorted(groups.items()):
        rows.sort(key=lambda r: r['sample_index'])
        usable = all(r['reward'] is not None for r in rows)
        for row in rows: row['group_eligible_for_update'] = usable
        rewards = [r['reward'] for r in rows]
        category = ('excluded' if not usable else 'all_zero' if not any(rewards)
                    else 'all_one' if all(rewards) else 'mixed')
        summaries.append({'group_id': group_id, 'id': rows[0]['id'],
            'source_sha256': rows[0]['source_sha256'], 'rewards': rewards,
            'eligible_for_update': usable, 'category': category})
    return labeled, summaries
