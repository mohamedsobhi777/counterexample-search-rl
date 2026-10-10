"""Training-only prompt selection; no construction targets enter requests."""
import hashlib
import json
from collections import defaultdict


def select_training_requests(examples, token_rows, partitions, config):
    def key(row): return row['id'], row['source_sha256']
    records = {key(r): r for r in examples}
    audit = {key(r): r for r in token_rows}
    if len(records) != len(examples) or len(audit) != len(token_rows):
        raise ValueError('Duplicate source keys')
    if records.keys() != audit.keys(): raise ValueError('Tokenizer audit source coverage differs')
    if type(config['problems']) is not int or config['problems'] <= 0:
        raise ValueError('Positive problem count required')
    if type(config['samples_per_source']) is not int or config['samples_per_source'] < 2:
        raise ValueError('At least two samples per group required')
    def rank(text): return hashlib.sha256(f"{config['seed']}:{text}".encode()).hexdigest()
    eligible = defaultdict(list); excluded = []
    for source_key, row in records.items():
        if row['split'] != 'train' or partitions.get(row['id']) != 'train':
            raise ValueError('Held-out source in training export')
        lengths = audit[source_key]
        if lengths['split'] != 'train' or lengths['source_kind'] != row['source_kind']:
            raise ValueError('Tokenizer source metadata differs')
        messages = row['messages']
        if len(messages) != 2 or [m['role'] for m in messages] != ['user', 'assistant']:
            raise ValueError('Expected supervised user/assistant record')
        if any(not isinstance(m['content'], str) for m in messages): raise ValueError('Non-text message')
        if type(lengths['prompt_tokens']) is not int or lengths['prompt_tokens'] <= 0:
            raise ValueError('Invalid prompt token count')
        if type(lengths['included']) is not bool: raise ValueError('Invalid context eligibility')
        if not lengths['included'] or lengths['prompt_tokens']+config['max_new_tokens'] > config['max_context_tokens']:
            excluded.append({'id': row['id'], 'source_sha256': row['source_sha256'], 'reason': 'context_limit'})
            continue
        eligible[row['id']].append(row)
    if len(eligible) < config['problems']: raise ValueError('Insufficient eligible training problems')
    selected = [min(eligible[p], key=lambda r: rank(p+':'+r['source_sha256']))
                for p in sorted(eligible, key=rank)[:config['problems']]]
    requests = []
    for row in selected:
        group_id = rank(row['id']+':'+row['source_sha256'])
        for sample in range(config['samples_per_source']):
            payload = {'id': row['id'], 'source_sha256': row['source_sha256'], 'split': 'train',
                'group_id': group_id, 'sample_index': sample,
                'seed': int(rank(group_id+':'+str(sample))[:8], 16),
                'messages': [{'role': 'user', 'content': row['messages'][0]['content']}]}
            payload['request_sha256'] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
            requests.append(payload)
    return requests, {'available_sources': len(records), 'eligible_sources': sum(map(len, eligible.values())),
        'eligible_problems': len(eligible), 'selected_problems': len(selected),
        'groups': len(selected), 'requests': len(requests), 'excluded': excluded}
