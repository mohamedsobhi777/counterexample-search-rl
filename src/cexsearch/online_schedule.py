"""Reward-independent, problem-balanced schedules for fresh policy rollouts."""
import hashlib
import json
from collections import Counter, defaultdict
from .rollouts import select_training_requests


def build_online_schedule(examples, token_rows, partitions, config):
    for field in ['rounds', 'groups_per_round']:
        if type(config[field]) is not int or config[field] <= 0:
            raise ValueError('Positive integer required: '+field)
    # Reuse the complete source/audit/split/message validation from the existing
    # exporter. Its one-source selection is discarded; no rewards are accepted.
    _, coverage = select_training_requests(examples, token_rows, partitions,
        dict(config, problems=1))
    audit = {(r['id'], r['source_sha256']): r for r in token_rows}
    eligible = defaultdict(list)
    for row in examples:
        lengths = audit[row['id'], row['source_sha256']]
        if lengths['included'] and lengths['prompt_tokens']+config['max_new_tokens'] <= config['max_context_tokens']:
            eligible[row['id']].append(row)
    if config['groups_per_round'] > len(eligible):
        raise ValueError('Insufficient distinct eligible problems')
    def rank(*parts):
        return hashlib.sha256(json.dumps([config['seed'], *parts], separators=(',', ':')).encode()).hexdigest()
    problems = sorted(eligible, key=lambda p: rank('problem', p))
    for problem in problems:
        eligible[problem].sort(key=lambda r: rank('source', problem, r['source_sha256']))
    visits = Counter()
    rounds = []
    for round_index in range(config['rounds']):
        requests = []
        for offset in range(config['groups_per_round']):
            problem = problems[(round_index*config['groups_per_round']+offset) % len(problems)]
            row = eligible[problem][visits[problem] % len(eligible[problem])]
            visits[problem] += 1
            group_id = rank('group', round_index, problem, row['source_sha256'])
            for sample in range(config['samples_per_source']):
                payload = dict(id=problem, source_sha256=row['source_sha256'], split='train',
                    group_id=group_id, sample_index=sample,
                    seed=int(rank('sample', group_id, sample)[:8], 16),
                    messages=[dict(role='user', content=row['messages'][0]['content'])])
                payload['request_sha256'] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
                requests.append(payload)
        rounds.append(requests)
    coverage.update(rounds=len(rounds), groups_per_round=config['groups_per_round'],
        groups=sum(visits.values()), requests=sum(map(len, rounds)),
        selected_problems=len(visits), problem_group_counts=dict(sorted(visits.items())),
        selected_unique_sources=len({(r['id'], r['source_sha256']) for batch in rounds for r in batch}))
    return rounds, coverage
