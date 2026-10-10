"""Select complete eligible reward groups and their matched positive trajectories."""
from collections import defaultdict, Counter


def select_update_data(rows, groups, group_size):
    by_group = defaultdict(list)
    for row in rows:
        if row['split'] != 'train': raise ValueError('Held-out optimizer input')
        by_group[row['group_id']].append(row)
    declared = {g['group_id']: g for g in groups}
    if len(declared) != len(groups) or not groups or by_group.keys() != declared.keys():
        raise ValueError('Reward group coverage differs')
    eligible = []
    for key in sorted(declared):
        group = declared[key]; items = sorted(by_group[key], key=lambda r: r['sample_index'])
        if [r['sample_index'] for r in items] != list(range(group_size)):
            raise ValueError('Incomplete or duplicated reward group')
        if any((r['id'], r['source_sha256']) != (group['id'], group['source_sha256']) for r in items):
            raise ValueError('Group source identity differs')
        if any(r['prompt_ids'] != items[0]['prompt_ids'] for r in items):
            raise ValueError('Group prompts differ')
        rewards = [r['reward'] for r in items]
        if rewards != group['rewards']: raise ValueError('Group rewards differ')
        if any(r is not None and (type(r) is not int or r not in (0, 1)) for r in rewards):
            raise ValueError('Expected binary rewards or explicit missing oracle reward')
        usable = all(r is not None for r in rewards)
        if group['eligible_for_update'] is not usable or any(r['group_eligible_for_update'] is not usable for r in items):
            raise ValueError('Group eligibility contradicts rewards')
        category = 'excluded' if not usable else 'all_zero' if not any(rewards) else 'all_one' if all(rewards) else 'mixed'
        if group['category'] != category: raise ValueError('Wrong reward category')
        if usable:
            for row in items:
                if row['status'] != 'generated' or not row['completion_ids']:
                    raise ValueError('Eligible optimizer sample has no action')
                if (row['judge_status'] == 'wrong_answer') is not bool(row['reward']):
                    raise ValueError('Reward contradicts judge outcome')
            eligible.extend(items)
    positives = [r for r in eligible if r['reward'] == 1]
    return eligible, positives, {'groups': len(groups), 'group_categories': dict(Counter(g['category'] for g in groups)),
        'eligible_sequences': len(eligible), 'successful_sequences': len(positives),
        'eligible_completion_tokens': sum(len(r['completion_ids']) for r in eligible),
        'successful_completion_tokens': sum(len(r['completion_ids']) for r in positives)}
