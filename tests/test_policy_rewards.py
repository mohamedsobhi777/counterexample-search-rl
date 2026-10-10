import copy
import pytest
from cexsearch.policy_rewards import validate_samples, assign_group_rewards


def fixture():
    requests = [dict(id='task', source_sha256='source', split='train', group_id='group',
                     sample_index=i, seed=i, request_sha256=str(i)) for i in range(4)]
    samples = [dict(r, prompt_ids=[1, 2], completion_ids=[3, 4], prompt_tokens=2,
                    generated_tokens=2, seconds=.1, response='{}', status='generated', truncated=False)
               for r in requests]
    config = dict(max_new_tokens=8, max_context_tokens=16, samples_per_source=4)
    judgments = [dict(group_id='group', sample_index=i, status='wrong_answer' if i==0 else 'accepted',
                      found=i==0) for i in range(4)]
    return requests, samples, config, judgments


def test_valid_groups_and_mixed_binary_rewards():
    requests, samples, config, judgments = fixture()
    assert len(validate_samples(requests, samples, config)) == 4
    rows, groups = assign_group_rewards(samples, judgments)
    assert [r['reward'] for r in rows] == [1, 0, 0, 0]
    assert groups[0]['category'] == 'mixed'
    assert all(r['group_eligible_for_update'] for r in rows)


def test_reference_failure_excludes_whole_group_without_inventing_reward():
    requests, samples, config, judgments = fixture()
    judgments[1]['status'] = 'reference_disagreement'
    rows, groups = assign_group_rewards(samples, judgments)
    assert rows[1]['reward'] is None
    assert rows[0]['reward'] == 1
    assert not any(r['group_eligible_for_update'] for r in rows)
    assert groups[0]['category'] == 'excluded'


def test_policy_failures_receive_zero_and_constant_groups_remain_recorded():
    _, samples, _, judgments = fixture()
    for j, status in zip(judgments, ['invalid_input', 'invalid_json', 'candidate_runtime_error', 'candidate_timeout']):
        j.update(status=status, found=False)
    rows, groups = assign_group_rewards(samples, judgments)
    assert groups[0]['category'] == 'all_zero'
    assert all(r['reward'] == 0 and r['group_eligible_for_update'] for r in rows)


@pytest.mark.parametrize('change', ['heldout', 'duplicate', 'missing', 'tokens', 'prompt', 'duration', 'budget', 'context'])
def test_invalid_samples_are_rejected(change):
    requests, samples, config, _ = fixture()
    if change == 'heldout': samples[0]['split'] = requests[0]['split'] = 'validation'
    if change == 'duplicate': samples.append(copy.deepcopy(samples[0]))
    if change == 'missing': samples.pop()
    if change == 'tokens': samples[0]['generated_tokens'] = 3
    if change == 'prompt': samples[0]['prompt_ids'] = [1, 3]
    if change == 'duration': samples[0]['seconds'] = float('nan')
    if change == 'budget': config['max_new_tokens'] = 1
    if change == 'context': samples[0].update(status='context_limit', completion_ids=[], generated_tokens=0, response='', seconds=0.)
    with pytest.raises(ValueError): validate_samples(requests, samples, config)
