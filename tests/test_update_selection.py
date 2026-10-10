import copy
import pytest
from cexsearch.update_selection import select_update_data


def fixture():
    rows = []; groups = []
    for group_id, rewards in [('mixed', [1, 0, 0, 0]), ('constant', [0]*4), ('excluded', [1, None, 0, 0])]:
        usable = None not in rewards
        groups.append(dict(group_id=group_id, id=group_id, source_sha256='source', rewards=rewards,
            eligible_for_update=usable, category='excluded' if not usable else 'mixed' if any(rewards) else 'all_zero'))
        for i, reward in enumerate(rewards):
            rows.append(dict(group_id=group_id, id=group_id, source_sha256='source', split='train',
                sample_index=i, reward=reward, group_eligible_for_update=usable, prompt_ids=[1],
                completion_ids=[2, 3], status='generated',
                judge_status='wrong_answer' if reward==1 else 'reference_disagreement' if reward is None else 'accepted'))
    return rows, groups


def test_constant_groups_kept_and_infrastructure_groups_excluded_symmetrically():
    rows, groups = fixture()
    eligible, positives, report = select_update_data(rows, groups, 4)
    assert len(eligible) == 8 and len(positives) == 1
    assert all(r['group_id'] != 'excluded' for r in eligible+positives)
    assert report['eligible_completion_tokens'] == 16 and report['successful_completion_tokens'] == 2


@pytest.mark.parametrize('change', ['heldout', 'partial', 'duplicate', 'eligibility', 'reward', 'prompt'])
def test_inconsistent_optimizer_inputs_rejected(change):
    rows, groups = fixture()
    if change == 'heldout': rows[0]['split'] = 'validation'
    if change == 'partial': rows.pop()
    if change == 'duplicate': rows.append(copy.deepcopy(rows[0]))
    if change == 'eligibility': rows[0]['group_eligible_for_update'] = False
    if change == 'reward': rows[0]['reward'] = 0
    if change == 'prompt': rows[0]['prompt_ids'] = [9]
    with pytest.raises(ValueError): select_update_data(rows, groups, 4)
