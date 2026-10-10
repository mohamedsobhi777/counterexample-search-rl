import pytest
from cexsearch.success_control import select_success_control
from cexsearch.policy_gradient import sequence_policy_loss


def example(i, reward):
    return dict(group_id='g', sample_index=i, split='train', reward=reward,
                group_eligible_for_update=True, completion_ids=[i, 99])


def test_exact_successes_keep_eos_and_sequence_summed_loss():
    rows = [example(0, 1), example(1, 0), example(2, 1)]
    selected = select_success_control(rows, [rows[2], rows[0]])
    assert [r['completion_ids'] for r in selected] == [[0, 99], [2, 99]]
    assert all(r['advantage'] == 1 for r in selected)
    assert all('advantage' not in r for r in rows)
    assert sum(sequence_policy_loss(x, 1, len(selected)) for x in [-3., -7.]) == 5.


@pytest.mark.parametrize('kind', ['missing', 'duplicate', 'changed', 'failure', 'heldout', 'excluded'])
def test_rejects_unmatched_successes(kind):
    rows = [example(0, 1), example(1, 0)]
    positives = [dict(rows[0])]
    if kind == 'missing': positives = []
    if kind == 'duplicate': positives += positives
    if kind == 'changed': positives[0]['completion_ids'] = [42]
    if kind == 'failure': positives.append(rows[1])
    if kind == 'heldout': positives[0]['split'] = 'validation'
    if kind == 'excluded': positives[0]['group_eligible_for_update'] = False
    with pytest.raises(ValueError): select_success_control(rows, positives)


def test_all_successes_retained_and_no_successes_do_not_invent_targets():
    rows = [example(i, 1) for i in range(4)]
    assert len(select_success_control(rows, rows)) == 4
    assert select_success_control([example(0, 0)], []) == []
