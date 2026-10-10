import copy
import pytest
from cexsearch.rollouts import select_training_requests


def fixture():
    examples = [{'id': p, 'source_sha256': 'source'+p, 'source_kind': 'human', 'split': 'train',
        'witness_sha256': 'PRIVATE_WITNESS_HASH',
        'messages': [{'role': 'user', 'content': 'public prompt'},
                     {'role': 'assistant', 'content': 'PRIVATE_WITNESS'}]} for p in ['a', 'b', 'c']]
    audit = [dict(id=r['id'], source_sha256=r['source_sha256'], source_kind='human',
                  split='train', prompt_tokens=100, included=True) for r in examples]
    return examples, audit, dict.fromkeys(['a', 'b', 'c'], 'train'), {
        'seed': 42, 'problems': 2, 'samples_per_source': 4, 'max_new_tokens': 200, 'max_context_tokens': 512}


def test_selection_is_order_independent_grouped_and_excludes_targets():
    examples, audit, partitions, config = fixture()
    requests, summary = select_training_requests(examples, audit, partitions, config)
    assert requests == select_training_requests(examples[::-1], audit[::-1], partitions, config)[0]
    assert len(requests) == 8 and summary['groups'] == 2
    assert 'PRIVATE_WITNESS' not in str(requests)
    assert len({r['seed'] for r in requests}) == 8
    assert all(len(r['messages']) == 1 and r['messages'][0]['role'] == 'user' for r in requests)
    changed = copy.deepcopy(examples)
    for r in changed: r['messages'][1]['content'] = 'DIFFERENT_TARGET'
    assert requests == select_training_requests(changed, audit, partitions, config)[0]


@pytest.mark.parametrize('change', ['partition', 'split', 'audit_coverage', 'duplicate', 'audit_metadata'])
def test_source_or_partition_mismatch_rejected(change):
    examples, audit, partitions, config = fixture()
    if change == 'partition': partitions['a'] = 'validation'
    if change == 'split': examples[0]['split'] = 'test'
    if change == 'audit_coverage': audit.pop()
    if change == 'duplicate': examples.append(examples[0])
    if change == 'audit_metadata': audit[0]['split'] = 'validation'
    with pytest.raises(ValueError): select_training_requests(examples, audit, partitions, config)


def test_context_reservation_filters_before_problem_selection():
    examples, audit, partitions, config = fixture()
    audit[0]['prompt_tokens'] = 400
    requests, summary = select_training_requests(examples, audit, partitions, config)
    assert {r['id'] for r in requests} == {'b', 'c'}
    assert summary['excluded'] == [{'id': 'a', 'source_sha256': 'sourcea', 'reason': 'context_limit'}]
    audit[1]['included'] = False
    with pytest.raises(ValueError, match='Insufficient'):
        select_training_requests(examples, audit, partitions, config)
