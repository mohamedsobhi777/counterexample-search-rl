import json
import pytest
from cexsearch.provenance import sha256_text
from cexsearch.training_data import make_example, counterexample_prompt


def test_prompt_variant_keeps_original_and_marks_public_screening():
    original = counterexample_prompt('statement', 'source')
    assert original == counterexample_prompt('statement', 'source', 'original')
    assert original.startswith('Find one valid input')
    stronger = counterexample_prompt('statement', 'source', 'public_pass')
    assert stronger.endswith(original)
    assert 'do not copy a public example' in stronger
    with pytest.raises(ValueError, match='Unknown prompt'):
        counterexample_prompt('statement', 'source', 'typo')


def fixture():
    record = dict(id='task', split='train', source='int main(){}', statement='Example statement',
                  source_kind='human', reference_hashes=['ref1', 'ref2'], validator_sha256='validator',
                  input='PRIVATE_WITNESS\n', expected='SECRET_EXPECTED', actual='SECRET_ACTUAL')
    record['source_sha256'] = sha256_text(record['source'])
    return record, dict(id='task', split='train', validator_sha256='validator')


def test_training_target_does_not_leak_into_prompt():
    record, problem = fixture()
    item = make_example(record, problem, set())
    prompt = item['messages'][0]['content']
    assert all(value not in prompt for value in [record['input'], record['expected'], record['actual']])
    assert json.loads(item['messages'][1]['content']) == {'input': record['input']}
    assert 'SECRET_EXPECTED' not in json.dumps(item)


@pytest.mark.parametrize('which', ['record', 'manifest'])
def test_held_out_data_rejected(which):
    record, problem = fixture()
    (record if which == 'record' else problem)['split'] = 'test'
    with pytest.raises(ValueError, match='held-out'):
        make_example(record, problem, set())


def test_reference_quarantine_rejected():
    record, problem = fixture()
    with pytest.raises(ValueError, match='Quarantined'):
        make_example(record, problem, {'ref2'})
