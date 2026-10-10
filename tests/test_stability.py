import pytest
from cexsearch.stability import stable_examples


def fixture():
    examples = [dict(id='p', source_sha256=h, split='train', source_kind='human') for h in ['a', 'b']]
    rows = [dict(examples[0], status='consistent_under_repeats'),
            dict(examples[1], status='eligibility_changed')]
    return examples, rows, dict(audit_errors={}, programs_expected=2, programs_audited=2)


def test_filter_is_based_on_repeat_outcomes():
    examples, rows, summary = fixture()
    assert stable_examples(examples, rows, summary) == examples[:1]


@pytest.mark.parametrize('failure', ['incomplete', 'duplicate', 'heldout', 'different_source', 'different_kind'])
def test_invalid_audit_rejected(failure):
    examples, rows, summary = fixture()
    if failure == 'incomplete': summary['audit_errors'] = {'p': 'failed'}
    elif failure == 'duplicate': rows[1] = rows[0]
    elif failure == 'heldout': rows[1]['split'] = 'validation'
    elif failure == 'different_source': rows[1]['source_sha256'] = 'other'
    elif failure == 'different_kind': rows[1]['source_kind'] = 'synthetic_mutation'
    with pytest.raises(ValueError): stable_examples(examples, rows, summary)
