import copy
import pytest
from cexsearch.provenance import sha256_text
from cexsearch.statements import repair_statement


def fixture():
    old = 'Maximum <image>; other limit <image>.'
    return old, {'role': 'statement_repairs', 'patches': {'p': {
        'original_sha256': sha256_text(old), 'replacements': ['n/2', 'm'],
        'repaired_sha256': sha256_text('Maximum n/2; other limit m.')}}}


def test_opt_in_and_immutable_original():
    old, document = fixture(); saved = copy.deepcopy(document)
    assert repair_statement('p', old) == old
    assert repair_statement('other', old, document) == old
    assert repair_statement('p', old, document) == 'Maximum n/2; other limit m.'
    assert document == saved


@pytest.mark.parametrize('change', ['input', 'replacement', 'count'])
def test_repair_provenance_is_checked(change):
    old, document = fixture()
    if change == 'input': old += ' edited'
    elif change == 'replacement': document['patches']['p']['replacements'][0] = 'pi/2'
    else: document['patches']['p']['replacements'].pop()
    with pytest.raises(ValueError): repair_statement('p', old, document)
