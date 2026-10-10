import pytest
from cexsearch.reasoning import final_answer_tokens


def test_only_final_region_is_eligible_and_all_tokens_are_charged():
    result = final_answer_tokens([10, 11, 99, 20, 21, 0], 99)
    assert result['answer_ids'] == [20, 21, 0]
    assert result['reasoning_tokens_including_boundary'] == 3
    assert result['answer_tokens'] == 3
    assert result['generated_tokens'] == 6


def test_missing_boundary_never_promotes_intermediate_json():
    result = final_answer_tokens([10, 11, 12], 99)
    assert result['answer_ids'] == [] and result['answer_start'] is None
    assert result['reasoning_tokens_including_boundary'] == result['generated_tokens'] == 3


def test_last_boundary_and_empty_final_answer():
    assert final_answer_tokens([99, 10, 99, 20], 99)['answer_ids'] == [20]
    assert final_answer_tokens([99, 10, 99], 99)['answer_ids'] == []
    assert final_answer_tokens([], 99)['answer_start'] is None


@pytest.mark.parametrize('tokens,boundary', [([True], 99), ([-1], 99), ([1], None), ([1], True)])
def test_invalid_token_identity_fails(tokens, boundary):
    with pytest.raises(ValueError): final_answer_tokens(tokens, boundary)
