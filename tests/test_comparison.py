import pytest
from cexsearch.comparison import paired_problem_comparison


def test_identical_and_uniformly_different_outcomes():
    control = {('p', 'a'): False, ('q', 'b'): False}
    same = paired_problem_comparison(control, control, draws=100)
    assert same['percentile_95_interval'] == [0, 0]
    improved = paired_problem_comparison(control, dict.fromkeys(control, True), draws=100)
    assert improved['problem_mean_difference'] == 1
    assert improved['percentile_95_interval'] == [1, 1]


def test_problems_have_equal_weight_despite_different_source_counts():
    control = {('p', 'a'): False, ('q', 'b'): False, ('q', 'c'): False, ('q', 'd'): False}
    treatment = dict(control); treatment['p', 'a'] = True
    result = paired_problem_comparison(control, treatment, draws=100)
    assert result['problem_mean_difference'] == .5


def test_mismatched_candidates_rejected():
    with pytest.raises(ValueError, match='sets'):
        paired_problem_comparison({('p', 'a'): False}, {('q', 'b'): True})
    with pytest.raises(ValueError, match='clusters'):
        paired_problem_comparison({('p', 'a'): False}, {('p', 'a'): True})
