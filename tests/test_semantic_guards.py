from itertools import combinations, product
import pytest
from cexsearch.semantic_guards import triangular_points_traversable, check_supplement


def test_triangular_reachability_against_all_small_paths():
    universe = [(r, c) for r in range(1, 6) for c in range(1, r+1)]
    paths = []
    for choices in product([0, 1], repeat=4):
        column = 1
        visited = {(1, 1)}
        for row, move in enumerate(choices, 2):
            column += move
            visited.add((row, column))
        paths.append(visited)
    for n in [1, 2, 3]:
        for points in combinations(universe, n):
            expected = any(set(points) <= path for path in paths)
            assert triangular_points_traversable(points) == expected


@pytest.mark.parametrize('text', [
    '1\n2\n2 2\n1 2\n',  # distinct points on the same layer
    '1\n2\n2 3\n2 1\n',  # column decreases
    '1\n2\n2 3\n1 3\n',  # column increases faster than the row
    '1\n2\n2 2\n1 1\n',  # duplicate point
    '1\n1\n2\n3\n', '1\n1\n2\n', '1\n1\n2\n1\n9',
])
def test_invalid_triangular_inputs(text):
    assert check_supplement('1506_F', text)['valid'] is False


def test_valid_triangular_official_cases_and_large_jump():
    sample = '4\n3\n1 4 2\n1 3 1\n2\n2 4\n2 3\n2\n1 1000000000\n1 1000000000\n4\n3 10 5 8\n2 5 2 4\n'
    assert check_supplement('1506_F', sample)['valid'] is True


def test_subproblem_bounds_and_coverage():
    assert check_supplement('331_D2', '1000 1000\n')['valid'] is True
    assert check_supplement('331_D2', '0 1001\n')['valid'] is False
    assert check_supplement('331_D2', '1001 1\n')['valid'] is False
    assert check_supplement('331_D2', '0\n')['valid'] is False
    assert check_supplement('unreviewed', '')['valid'] is None


def test_restored_image_bound_for_smile_house():
    assert check_supplement('147_B', '1 0\n')['valid'] is True
    assert check_supplement('147_B', '300 44850\n')['valid'] is True
    assert check_supplement('147_B', '301 0\n')['valid'] is False
    assert check_supplement('147_B', '3 4\n')['valid'] is False
