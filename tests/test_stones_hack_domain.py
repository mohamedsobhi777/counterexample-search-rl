from functools import cache
from itertools import product
from pathlib import Path
import runpy
import pytest
from cexsearch.semantic_guards import check_supplement

_audit = runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/audit_stones_hack_domain.py'))


def test_operation_count_oracle_against_recursive_state_search():
    @cache
    def search(a,b,c):
        choices=[0]
        if a>=1 and b>=2: choices.append(3+search(a-1,b-2,c))
        if b>=1 and c>=2: choices.append(3+search(a,b-1,c-2))
        return max(choices)
    for a,b,c in product(range(11),repeat=3):
        assert _audit['oracle'](a,b,c)==search(a,b,c)


def test_general_and_hack_domains_are_distinct():
    text='2\n0 0 0\n1 2 0\n'
    assert _audit['parse_cases'](text)==[(0,0,0),(1,2,0)]
    assert check_supplement('1236_A',text)['valid'] is False
    assert check_supplement('1236_A','1\n0 0 0\n')['valid'] is True
    assert check_supplement('1236_A','1\n100 100 100\n')['valid'] is True


@pytest.mark.parametrize('text',['1\n101 0 0\n','1\n0 -1 0\n','0\n','1\n0 0\n','2\n0 0 0\n'])
def test_invalid_stones_shapes_and_ranges(text):
    with pytest.raises(ValueError): _audit['parse_cases'](text)
    assert check_supplement('1236_A',text)['valid'] is False
