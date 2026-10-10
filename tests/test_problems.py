import itertools
import random
import pytest
from cexsearch.problems import PROBLEMS, elections, maths, phone

@pytest.mark.parametrize('oracle,text',[(phone,'2\n888\n'),(phone,'1\na\n'),(elections,'2\n1\n'),(elections,'1\n0\n'),(maths,'1++2'),(maths,'4')])
def test_invalid_inputs_rejected(oracle,text):
    with pytest.raises(ValueError): oracle(text)


def test_elections_against_brute_force():
    for n in range(1,5):
        for a in itertools.product(range(1,5),repeat=n):
            k=next(k for k in range(max(a),10) if sum(k-x for x in a)>sum(a))
            assert int(elections(str(n)+'\n'+' '.join(map(str,a))))==k


def test_phone_capacity_boundaries():
    assert phone('11\n00000000008\n')=='1\n'
    assert phone('10\n8888888888\n')=='0\n'
    assert phone('22\n'+'8'*22)=='2\n'


def test_generators_respect_constraints():
    for p in PROBLEMS:
        for text in p.boundary_inputs: p.oracle(text)
        rng=random.Random(7)
        for _ in range(100): p.oracle(p.random_input(rng))
