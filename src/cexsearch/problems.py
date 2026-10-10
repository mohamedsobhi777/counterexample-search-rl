"""Independently implemented specifications for three development-only tasks.

These deliberately small tasks validate infrastructure. They are not the final
benchmark and must never be presented as representative research results.
"""
from dataclasses import dataclass
import random
import re
from typing import Callable

@dataclass(frozen=True)
class Problem:
    name: str
    row: int
    oracle: Callable[[str],str]
    random_input: Callable[[random.Random],str]
    boundary_inputs: tuple[str,...]


def phone(text):
    t=text.split()
    if len(t)!=2 or not t[0].isdigit(): raise ValueError('Expected n and digit string')
    n=int(t[0]); s=t[1]
    if not 1<=n<=100 or len(s)!=n or not re.fullmatch('[0-9]+',s): raise ValueError('Invalid phone input')
    return str(min(s.count('8'),n//11))+'\n'


def elections(text):
    try: values=list(map(int,text.split()))
    except ValueError as e: raise ValueError('Expected integers') from e
    if not values: raise ValueError('Missing n')
    n,*a=values
    if not 1<=n<=100 or len(a)!=n or any(not 1<=v<=100 for v in a): raise ValueError('Invalid election input')
    return str(max(max(a),2*sum(a)//n+1))+'\n'


def maths(text):
    s=text.strip()
    if len(s)>100 or not re.fullmatch('[123](\\+[123])*',s): raise ValueError('Invalid sum')
    return '+'.join(sorted(s.split('+')))+'\n'


def random_phone(rng):
    n=rng.randint(1,100)
    return f'{n}\n'+''.join(rng.choice('0123456789') for _ in range(n))+'\n'


def random_elections(rng):
    n=rng.randint(1,100)
    return f'{n}\n'+' '.join(str(rng.randint(1,100)) for _ in range(n))+'\n'


def random_maths(rng):
    return '+'.join(rng.choice('123') for _ in range(rng.randint(1,50)))+'\n'

PROBLEMS=[
 Problem('1060_A. Phone Numbers',8,phone,random_phone,
    tuple(f'{n}\n'+s+'\n' for n in [1,10,11,12,21,22,99,100] for s in ['0'*n,'8'*n,'0'*(n-1)+'8'])),
 Problem('1043_A. Elections',111,elections,random_elections,
    ('1\n1\n','1\n100\n','2\n1 1\n','2\n1 100\n','3\n1 1 100\n','5\n1 1 1 5 1\n','3\n1 2 3\n')),
 Problem('339_A. Helpful Maths',142,maths,random_maths,
    ('1\n','2\n','3\n','3+2+1\n','1+1+1\n','3+3+3\n','+'.join(['3','2','1']*16)+'\n')),
]
