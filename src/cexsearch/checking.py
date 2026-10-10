"""Execute a supplied output checker in its own sandbox, isolated from candidates."""
from .sandbox import Sandbox


def check_outputs(checker: Sandbox, inputs: list[str], actual: list[str], expected: list[str]) -> list[str]:
    if not len(inputs)==len(actual)==len(expected):raise ValueError('Checker inputs must align')
    files=[{'input.txt':i,'output.txt':o,'answer.txt':a} for i,o,a in zip(inputs,actual,expected)]
    results=checker.run_many(['']*len(inputs),args=[['input.txt','output.txt','answer.txt'] for _ in inputs],files=files)
    statuses=[]
    for r in results:
        if r.returncode==0 and r.status=='ok':statuses.append('accepted')
        elif r.status=='runtime_error' and r.returncode==1:statuses.append('wrong_answer')
        elif r.status=='runtime_error' and r.returncode==2:statuses.append('presentation_error')
        else:statuses.append('checker_failure')
    return statuses
