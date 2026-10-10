import pytest
from cexsearch.judge import VerifiedJudge
from cexsearch.provenance import sha256_text


@pytest.mark.docker
def test_judge_requires_valid_input_and_reference_agreement():
    validator = '#include <iostream>\nint main(){int n; if(!(std::cin>>n)||n<1||n>10)return 3; std::cin>>std::ws; return std::cin.eof()?0:3;}'
    checker = '#include <fstream>\nint main(int n,char**v){int a,b;std::ifstream x(v[2]),y(v[3]);if(!(x>>a)||!(y>>b))return 2;return a==b?0:1;}'
    first = '#include <iostream>\nint main(){int n;std::cin>>n;std::cout<<n*2;}'
    second = '#include <iostream>\nint main(){int n;std::cin>>n;std::cout<<n+n;}'
    wrong = '#include <iostream>\nint main(){int n;std::cin>>n;std::cout<<n;}'
    problem = {'validator': validator, 'checker': checker,
               'correct_submissions': [{'code': first}, {'code': second}]}
    with VerifiedJudge(problem, [sha256_text(first), sha256_text(second)], '') as judge:
        failure = judge.evaluate(wrong, '3')
        assert failure['found'] and failure['status'] == 'wrong_answer'
        assert failure['final_whitespace_normalized'] and failure['input'] == '3\n'
        assert failure['executions']['candidate_runs'] == 1
        accepted = judge.evaluate(first, '3\n')
        assert not accepted['found'] and accepted['status'] == 'accepted'
        invalid = judge.evaluate(wrong, '0\n')
        assert invalid['status'] == 'invalid_input' and invalid['executions']['candidate_runs'] == 0
    disagreeing = first.replace('n*2', 'n*3')
    problem['correct_submissions'][1]['code'] = disagreeing
    with VerifiedJudge(problem, [sha256_text(first), sha256_text(disagreeing)], '') as judge:
        result = judge.evaluate(wrong, '3\n')
        assert not result['found'] and result['status'] == 'reference_disagreement'
        assert result['executions']['candidate_runs'] == 0
