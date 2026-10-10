import json
import pytest
from cexsearch.episodes import Episode, judge_prediction
from cexsearch.judge import VerifiedJudge
from cexsearch.provenance import sha256_text


@pytest.mark.docker
def test_actual_feedback_then_counterexample_terminates_episode():
    validator = '#include <iostream>\nint main(){int n; if(!(std::cin>>n)||n<1||n>10)return 3;std::cin>>std::ws;return std::cin.eof()?0:3;}'
    checker = '#include <fstream>\nint main(int n,char**v){int a,b;std::ifstream x(v[2]),y(v[3]);if(!(x>>a)||!(y>>b))return 2;return a==b?0:1;}'
    first = '#include <iostream>\nint main(){int n;std::cin>>n;std::cout<<n*2;}'
    second = first.replace('n*2', 'n+n')
    source = first.replace('n*2', '(n==1?2:n)')
    problem = {'validator': validator, 'checker': checker, 'correct_submissions': [{'code': first}, {'code': second}]}
    episode = Episode('toy', sha256_text(source), 'train', 'Find a valid failure')
    with VerifiedJudge(problem, [sha256_text(first), sha256_text(second)], '') as judge:
        for attempt, value in enumerate([1, 3]):
            request = episode.request()
            prediction = {k: request[k] for k in ['id', 'source_sha256', 'attempt', 'request_sha256']}
            prediction.update(response=json.dumps({'input': str(value)}), generated_tokens=8, prompt_tokens=12, seconds=.1, status='generated')
            outcome = judge_prediction(judge, source, prediction)
            episode.record(prediction, outcome)
            assert episode.events[-1]['reward'] == attempt
    assert episode.done and episode.generated_tokens == 16
    assert episode.events[0]['feedback']['reference_output']['text'] == '2'
    assert episode.events[1]['feedback']['candidate_output']['text'] == '3'
    assert sum(e['executions']['candidate_runs'] for e in episode.events) == 2
