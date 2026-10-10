import json
import pytest
from cexsearch.episodes import Episode, feedback_from_judgment


def prediction(episode, tokens=8):
    request = episode.request()
    return {key: request[key] for key in ['id', 'source_sha256', 'attempt', 'request_sha256']} | {
        'generated_tokens': tokens, 'prompt_tokens': 17, 'seconds': .1, 'response': '{"input":"1\\n"}'}


def judgment(status='accepted'):
    return {'status': status, 'found': status == 'wrong_answer', 'expected': '2\n',
            'candidate': {'stdout': '2\n'}, 'executions': {'candidate_runs': 1},
            'private_witness': 'SECRET_WITNESS', 'reference_source': 'SECRET_CODE'}


def test_feedback_allowlist_and_history_do_not_leak_construction_fields():
    e = Episode('p', 'hash', 'validation', 'Find a counterexample')
    e.record(prediction(e), judgment())
    request = e.request()
    assert [m['role'] for m in request['messages']] == ['user', 'assistant', 'user']
    assert 'reference_output' in request['messages'][-1]['content']
    assert 'SECRET' not in json.dumps(request)
    assert e.events[0]['reward'] == 0 and e.events[0]['usable_for_policy_update']


def test_independent_samples_have_no_previous_response_or_feedback():
    e = Episode('p', 'hash', 'train', 'prompt', mode='independent')
    first = e.request(); e.record(prediction(e), judgment()); second = e.request()
    assert first['messages'] == second['messages']
    assert first['request_sha256'] != second['request_sha256']
    assert second['attempt'] == 1


def test_remaining_budget_is_enforced_and_success_stops_search():
    e = Episode('p', 'hash', 'train', 'prompt', per_attempt_tokens=8, max_generated_tokens=10)
    e.record(prediction(e), judgment())
    assert e.request()['max_new_tokens'] == 2
    with pytest.raises(ValueError, match='allowance'): e.record(prediction(e, 3), judgment())
    e.record(prediction(e, 2), judgment('wrong_answer'))
    assert e.done and e.request() is None and e.events[-1]['reward'] == 1


def test_oracle_disagreement_stops_episode_without_policy_training_or_answer_leak():
    e = Episode('p', 'hash', 'train', 'prompt')
    e.record(prediction(e), judgment('reference_disagreement'))
    assert e.done and not e.events[-1]['usable_for_policy_update']
    assert 'reference_output' not in e.events[-1]['feedback']


def test_request_provenance_and_success_status_must_agree():
    e = Episode('p', 'hash', 'train', 'prompt')
    p = prediction(e); p['attempt'] = 1
    with pytest.raises(ValueError, match='different request'): e.record(p, judgment())
    j = judgment(); j['found'] = True
    with pytest.raises(ValueError, match='contradicts'): feedback_from_judgment(j)
    with pytest.raises(ValueError, match='final test'): Episode('p', 'hash', 'test', 'prompt')


def test_output_clipping_counts_bytes_and_marks_truncation():
    j = judgment(); j['expected'] = 'é'*2048
    result = feedback_from_judgment(j)['reference_output']
    assert result['truncated'] and len(result['text'].encode()) == 2048
