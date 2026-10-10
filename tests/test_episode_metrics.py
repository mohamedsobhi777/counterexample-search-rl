import pytest
from cexsearch.episodes import Episode
from cexsearch.episode_metrics import outcomes, costs, compare_episodes


def trajectory(problem, mode, attempts):
    episode = Episode(problem, 'source', 'validation', 'prompt', mode=mode, max_attempts=2)
    for tokens, found in attempts:
        request = episode.request()
        prediction = dict(request, generated_tokens=tokens, prompt_tokens=100, seconds=1., response='{}')
        episode.record(prediction, {'status': 'wrong_answer' if found else 'accepted',
                                    'found': found, 'executions': {'candidate': 1}})
    return episode


def pair():
    a = [trajectory('a', 'independent', [(10, False), (20, True)]),
         trajectory('b', 'independent', [(5, False), (5, False)])]
    b = [trajectory('a', 'feedback', [(15, True)]),
         trajectory('b', 'feedback', [(5, False), (15, True)])]
    meta = dict.fromkeys(['pool_summary_sha256', 'source_export_manifest_sha256',
        'stability_summary_sha256', 'episode_config_sha256'], 'hash')
    meta.update(mode='independent', adapter_sha256=None, generation_config={}, seed=1)
    return a, b, meta, dict(meta, mode='feedback')


def test_action_prefix_charges_unsuccessful_attempts_and_full_success_action():
    a, b, ma, mb = pair()
    assert not outcomes(a, attempts=1)['a', 'source']
    assert not outcomes(a, generated_tokens=29)['a', 'source']
    assert outcomes(a, generated_tokens=30)['a', 'source']
    assert not outcomes(b, generated_tokens=19)['b', 'source']
    assert outcomes(b, generated_tokens=20)['b', 'source']
    assert costs(a)['generated_tokens'] == 40
    assert costs(b)['attempts'] == 3
    assert costs(b)['prompt_tokens'] == 300
    report = compare_episodes(a, b, ma, mb, token_caps=[15, 30], draws=100)
    assert report['final']['problem_mean_difference'] == .5
    assert report['by_attempt']['1']['treatment_found'] == 1
    assert report['by_generated_token_cap']['15']['control_found'] == 0
    assert report['by_generated_token_cap']['15']['treatment_found'] == 1


@pytest.mark.parametrize('change', ['unfinished', 'prompt', 'budget', 'seed', 'two_factors', 'coverage'])
def test_unmatched_comparisons_fail(change):
    a, b, ma, mb = pair()
    if change == 'unfinished': b[1].events.pop()
    if change == 'prompt': b[0].prompt = 'changed'
    if change == 'budget': b[0].max_attempts = 3
    if change == 'seed': mb['seed'] = 2
    if change == 'two_factors': mb['adapter_sha256'] = 'another'
    if change == 'coverage': b.pop()
    with pytest.raises(ValueError): compare_episodes(a, b, ma, mb, token_caps=[30], draws=100)


def test_explicit_prefix_requires_coverage_and_counts_only_that_prefix():
    a, b, ma, mb = pair()
    report = compare_episodes(a, b, ma, mb, token_caps=[30], draws=100, attempt_limit=1)
    assert report['final']['control_found'] == 0
    assert report['final']['treatment_found'] == 1
    assert report['control_costs']['generated_tokens'] == 15
    assert report['treatment_costs']['generated_tokens'] == 20
    a[1].events.pop()
    assert compare_episodes(a, b, ma, mb, token_caps=[30], draws=100, attempt_limit=1)['attempt_limit'] == 1
    with pytest.raises(ValueError, match='Unfinished'):
        compare_episodes(a, b, ma, mb, token_caps=[30], draws=100, attempt_limit=2)
    a[1].events.pop()
    with pytest.raises(ValueError, match='Unfinished'):
        compare_episodes(a, b, ma, mb, token_caps=[30], draws=100, attempt_limit=1)
