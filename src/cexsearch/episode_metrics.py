"""Conservative action-prefix costs and paired episode comparisons."""
from collections import Counter
from .comparison import paired_problem_comparison


def outcomes(episodes, *, attempts=None, generated_tokens=None):
    result = {}
    for episode in episodes:
        key = episode.problem_id, episode.source_sha256
        if key in result: raise ValueError('Duplicate candidate')
        spent = 0; found = False
        for index, event in enumerate(episode.events):
            if attempts is not None and index >= attempts: break
            spent += event['generated_tokens']
            if generated_tokens is not None and spent > generated_tokens: break
            if event['found']:
                found = True
                break
        result[key] = found
    return result


def costs(episodes, *, attempts=None):
    events = [event for episode in episodes for event in episode.events[:attempts]]
    successes = outcomes(episodes, attempts=attempts)
    return {'eligible': len(episodes), 'found': sum(successes.values()),
        'attempts': len(events),
        'generated_tokens': sum(e['generated_tokens'] for e in events),
        'prompt_tokens': sum(e['prompt_tokens'] for e in events),
        'generation_seconds': sum(e['seconds'] for e in events),
        'status_counts': dict(Counter(e['status'] for e in events)),
        'executions': dict(sum((Counter(e['executions']) for e in events), Counter()))}


def compare_episodes(control, treatment, control_meta, treatment_meta, *, token_caps, draws=10_000, attempt_limit=None):
    if attempt_limit is not None and (type(attempt_limit) is not int or attempt_limit <= 0):
        raise ValueError('Attempt prefix must be a positive integer')
    for key in ['pool_summary_sha256', 'source_export_manifest_sha256',
                'stability_summary_sha256', 'episode_config_sha256', 'generation_config', 'seed']:
        if control_meta[key] != treatment_meta[key]:
            raise ValueError('Unmatched comparison metadata: '+key)
    changed = [key for key in ['mode', 'adapter_sha256'] if control_meta[key] != treatment_meta[key]]
    if len(changed) != 1: raise ValueError('Exactly one of checkpoint and feedback mode must differ')
    maps = [{(e.problem_id, e.source_sha256): e for e in episodes} for episodes in [control, treatment]]
    if not maps[0] or maps[0].keys() != maps[1].keys(): raise ValueError('Candidate sets differ or are empty')
    for episodes, meta in [(control, control_meta), (treatment, treatment_meta)]:
        if any(not e.done and (attempt_limit is None or len(e.events) < attempt_limit) for e in episodes):
            raise ValueError('Unfinished episode comparison or requested prefix')
        if any(e.mode != meta['mode'] for e in episodes): raise ValueError('State mode differs from manifest')
        if any(e.split != 'validation' for e in episodes): raise ValueError('Non-validation episode')
    for key in maps[0]:
        left, right = maps[0][key], maps[1][key]
        if (left.prompt, left.split, left.max_attempts, left.max_generated_tokens, left.per_attempt_tokens) != (
                right.prompt, right.split, right.max_attempts, right.max_generated_tokens, right.per_attempt_tokens):
            raise ValueError('Initial prompt or budgets differ')
    max_attempts = {e.max_attempts for e in control}
    if len(max_attempts) != 1: raise ValueError('Mixed attempt budgets')
    upper = next(iter(max_attempts))
    if attempt_limit is not None:
        if attempt_limit > upper: raise ValueError('Attempt prefix exceeds episode budget')
        upper = attempt_limit
    if not token_caps or any(type(n) is not int or n <= 0 for n in token_caps):
        raise ValueError('Token caps must be positive integers')
    def paired(**kwargs):
        kwargs.setdefault('attempts', attempt_limit)
        a, b = outcomes(control, **kwargs), outcomes(treatment, **kwargs)
        return dict(paired_problem_comparison(a, b, draws=draws),
                    control_found=sum(a.values()), treatment_found=sum(b.values()), eligible=len(a))
    return {'role': 'paired_episode_development_comparison', 'changed_factor': changed[0],
        'attempt_limit': attempt_limit,
        'control_costs': costs(control, attempts=attempt_limit),
        'treatment_costs': costs(treatment, attempts=attempt_limit), 'final': paired(),
        'by_attempt': {str(n): paired(attempts=n) for n in range(1, upper+1)},
        'by_generated_token_cap': {str(n): paired(generated_tokens=n) for n in sorted(set(token_caps))},
        'note': 'Token caps apply separately to each candidate and charge complete actions before crediting discovery. '
                'These retrospective prefixes do not model alternative truncated-generation policies. Prompt tokens '
                'and execution counts are separate costs. Exploratory whole-problem bootstrap curves are conditional '
                'on this split and seed, not simultaneous confidence bands. An explicit attempt_limit reports '
                'only that completed prefix, not the whole episode. Semantic/repeat audits remain separate.'}
