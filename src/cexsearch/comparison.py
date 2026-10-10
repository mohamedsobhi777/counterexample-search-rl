"""Paired problem-cluster bootstrap for development comparisons."""
import random


def paired_problem_comparison(control, treatment, *, draws=10_000, seed=20261010):
    if control.keys() != treatment.keys() or not control:
        raise ValueError('Candidate sets must match and be nonempty')
    if draws < 100:
        raise ValueError('At least 100 bootstrap draws required')
    if any(type(v) is not bool for values in (control, treatment) for v in values.values()):
        raise ValueError('Discovery outcomes must be Boolean')
    grouped = {}
    for (problem, source), found in control.items():
        row = grouped.setdefault(problem, {'eligible': 0, 'control_found': 0, 'treatment_found': 0})
        row['eligible'] += 1
        row['control_found'] += found
        row['treatment_found'] += treatment[problem, source]
    if len(grouped) < 2:
        raise ValueError('At least two problem clusters required')
    differences = []
    for problem in sorted(grouped):
        row = grouped[problem]
        row['difference'] = (row['treatment_found']-row['control_found'])/row['eligible']
        differences.append(row['difference'])
    rng = random.Random(seed); n = len(differences)
    samples = sorted(sum(rng.choices(differences, k=n))/n for _ in range(draws))
    def quantile(p):
        index = p*(draws-1); lower = int(index); upper = min(lower+1, draws-1)
        return samples[lower]+(index-lower)*(samples[upper]-samples[lower])
    return {'by_problem': grouped, 'problems': n,
            'problem_mean_difference': sum(differences)/n,
            'percentile_95_interval': [quantile(.025), quantile(.975)],
            'bootstrap_draws': draws, 'bootstrap_seed': seed,
            'note': 'Paired resampling of whole problems with equal problem weight. Descriptive development uncertainty, conditional on this split and training/inference seed; not a confirmatory significance test.'}
