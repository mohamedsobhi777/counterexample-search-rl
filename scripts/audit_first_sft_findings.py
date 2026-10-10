"""Independent small-input oracles and repeat checks for two initial SFT findings.

These bounded oracles implement the statement directly. They do not establish
general validator correctness and must not be used as benchmark-wide oracles.
"""
import json
from pathlib import Path
from cexsearch.provenance import sha256_file, write_json
from cexsearch.sandbox import Sandbox


def boxes(test):
    lines = test.splitlines()
    n, q = map(int, lines[0].split())
    assert 1 <= n <= 200_000 and 1 <= q <= 200_000
    a = list(map(int, lines[1].split())); w = list(map(int, lines[2].split()))
    assert len(a) == len(w) == n and len(lines) == q+3
    assert all(1 <= x <= 10**9 for x in a+w)
    assert all(x < y for x, y in zip(a, a[1:]))
    answers = []
    for line in lines[3:]:
        x, y = map(int, line.split())
        if x < 0:
            assert 1 <= -x <= n and 1 <= y <= 10**9
            w[-x-1] = y
        else:
            assert 1 <= x <= y <= n
            # Preserve box order; moving to consecutive positions minimizes
            # sum w_i*abs((a_i-i)-start). Enumerate every integer start between
            # the smallest and largest shifted positions for this tiny input.
            positions = [a[i]-i for i in range(x-1, y)]
            assert max(positions)-min(positions) <= 100 and n <= 100
            cost = min(sum(w[i]*abs(a[i]-i-start) for i in range(x-1, y))
                       for start in range(min(positions), max(positions)+1))
            answers.append(str(cost % 1_000_000_007))
    return answers


def compression(test):
    lines = test.splitlines(); n = int(lines[0])
    assert 4 <= n <= 5200 and n % 4 == 0 and len(lines) == n+1
    assert all(len(line) == n//4 and all(c in '0123456789ABCDEF' for c in line) for line in lines[1:])
    assert n <= 64  # This exhaustive audit is intentionally bounded.
    bits = [''.join(format(int(c, 16), '04b') for c in line) for line in lines[1:]]
    valid = []
    for size in range(1, n+1):
        if n % size == 0 and all(bits[i][j] == bits[(i//size)*size][(j//size)*size]
                                for i in range(n) for j in range(n)):
            valid.append(size)
    return [str(max(valid))]


if __name__ == '__main__':
    root = Path('outputs/validation-sft-human-v1/judged')
    result = []
    for problem_id, oracle in [('1053_C', boxes), ('1107_D', compression)]:
        path = root/(problem_id+'.json')
        pool_path = Path('outputs/verified-validation-v2')/(problem_id+'-records.json')
        records = {r['source_sha256']: r for r in json.loads(pool_path.read_text())}
        for finding in json.loads(path.read_text()):
            if not finding['found']: continue
            expected = oracle(finding['input'])
            assert expected == finding['expected'].split()
            with Sandbox() as candidate:
                assert candidate.compile(records[finding['source_sha256']]['source']).status == 'compiled'
                repeats = candidate.run_many([finding['input']]*20)
            events = [{'status': r.status, 'stdout': r.stdout, 'returncode': r.returncode,
                       'wrong_tokens': r.status == 'ok' and r.stdout.split() != expected} for r in repeats]
            result.append({'id': problem_id, 'source_sha256': finding['source_sha256'],
                'input': finding['input'], 'independent_expected_tokens': expected,
                'constraints_checked': True, 'repeat_events': events,
                'repeat_wrong_answers': sum(r['wrong_tokens'] for r in events),
                'judged_file_sha256': sha256_file(path), 'pool_file_sha256': sha256_file(pool_path)})
    out = Path('reports/sft-first-findings-audit-v1.json')
    if out.exists(): raise ValueError('Refusing to overwrite audit')
    write_json(out, {'role': 'targeted_sft_findings_audit', 'findings': result,
        'note': 'Post-hoc diagnostic on two tasks; bounded independent oracles and 20 repeated executions. Not a benchmark-wide efficacy claim or proof of determinism.'})
    print([(r['id'], r['repeat_wrong_answers']) for r in result])
