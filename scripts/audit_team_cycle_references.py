"""Audit the excluded 592E action and all nine corrected training witnesses.

Bounded exact enumeration implements the statement's strict cyclic-overwhelming
relation directly. This is a post-hoc audit, never a replacement reward oracle.
"""
import itertools
import json
from pathlib import Path

from cexsearch.provenance import sha256_file, sha256_text, write_json
from cexsearch.sandbox import Sandbox


def exact_teams(test):
    values = list(map(int, test.split()))
    n, c, d = values[:3]
    assert 3 <= n <= 345678 and n <= 100  # Explicit independent-oracle bound.
    assert 1 <= c <= 10**9 and 1 <= d <= 10**9
    assert len(values) == 3+2*n
    points = list(zip(values[3::2], values[4::2]))
    assert len(set(points)) == n
    assert all(0 < x <= 10**9 and 0 < y <= 10**9 and (x, y) != (c, d)
               for x, y in points)
    vectors = [(x-c, y-d) for x, y in points]
    count = 0
    # For each unordered triple, either cyclic orientation is sufficient.
    # A zero determinant gives no overwhelming edge, including collinear ties.
    for a, b, z in itertools.combinations(vectors, 3):
        crosses = [a[0]*b[1]-a[1]*b[0], b[0]*z[1]-b[1]*z[0], z[0]*a[1]-z[1]*a[0]]
        count += all(x > 0 for x in crosses) or all(x < 0 for x in crosses)
    return str(count)


def repeated_outputs(source, test):
    with Sandbox() as runner:
        assert runner.compile(source).status == 'compiled'
        results = runner.run_many([test]*20)
    assert all(r.status == 'ok' and r.returncode == 0 for r in results)
    return [dict(status=r.status, returncode=r.returncode, stdout=r.stdout) for r in results]


def main():
    output = Path('reports/team-cycle-reference-disagreement-audit-v2.json')
    assert not output.exists()
    problem_path = Path('data/pool/592_E.json')
    problem = json.loads(problem_path.read_text())
    samples = Path('outputs/online-rloo-semantic-v2/round-002/samples-downloaded/result/samples.jsonl')
    matching = [r for r in map(json.loads, samples.read_text().splitlines())
                if r['id'] == '592_E' and r['sample_index'] == 3]
    assert len(matching) == 1
    action = matching[0]
    test = json.loads(action['response'])['input']
    expected = exact_teams(test)
    assert expected == '16'
    for a, b in zip(problem['original_public_tests']['input'], problem['original_public_tests']['output'], strict=True):
        assert exact_teams(a) == b.strip()
    assert exact_teams('3 2 2\n3 2\n2 3\n1 1\n') == '1'
    assert exact_teams('3 5 5\n6 6\n7 7\n4 4\n') == '0'
    pool_path = Path('outputs/verified-pool-rest-v1/592_E-records.json')
    pool = json.loads(pool_path.read_text())
    sources = {sha256_text(r['code']):r['code'] for r in problem['correct_submissions']}
    references = []
    for digest in pool[0]['reference_hashes']:
        events = repeated_outputs(sources[digest], test)
        references.append(dict(source_sha256=digest, repeat_events=events,
                               agrees_with_independent_oracle=all(r['stdout'].split() == [expected] for r in events)))
    assert len({tuple(r['stdout'].split()) for ref in references for r in ref['repeat_events']}) > 1
    assert sum(r['agrees_with_independent_oracle'] for r in references) == 1
    sources = {r['source_sha256']:r['source'] for r in pool}
    proposals_path = Path('../human-bug-transfer/outputs/mutation-proposals-rest-v1/592_E.json')
    sources.update({r['source_sha256']:r['source'] for r in json.loads(proposals_path.read_text())})
    audited, export_hashes = [], {}
    for condition, count in [('human-full', 6), ('mutation-full', 3)]:
        path = Path('outputs/semantic-training-exports-v2')/condition/'train.jsonl'
        rows = [r for r in map(json.loads, path.read_text().splitlines()) if r['id'] == '592_E']
        assert len(rows) == count
        export_hashes[condition] = sha256_file(path)
        for row in rows:
            witness = json.loads(row['messages'][-1]['content'])['input']
            answer = exact_teams(witness)
            source = sources[row['source_sha256']]
            assert sha256_text(source) == row['source_sha256']
            events = repeated_outputs(source, witness)
            assert all(e['stdout'].split() != [answer] for e in events)
            if condition == 'human-full':
                original = next(r for r in pool if r['source_sha256'] == row['source_sha256'])
                assert original['input'] == witness and original['expected'].split() == [answer]
            audited.append(dict(condition=condition, source_sha256=row['source_sha256'],
                input=witness, input_sha256=sha256_text(witness), independent_expected_tokens=[answer],
                constraints_checked=True, repeat_wrong_answers=20, repeat_events=events))
    write_json(output, dict(role='targeted_training_reference_disagreement_audit',
        problem='592_E', samples_sha256=sha256_file(samples), sample_group_id=action['group_id'],
        sample_index=3, input=test, independent_expected_tokens=[expected], constraints_checked=True,
        exact_public_samples_checked=2, strict_cycle_and_collinear_checks=True, references=references,
        training_witnesses=audited, corrected_export_sha256=export_hashes,
        problem_record_sha256=sha256_file(problem_path), pool_sha256=sha256_file(pool_path),
        mutation_proposals_sha256=sha256_file(proposals_path), audit_script_sha256=sha256_file(Path(__file__)),
        note='Valid disputed action remains excluded with its entire group under the frozen reward rule. One stored reference disagrees with exact enumeration. All six human and three mutation training witnesses on this task remain valid normal-exit wrong answers under the independent oracle. No source, target, reference selection, reward, or training protocol is changed. Bounded audit, not a proof of reference correctness on other inputs.'))
    print('AUDITED', len(audited), 'training witnesses; disputed reference action remains excluded', flush=True)


if __name__ == '__main__':
    main()
