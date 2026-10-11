"""Audit 1236A hack-domain witnesses and verify single-case replacements.

The general problem permits 1..100 cases; the stated hack domain requires one.
This report keeps that distinction and never changes historical training data.
"""
import json
from dataclasses import asdict
from pathlib import Path
from cexsearch.provenance import sha256_file, sha256_text, write_json
from cexsearch.sandbox import Sandbox


def parse_cases(text):
    v = list(map(int, text.split()))
    if not v or not 1 <= v[0] <= 100 or len(v) != 1+3*v[0] or not all(0 <= x <= 100 for x in v[1:]):
        raise ValueError('Outside general Stones input domain')
    return [tuple(v[i:i+3]) for i in range(1,len(v),3)]


def oracle(a, b, c):
    # Enumerate counts of both operations, constrained by all three resources.
    return max(3*(x+y) for x in range(a+1) for y in range(c//2+1) if 2*x+y <= b)


def main():
    output = Path('reports/stones-hack-domain-audit-v1.json')
    if output.exists():
        raise ValueError('Refusing to overwrite evidence')
    path = Path('data/pool/1236_A.json')
    problem = json.loads(path.read_text())
    header = {'testlib.h':Path('data/dependencies/testlib/testlib.h').read_text()}
    pools=[]; rows=[]
    for folder in ['verified-pool-v1','verified-pool-rest-v1','verified-mutations-v1','verified-mutations-rest-v1']:
        p = Path('outputs')/folder/'1236_A-records.json'
        if p.exists():
            records=json.loads(p.read_text())
            pools.append(dict(path=str(p),sha256=sha256_file(p),rows=len(records)))
            rows.extend(records)
    results=[]
    with Sandbox(headers=header) as validator:
        if validator.compile(problem['validator']).status != 'compiled':
            raise RuntimeError('Validator compilation failed')
        probe='2\n0 0 0\n1 2 0\n'
        observation=validator.run(probe)
        if observation.status != 'ok' or observation.returncode != 0:
            raise ValueError('Validator no longer admits general-domain multi-case input')
        for row in rows:
            assert row['split']=='train' and sha256_text(row['source'])==row['source_sha256']
            cases=parse_cases(row['input'])
            result=dict(source_sha256=row['source_sha256'],source_kind=row['source_kind'],
                original_input=row['input'],original_input_sha256=sha256_text(row['input']),
                general_domain_valid=True,hack_domain_valid=len(cases)==1)
            if len(cases)==1:
                results.append(result); continue
            proposals=['1\n'+' '.join(map(str,case))+'\n' for case in cases]
            expected=[[str(oracle(*case))] for case in cases]
            with Sandbox() as candidate:
                if candidate.compile(row['source']).status != 'compiled':
                    raise RuntimeError('Candidate compilation failed')
                events=candidate.run_many(proposals)
                result['singleton_search']=[dict(input=t,expected_tokens=e,execution=asdict(x))
                    for t,e,x in zip(proposals,expected,events)]
                choices=[i for i,x in enumerate(events) if x.status=='ok' and x.returncode==0 and x.stdout.split()!=expected[i]]
                if not choices:
                    result['repair_status']='no_singleton_witness_found_in_original_cases'
                    results.append(result); continue
                i=choices[0]; text=proposals[i]; answer=expected[i]
                validation=validator.run(text)
                assert validation.status=='ok' and validation.returncode==0
                repeats=candidate.run_many([text]*20)
                assert all(x.status=='ok' and x.returncode==0 and x.stdout.split()!=answer for x in repeats)
            refs=[]
            for digest in row['reference_hashes']:
                sources=[s['code'] for s in problem['correct_submissions'] if sha256_text(s['code'])==digest]
                if len(sources)!=1: raise ValueError('Reference not uniquely identified')
                with Sandbox() as reference:
                    if reference.compile(sources[0]).status!='compiled': raise RuntimeError('Reference compilation failed')
                    event=reference.run(text)
                    assert event.status=='ok' and event.returncode==0 and event.stdout.split()==answer
                    refs.append(dict(source_sha256=digest,execution=asdict(event)))
            result.update(repair_status='verified_single_case_replacement',replacement_input=text,
                replacement_input_sha256=sha256_text(text),independent_expected_tokens=answer,
                constraints_checked=True,validator_execution=asdict(validation),reference_checks=refs,
                repeat_wrong_answers=20,repeat_events=[dict(**asdict(x),wrong_tokens=x.stdout.split()!=answer) for x in repeats])
            results.append(result)
            print(row['source_kind'],row['source_sha256'][:12],'replacement verified',repr(text),flush=True)
    exports=[]
    for folder in ['sft-human-stable-repaired-v1','sft-mutation-stable-repaired-v1']:
        p=Path('outputs')/folder/'train.jsonl'
        subset=[json.loads(line) for line in p.read_text().splitlines() if json.loads(line)['id']=='1236_A']
        affected=[r['source_sha256'] for r in subset if len(parse_cases(json.loads(r['messages'][-1]['content'])['input']))!=1]
        exports.append(dict(path=str(p),sha256=sha256_file(p),problem_rows=len(subset),outside_hack_domain_sources=affected))
    write_json(output,dict(role='stones_hack_domain_audit',problem_sha256=sha256_file(path),
        validator_sha256=sha256_text(problem['validator']),script_sha256=sha256_file(Path(__file__)),
        official_url='https://codeforces.com/problemset/problem/1236/A',
        interpretation='General-domain inputs with t>1 are valid contest inputs but outside the explicitly stated hack domain. Stage t=1 repairs for the corrected counterexample protocol; do not relabel historical general-domain wrong answers as nonexistent.',
        probe=dict(input=probe,execution=asdict(observation)),pools=pools,records=results,exports=exports,
        training_ready=False,historical_artifacts_modified=False))

if __name__=='__main__': main()
