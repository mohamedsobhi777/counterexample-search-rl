"""Execute only a frozen validation generator bank; no candidate programs run."""
import argparse
import concurrent.futures
import dataclasses
import json
from pathlib import Path
from cexsearch.generator_baseline import instrument
from cexsearch.provenance import git_state, sha256_file, sha256_text, write_json
from cexsearch.sandbox import Sandbox

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--manifest',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--workers',type=int,default=3)
a=p.parse_args()
if not 1<=a.workers<=3:raise ValueError('Worker limit must be 1..3')
if a.output.exists():raise ValueError('Refusing to overwrite bank')
m=json.loads(a.manifest.read_text())
assert m['role']=='frozen_published_generator_validation'
assert sha256_file(Path('src/cexsearch/generator_baseline.py'))==m['helper_sha256']
assert sha256_file(Path('configs/problem-splits-v1.json'))==m['split_manifest_sha256']
splits={r['id']:r for r in json.loads(Path('configs/problem-splits-v1.json').read_text())}
header=Path('data/dependencies/testlib/testlib.h')
assert sha256_file(header)==m['testlib_sha256']
for id,entry in m['problems'].items():
    assert splits[id]['split']=='validation'
    assert sha256_file(Path('data/pool')/(id+'.json'))==entry['record_sha256']
a.output.mkdir(parents=True)
write_json(a.output/'metadata.json',dict(role='published_generator_input_bank',git=git_state(),
    manifest_sha256=sha256_file(a.manifest),runner_sha256=sha256_file(Path(__file__))))


def generate(id,entry):
    record=json.loads((Path('data/pool')/(id+'.json')).read_text())
    source=record['generator'];patched=instrument(source)
    assert sha256_text(source)==entry['generator_sha256']
    assert sha256_text(patched)==entry['instrumented_sha256']
    (a.output/(id+'-generator.cpp')).write_text(patched)
    with Sandbox(image=m['image'],headers={'testlib.h':header.read_text()}) as box:
        compilation=box.compile(patched)
        report=dict(id=id,compilation=dataclasses.asdict(compilation),proposals=[])
        if compilation.status=='compiled':
            executions=box.run_many(['']*len(entry['proposals']),
                args=[p['argv'] for p in entry['proposals']],
                timeout=m['timeout_seconds'],output_limit=m['output_limit'])
            for proposal,execution in zip(entry['proposals'],executions):
                report['proposals'].append(dict(**proposal,execution=dataclasses.asdict(execution),
                    output_sha256=sha256_text(execution.stdout),
                    usable=execution.status=='ok' and len(execution.stdout.encode())<=m['max_input_bytes']))
    write_json(a.output/(id+'.json'),report)
    print(id,compilation.status,sum(p['usable'] for p in report['proposals']),flush=True)
    return id,sha256_file(a.output/(id+'.json'))

with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as executor:
    futures=[executor.submit(generate,id,entry) for id,entry in m['problems'].items()]
    files=dict(f.result() for f in concurrent.futures.as_completed(futures))
write_json(a.output/'complete.json',dict(problems=len(files),report_hashes=files,
    manifest_sha256=sha256_file(a.manifest)))
print('Input bank complete; validation and discovery judging remain required.')
