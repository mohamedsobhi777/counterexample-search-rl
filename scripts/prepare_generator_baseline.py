"""Freeze the published-generator baseline without reading failure witnesses."""
import argparse
import json
import subprocess
from pathlib import Path
from cexsearch.generator_baseline import instrument, schedule
from cexsearch.provenance import sha256_file, sha256_text, write_json

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--initial-round',type=Path,default=Path('outputs/episodes-base-feedback-v1/round-000'))
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
if a.output.exists():raise ValueError('Refusing to overwrite frozen manifest')
m=json.loads((a.initial_round/'manifest.json').read_text())
requests_path=a.initial_round/'requests.json'
assert m['round_index']==0 and m['active']==m['eligible']==112
assert sha256_file(requests_path)==m['requests_sha256']
requests=json.loads(requests_path.read_text())
assert len(requests)==112 and all(r['split']=='validation' and r['attempt']==0 for r in requests)
keys=sorted((r['id'],r['source_sha256']) for r in requests)
assert len(set(keys))==112
split_path=Path('configs/problem-splits-v1.json')
split={r['id']:r for r in json.loads(split_path.read_text())}
header=Path('data/dependencies/testlib/testlib.h')
assert sha256_file(header)==json.loads(Path('configs/ccplus.json').read_text())['testlib_sha256']
problems={}
for id in sorted({r['id'] for r in requests}):
    path=Path('data/pool')/(id+'.json')
    assert split[id]['split']=='validation' and sha256_file(path)==split[id]['record_sha256']
    record=json.loads(path.read_text())
    # No construction records, private inputs, or labels inform this schedule.
    source=record['generator']
    problems[id]=dict(record_sha256=sha256_file(path),generator_sha256=sha256_text(source),
        instrumented_sha256=sha256_text(instrument(source)),
        **schedule(record['generator_cmd'],id,20261011,32))
assert len(problems)==19
write_json(a.output,dict(role='frozen_published_generator_validation',seed=20261011,
    budgets=[4,32],max_input_bytes=8192,output_limit=8193,timeout_seconds=2.5,
    candidates=[dict(id=id,source_sha256=h) for id,h in keys],
    initial_manifest_sha256=sha256_file(a.initial_round/'manifest.json'),
    requests_sha256=sha256_file(requests_path),split_manifest_sha256=sha256_file(split_path),
    testlib_sha256=sha256_file(header),
    image=subprocess.check_output(['docker','image','inspect','cexsearch-runner:pilot','--format','{{.Id}}'],text=True).strip(),
    helper_sha256=sha256_file(Path('src/cexsearch/generator_baseline.py')),problems=problems))
print('Frozen',len(problems),'problems;',len(keys),'candidates')
