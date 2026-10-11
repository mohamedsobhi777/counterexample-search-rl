"""Reproduce two validator omissions and audit existing witnesses symmetrically."""
import json
from pathlib import Path
from cexsearch.sandbox import Sandbox
from cexsearch.semantic_guards import check_supplement
from cexsearch.provenance import sha256_file, write_json

output = Path('reports/semantic-guard-batch01-v1.json')
if output.exists():
    raise ValueError('Refusing to overwrite audit evidence')
probes = {
    '1506_F': [('valid', '1\n1\n1\n1\n', True),
               ('unreachable_same_layer', '1\n2\n2 2\n1 2\n', False)],
    '331_D2': [('valid', '0 1000\n1\n0 0 U 0\n', True),
               ('outside_D2_bounds', '0 1001\n1\n0 0 U 0\n', False)],
}
tasks = {}
for ident, cases in probes.items():
    problem_path = Path('data/pool')/(ident+'.json')
    problem = json.loads(problem_path.read_text())
    observations = []
    with Sandbox(headers={'testlib.h':Path('data/dependencies/testlib/testlib.h').read_text()}) as validator:
        if validator.compile(problem['validator']).status != 'compiled':
            raise RuntimeError('Validator compilation failed')
        for name, text, valid in cases:
            result = validator.run(text)
            guard = check_supplement(ident, text)
            if result.status != 'ok' or result.returncode != 0 or guard['valid'] != valid:
                raise ValueError('Unexpected reproduction outcome')
            observations.append(dict(name=name, input=text, supplied_validator_status=result.status,
                supplied_validator_returncode=result.returncode, supplement=guard))
    pools = []
    for folder in ['verified-pool-v1','verified-pool-rest-v1','verified-mutations-v1','verified-mutations-rest-v1']:
        path = Path('outputs')/folder/(ident+'-records.json')
        if not path.exists():
            continue
        records = json.loads(path.read_text())
        checks = [dict(source_sha256=row['source_sha256'], **check_supplement(ident,row['input'])) for row in records]
        pools.append(dict(path=str(path), sha256=sha256_file(path), records=len(records),
            supplement_failures=sum(c['valid'] is not True for c in checks), checks=checks))
    tasks[ident] = dict(problem_sha256=sha256_file(problem_path), probes=observations, pools=pools)
    print(ident, 'reproduced omission; stored witness failures', sum(p['supplement_failures'] for p in pools), flush=True)
write_json(output, dict(role='semantic_validator_supplement_audit', tasks=tasks,
    helper_sha256=sha256_file(Path('src/cexsearch/semantic_guards.py')),
    script_sha256=sha256_file(Path(__file__)),
    note='Two concrete supplied-validator omissions reproduced. Existing witnesses checked against the specific supplements; this is not a complete correctness audit of all problem inputs or the 75-task training pool. Historical judge and datasets are unchanged.'))
