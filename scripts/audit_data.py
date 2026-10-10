"""Audit a pinned development shard and upstream UOJ metadata without executing code."""
import collections
import json
import subprocess
from pathlib import Path
import pyarrow.parquet as pq
from cexsearch.provenance import sha256_file, sha256_text, write_json

config = json.loads(Path('configs/pilot.json').read_text())
shard = Path('data/code_contests') / config['shard']
rows = pq.read_table(shard).to_pylist()
manifest = []
for index, row in enumerate(rows):
    programs = {}
    for kind in ['solutions', 'incorrect_solutions']:
        programs[kind] = [dict(language=lang, sha256=sha256_text(code), bytes=len(code.encode()))
                          for lang, code in zip(row[kind]['language'], row[kind]['solution'])]
    manifest.append(dict(row=index, name=row['name'], source=row['source'],
        statement_sha256=sha256_text(row['description']),
        normalized_statement_sha256=sha256_text(' '.join(row['description'].split())),
        cf_contest_id=row['cf_contest_id'], cf_index=row['cf_index'], cf_rating=row['cf_rating'],
        cf_tags=row['cf_tags'], input_file=row['input_file'], output_file=row['output_file'],
        tests={key: len(row[key]['input']) for key in ['public_tests','private_tests','generated_tests']},
        programs=programs))
summary = dict(dataset=config['dataset'], revision=config['revision'], shard=config['shard'],
    shard_sha256=sha256_file(shard), role='development_only', problems=len(rows),
    no_correct_programs=sum(not r['solutions']['solution'] for r in rows),
    no_incorrect_programs=sum(not r['incorrect_solutions']['solution'] for r in rows),
    file_io_problems=sum(bool(r['input_file'] or r['output_file']) for r in rows),
    normalized_statement_duplicate_rows=len(rows)-len({m['normalized_statement_sha256'] for m in manifest}),
    language_counts={key: dict(collections.Counter(str(lang) for r in rows for lang in r[key]['language'])) for key in ['solutions','incorrect_solutions']},
    test_counts={key:sum(len(r[key]['input']) for r in rows) for key in ['public_tests','private_tests','generated_tests']},
    exclusions_note='Counts describe one training shard, not the complete dataset. Programs are not yet execution-validated.')
uoj=Path('data/upstream/UOJ-Bench')
summary['uoj']={'revision':subprocess.check_output(['git','-C',str(uoj),'rev-parse','HEAD'],text=True).strip(),
 'root_license_files':[p.name for p in uoj.iterdir() if p.name.lower().startswith(('license','copying'))],
 'requires_judge_api': True, 'files': {}}
for p in sorted((uoj/'dataset').glob('*.json')):
    data=json.loads(p.read_text())
    summary['uoj']['files'][p.name]={'rows':len(data),'sha256':sha256_file(p),
        'unique_problems':len({r['problem_id'] for r in data})}
write_json(Path('data/manifests/train-shard-00000.json'),manifest)
write_json(Path('reports/data-audit.json'),summary)
print(json.dumps(summary,indent=2))
