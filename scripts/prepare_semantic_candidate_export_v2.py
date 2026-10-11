"""Stage a provenance-preserving witness correction, explicitly not training-ready."""
import argparse
import json
from pathlib import Path
from cexsearch.provenance import sha256_file, sha256_text, write_json
from cexsearch.semantic_guards import check_supplement

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--source', type=Path, required=True)
p.add_argument('--repair-audit', type=Path, action='append', required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
if a.output.exists():
    raise ValueError('Refusing to overwrite a candidate export')
overlay_path = Path('configs/training-witness-repairs-v2.json')
overlay = json.loads(overlay_path.read_text())
if overlay['role'] != 'verified_training_witness_repair_overlay':
    raise ValueError('Wrong correction overlay')
audits = {sha256_file(path):json.loads(path.read_text()) for path in a.repair_audit}
repairs = {(r['id'],r['source_sha256']):r for r in overlay['repairs']}
if len(repairs) != len(overlay['repairs']):
    raise ValueError('Duplicate repairs')
for repair in repairs.values():
    report = audits[repair['repair_audit_sha256']]
    if repair['id'] == '1236_A':
        if report['role'] != 'stones_hack_domain_audit':
            raise ValueError('Wrong Stones repair report')
        matches = [r for r in report['records'] if r['source_sha256'] == repair['source_sha256']]
        if len(matches) != 1:
            raise ValueError('Missing or ambiguous source repair')
        report = matches[0]
        if (report['repair_status'] != 'verified_single_case_replacement'
            or report['source_kind'] != repair['source_kind']
            or report['original_input_sha256'] != repair['original_input_sha256']
            or len(report['reference_checks']) != 2
            or any(r['execution']['status'] != 'ok' or r['execution']['returncode'] != 0
                   or r['execution']['stdout'].split() != repair['replacement_expected_tokens']
                   for r in report['reference_checks'])):
            raise ValueError('Incomplete Stones repair evidence')
    elif repair['id'] != '260_B' or report['role'] != 'audited_prophecy_witness_repair':
        raise ValueError('Unsupported repair evidence')
    if (report['source_sha256'] != repair['source_sha256']
        or report['source_sha256'] != repair['source_sha256']
        or report['replacement_input'] != repair['replacement_input']
        or report['independent_expected_tokens'] != repair['replacement_expected_tokens']
        or report['constraints_checked'] is not True or report['repeat_wrong_answers'] != 20
        or len(report['repeat_events']) != 20
        or any(e['status'] != 'ok' or e['returncode'] != 0 or e['wrong_tokens'] is not True for e in report['repeat_events'])):
        raise ValueError('Incomplete or mismatched repair evidence')
source_manifest = json.loads((a.source/'manifest.json').read_text())
if source_manifest['role'] != 'supervised_training_export' or sha256_file(a.source/'train.jsonl') != source_manifest['dataset_sha256']:
    raise ValueError('Wrong frozen parent export')
lines = []
changes = []
checks = []
seen = set()
for line in (a.source/'train.jsonl').read_text().splitlines():
    row = json.loads(line)
    key = row['id'],row['source_sha256']
    if key in seen or row['split'] != 'train':
        raise ValueError('Duplicate or held-out parent row')
    seen.add(key)
    if len(row['messages']) != 2 or [m['role'] for m in row['messages']] != ['user','assistant']:
        raise ValueError('Unexpected training conversation')
    text = json.loads(row['messages'][-1]['content'])['input']
    if sha256_text(text) != row['witness_sha256']:
        raise ValueError('Original witness hash changed')
    if key in repairs:
        repair = repairs[key]
        if row['source_kind'] != repair['source_kind'] or sha256_text(text) != repair['original_input_sha256']:
            raise ValueError('Repair targets a different witness/source')
        changes.append(dict(id=key[0], source_sha256=key[1], old_witness_sha256=row['witness_sha256'],
            new_witness_sha256=sha256_text(repair['replacement_input']), repair_audit_sha256=repair['repair_audit_sha256']))
        text = repair['replacement_input']
        row['witness_sha256'] = sha256_text(text)
        row['messages'][-1]['content'] = json.dumps(dict(input=text))
        line = json.dumps(row, ensure_ascii=False)
    check = check_supplement(row['id'], text)
    checks.append(dict(id=key[0], source_sha256=key[1], **check))
    if check['covered'] and check['valid'] is not True:
        raise ValueError('Implemented semantic supplement rejects an exported witness')
    lines.append(line+'\n')
source_kinds = {json.loads(line)['source_kind'] for line in lines}
expected_repairs = {key for key, repair in repairs.items() if repair['source_kind'] in source_kinds}
if {(c['id'],c['source_sha256']) for c in changes} != expected_repairs:
    raise ValueError('Not all expected source-kind repairs were applied')
a.output.mkdir(parents=True)
(a.output/'train.jsonl').write_text(''.join(lines))
write_json(a.output/'supplement-checks.json', checks)
write_json(a.output/'manifest.json', dict(role='candidate_semantically_corrected_export', training_ready=False,
    parent_manifest_sha256=sha256_file(a.source/'manifest.json'), parent_dataset_sha256=sha256_file(a.source/'train.jsonl'),
    dataset_sha256=sha256_file(a.output/'train.jsonl'), rows=len(lines), changes=changes,
    implemented_supplement_rows=sum(c['covered'] for c in checks),
    unaudited_supplement_rows=sum(not c['covered'] for c in checks),
    checks_sha256=sha256_file(a.output/'supplement-checks.json'), overlay_sha256=sha256_file(overlay_path),
    helper_sha256=sha256_file(Path('src/cexsearch/semantic_guards.py')), preparer_sha256=sha256_file(Path(__file__)),
    note='Staged correction only. Focused review covers all75 training tasks; full validator replay, versioned judgment, source matching and tokenizer budget reaudits are outstanding. Historical records are unchanged.'))
print(dict(rows=len(lines), repaired_witnesses=len(changes), supplement_checked_rows=sum(c['covered'] for c in checks), training_ready=False))
