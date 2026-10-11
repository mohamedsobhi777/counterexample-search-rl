"""Require exact semantic and repeat audit coverage for a completed episode round."""
import argparse
import json
from pathlib import Path
from cexsearch.episode_io import load_round
from cexsearch.episode_metrics import costs
from cexsearch.provenance import sha256_file, write_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--round', type=Path, required=True)
p.add_argument('--summary', type=Path, required=True)
p.add_argument('--audit-input', type=Path, required=True)
p.add_argument('--audit', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
if a.output.exists():
    raise ValueError('Refusing to overwrite audited episode report')
episodes, manifest = load_round(a.round)
summary = json.loads(a.summary.read_text())
if manifest['round_index'] != 1 or summary['rounds_completed'] != 1:
    raise ValueError('This binder requires the complete first attempt')
if any(len(e.events) != 1 for e in episodes):
    raise ValueError('Missing or extra episode events')
if summary['round_manifest_sha256'] != sha256_file(a.round/'manifest.json'):
    raise ValueError('Different summarized round')
if summary['judgments_sha256'] != sha256_file(a.round/'judgments.json'):
    raise ValueError('Judgments changed')
for key, value in costs(episodes).items():
    if key in summary and summary[key] != value:
        raise ValueError('Summary accounting differs: '+key)
judgments = json.loads((a.round/'judgments.json').read_text())
indexed = {(r['id'], r['source_sha256']): r for r in judgments}
events = {(e.problem_id, e.source_sha256): e.events[0] for e in episodes}
if len(indexed) != len(judgments) or indexed.keys() != events.keys():
    raise ValueError('Judgment identities differ from hashed episodes')
for key, row in indexed.items():
    if row['found'] != events[key]['found'] or row['status'] != events[key]['status']:
        raise ValueError('Judgments differ from episode outcomes')
for problem in {r['id'] for r in judgments}:
    if json.loads((a.audit_input/(problem+'.json')).read_text()) != [r for r in judgments if r['id'] == problem]:
        raise ValueError('Audit inputs differ from original judgments')
positives = {key: row for key, row in indexed.items() if row['found']}
audit = json.loads(a.audit.read_text())
if audit['role'] != 'targeted_model_findings_audit':
    raise ValueError('Wrong findings audit role')
if audit['audit_script_sha256'] != sha256_file(Path('scripts/audit_first_sft_findings.py')):
    raise ValueError('Audit implementation changed')
seen = set()
for finding in audit['findings']:
    key = finding['id'], finding['source_sha256']
    if key not in positives or key in seen:
        raise ValueError('Unexpected or duplicate audited finding')
    original = positives[key]
    expected = finding['independent_expected_tokens']
    if finding['judged_file_sha256'] != sha256_file(a.audit_input/(key[0]+'.json')):
        raise ValueError('Audited judgment file changed')
    if finding['pool_file_sha256'] != sha256_file(Path('outputs/verified-validation-v2')/(key[0]+'-records.json')):
        raise ValueError('Audited candidate pool changed')
    if finding['input'] != original['input'] or expected != original['expected'].split():
        raise ValueError('Independent input or answer differs')
    if finding['constraints_checked'] is not True or finding['repeat_wrong_answers'] != 20 or len(finding['repeat_events']) != 20:
        raise ValueError('Incomplete semantic or repeat check')
    if any(e['status'] != 'ok' or e['returncode'] != 0 or e['wrong_tokens'] is not True
           or e['stdout'].split() == expected for e in finding['repeat_events']):
        raise ValueError('Unconfirmed repeated normal-exit wrong answer')
    seen.add(key)
if seen != positives.keys() or len(seen) != summary['found']:
    raise ValueError('Incomplete positive-finding audit coverage')
write_json(a.output, dict(summary, role='audited_first_attempt_episode_validation',
    source_summary_sha256=sha256_file(a.summary), audit_sha256=sha256_file(a.audit),
    all_positive_findings_audited=True, audited_findings=len(seen), repeats_per_finding=20,
    binder_sha256=sha256_file(Path(__file__)),
    note='Single-seed development evaluation. Every positive has independent constraint/expected-output checks and 20 normal-exit wrong-answer repeats. This does not establish general validator correctness, eliminate pretraining contamination, or demonstrate an improvement over a control.'))
print('All', len(seen), 'first-attempt discoveries independently audited')
