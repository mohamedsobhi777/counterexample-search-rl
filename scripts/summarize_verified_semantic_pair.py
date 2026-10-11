"""Bind paired corrected updates to checkpoint, optimizer and shared-data checks."""
import argparse
import json
from pathlib import Path
from cexsearch.provenance import sha256_file, write_json
from cexsearch.update_selection import select_update_data

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--round-root', type=Path, required=True)
p.add_argument('--verification-prefix', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
if a.output.exists():
    raise ValueError('Refusing to overwrite paired verification')
read = lambda p: json.loads(p.read_text())
protocol_path = Path('configs/online-rloo-semantic-v2.json')
protocol_hash = sha256_file(protocol_path)
reports = {}; requests = {}; logps = {}; evidence = {}
for branch in ['rloo', 'success_nll']:
    bundle = a.round_root/(branch+'-update-input')
    result = a.round_root/(branch+'-downloaded')/'result'
    request = read(bundle/'request.json')
    report = read(result/'report.json')
    complete = read(result/'complete.json')
    verified_path = Path(str(a.verification_prefix)+f'-{branch}-verified-v2.json')
    optimizer_path = Path(str(a.verification_prefix)+f'-{branch}-optimizer-verified-v2.json')
    verified = read(verified_path); optimizer = read(optimizer_path)
    assert verified['role'] == 'verified_online_policy_round'
    assert verified['report'] == report and verified['completion'] == complete
    assert verified['optimizer_receipt'] == read(result/'optimizer-receipt.json')
    assert verified['verification']['verification_script_sha256'] == sha256_file(Path('scripts/verify_online_round.py'))
    assert optimizer['role'] == 'verified_online_optimizer_payload'
    assert optimizer['verifier_sha256'] == sha256_file(Path('scripts/verify_online_optimizer.py'))
    assert optimizer['result_verification_sha256'] == sha256_file(verified_path)
    assert optimizer['branch'] == report['branch'] == request['branch'] == branch
    assert optimizer['round_index'] == report['round_index'] == request['round_index']
    assert optimizer['adapter_sha256'] == sha256_file(result/'adapter/adapter_model.safetensors')
    assert optimizer['optimizer_sha256'] == sha256_file(result/'optimizer.pt')
    assert all(v is True for v in optimizer['checks'].values())
    assert request['protocol_sha256'] == report['protocol_sha256'] == protocol_hash
    assert report['request_sha256'] == sha256_file(bundle/'request.json')
    for name, expected in complete['files_sha256'].items():
        path = Path(name)
        assert not path.is_absolute() and '..' not in path.parts
        assert sha256_file(result/path) == expected
    for name, expected in request['files_sha256'].items():
        assert Path(name).name == name and sha256_file(bundle/name) == expected
    rows = [json.loads(x) for x in (result/'pre-update-log-probabilities.jsonl').read_text().splitlines()]
    logps[branch] = {(r['group_id'], r['sample_index']):r for r in rows}
    assert len(rows) == len(logps[branch])
    reports[branch] = report; requests[branch] = request
    evidence.update({str(verified_path):sha256_file(verified_path), str(optimizer_path):sha256_file(optimizer_path)})
assert reports['rloo']['round_index'] == reports['success_nll']['round_index']
assert reports['rloo']['selection'] == reports['success_nll']['selection']
for name in ['protocol.json', 'rollout-manifest.json', 'requests.json',
             'reward-manifest.json', 'rewards.jsonl', 'groups.json']:
    assert requests['rloo']['files_sha256'][name] == requests['success_nll']['files_sha256'][name]
bundle = a.round_root/'rloo-update-input'
rows = [json.loads(x) for x in (bundle/'rewards.jsonl').read_text().splitlines()]
_, positives, selection = select_update_data(rows, read(bundle/'groups.json'), 4)
assert selection == reports['rloo']['selection']
keys = {(r['group_id'], r['sample_index']) for r in positives}
assert keys == logps['success_nll'].keys()
overlap = keys & logps['rloo'].keys()
differences = []
for key in overlap:
    left = logps['rloo'][key]['token_log_probabilities']
    right = logps['success_nll'][key]['token_log_probabilities']
    assert len(left) == len(right)
    differences.extend(abs(x-y) for x,y in zip(left,right))
index = reports['rloo']['round_index']
if index == 0:
    assert requests['rloo']['parent_adapter_sha256'] == requests['success_nll']['parent_adapter_sha256']
    if reports['rloo']['update']['optimizer_steps']:
        assert overlap == keys and all(x == 0 for x in differences)
write_json(a.output, dict(role='verified_corrected_online_update_pair', round_index=index,
    **reports, shared_positive_sequences=len(positives),
    shared_positive_completion_tokens=sum(len(r['completion_ids']) for r in positives),
    overlapping_preupdate_tokens=len(differences),
    max_shared_preupdate_logprob_difference=max(differences) if differences else None,
    verification_sha256=evidence, summarizer_sha256=sha256_file(Path(__file__)),
    note='Same frozen fresh reward stream, separate evolving weights and AdamW states. Later-round pre-update probabilities need not agree because parents differ. A no-signal RL branch need not forward any examples; the NLL branch still uses all eligible successes. Training progress only, not validation efficacy.'))
print(dict(round_index=index, rloo_steps=reports['rloo']['total_optimizer_steps'],
           success_nll_steps=reports['success_nll']['total_optimizer_steps'], positives=len(positives)))
