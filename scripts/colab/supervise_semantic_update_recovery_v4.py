"""Launch the unchanged pending update after source inference, then await it.

This is execution supervision only. It never retries a launch, alters inputs,
resamples actions, or resets an optimizer. A client timeout is not a job failure.
"""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

base = Path('/content')
read = lambda p: json.loads(p.read_text())
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
source = read(base/'source-cap-recovery-v3/complete.json')
assert source['role'] == 'corrected_source_cap_recovery_suite_complete'
assert source['conditions'] == ['mutation-target','human-full','mutation-full']
for condition in source['conditions']:
    receipt = read(base/f'source-cap-recovery-v3/{condition}-archive.json')
    archive = base/f'source-semantic-cap-{condition}-recovery-v3.tar.gz'
    assert archive.stat().st_size == receipt['bytes'] and digest(archive) == receipt['sha256']
launch = read(base/'semantic-later-updates-launch.json')
assert launch['role'] == 'corrected_later_update_pair_launch' and launch['round_index'] == 3
parents = read(base/'semantic-online-parents-restored-v2.json')
assert parents['parent_round_index'] == 2
script = base/'launch_semantic_later_updates_v2.py'
assert digest(script) == launch['launcher_sha256']
assert digest(base/'semantic-later-updates-input.tar.gz') == launch['archive_sha256']
stage = base/'icips-semantic-round003-updates'
assert not stage.exists(), 'Inspect existing state; do not relaunch'
started = json.loads(subprocess.check_output([sys.executable, str(script)], text=True))
assert started['role'] == 'corrected_later_update_worker_launched' and started['round_index'] == 3
assert type(started['pid']) is int and started['pid'] > 0
assert started['log'] == str(stage/'worker.log')
print('SUPERVISED_RECOVERY_UPDATE_LAUNCHED', json.dumps(started), flush=True)
while not (stage/'complete.json').exists():
    status = Path('/proc')/str(started['pid'])/'status'
    if not status.exists():
        raise RuntimeError('Worker disappeared before pair completion; inspect saved logs')
    state = next(line for line in status.read_text().splitlines() if line.startswith('State:'))
    if state.split()[1] == 'Z':
        raise RuntimeError('Worker exited before pair completion; inspect saved logs')
    time.sleep(2)
complete = read(stage/'complete.json')
assert complete['role'] == 'corrected_later_update_pair_archived' and complete['round_index'] == 3
for branch, receipt in complete['archives'].items():
    assert branch in ('rloo','success_nll')
    archive = base/f'semantic-online-round003-{branch}-result.tar.gz'
    assert archive.stat().st_size == receipt['bytes'] and digest(archive) == receipt['sha256']
assert set(complete['archives']) == {'rloo','success_nll'}
print('SUPERVISED_RECOVERY_UPDATE_PAIR_ARCHIVED', json.dumps(complete), flush=True)
