"""Preserve completed preceding samples, run unchanged sampling, archive output.

Run in a fresh detached Python process. A repeated launch fails before sampling
because its preceding root has already been preserved. Do not automatically retry.
"""
import hashlib
import json
import runpy
import tarfile
from pathlib import Path
import torch

read = lambda p: json.loads(p.read_text())
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
base = Path('/content')
launch = read(base/'semantic-online-next-sampling-launch.json')
assert launch['role'] == 'corrected_next_online_sampling_launch'
assert digest(Path(__file__)) == launch['runner_sha256']
index = launch['round_index']
assert type(index) is int and 1 <= index < 32
assert 'A100' in torch.cuda.get_device_name() and torch.__version__ == '2.11.0+cu130'
assert torch.cuda.memory_allocated() == 0
archive = base/'semantic-online-next-sampling-input.tar.gz'
assert digest(archive) == launch['archive_sha256']
root = base/'icips-rl'
retained = base/f'semantic-online-round{index-1:03d}-sampling-root'
output = base/f'semantic-online-round{index:03d}-samples.tar.gz'
receipt_path = base/f'semantic-online-round{index:03d}-samples-receipt.json'
if retained.exists() or output.exists() or receipt_path.exists():
    raise ValueError('Existing sampling state; inspect rather than repeat')
previous = read(root/'manifest.json')
previous_run = read(root/'run.json')
assert previous['round_index'] == index-1
assert digest(root/'manifest.json') == launch['previous_rollout_manifest_sha256']
assert Path(previous_run['output_name']).name == previous_run['output_name']
previous_result = root/previous_run['output_name']
assert digest(previous_result/'complete.json') == launch['previous_sampling_completion_sha256']
assert digest(previous_result/'samples.jsonl') == read(previous_result/'complete.json')['samples_sha256']
with tarfile.open(archive) as tar:
    members = tar.getmembers()
    allowed = {'manifest.json', 'requests.json', 'selection.json', 'config.json',
               'sampler.py', 'protocol.json', 'run.json', 'request.json'}
    assert len(members) == len(allowed) and {m.name for m in members} == allowed
    assert all(m.isfile() for m in members)
    root.rename(retained)
    root.mkdir()
    tar.extractall(root, filter='data')
assert digest(root/'request.json') == launch['request_sha256']
request = read(root/'request.json')
assert request['round_index'] == index and request['role'] == 'online_policy_sampling_request'
for name, expected in request['files_sha256'].items():
    assert Path(name).name == name and digest(root/name) == expected
protocol = read(root/'protocol.json')
manifest = read(root/'manifest.json')
assert request['protocol_sha256'] == digest(root/'protocol.json') == manifest['online_protocol_sha256']
assert manifest['semantic_reward_protocol_sha256'] == protocol['semantic_reward_protocol_sha256']
assert digest(root/'sampler.py') == protocol['implementation_sha256']['scripts/colab/sample_training_groups.py']
print('CORRECTED_NEXT_SAMPLING_START', index, flush=True)
runpy.run_path(str(root/'sampler.py'), run_name='__main__')
run = read(root/'run.json')
result = root/run['output_name']
complete = read(result/'complete.json')
assert complete['requests'] == manifest['requests'] == 128 and complete['groups'] == 32
assert digest(result/'samples.jsonl') == complete['samples_sha256']
with tarfile.open(output, 'x:gz') as tar:
    for path in sorted(result.iterdir()):
        assert path.is_file()
        tar.add(path, arcname='result/'+path.name)
receipt = dict(role='corrected_online_sample_archive', round_index=index,
    path=str(output), bytes=output.stat().st_size, sha256=digest(output),
    completion_sha256=digest(result/'complete.json'))
receipt_path.write_text(json.dumps(receipt, indent=2)+'\n')
print('CORRECTED_NEXT_SAMPLES_ARCHIVE', json.dumps(receipt), flush=True)
