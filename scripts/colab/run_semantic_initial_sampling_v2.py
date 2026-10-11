"""Sample and archive the first corrected RL batch with the unchanged sampler."""
import hashlib
import json
import runpy
import tarfile
from pathlib import Path
import torch

digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert 'A100' in torch.cuda.get_device_name() and torch.__version__ == '2.11.0+cu130'
assert torch.cuda.memory_allocated() == 0
launch = json.loads(Path('/content/semantic-online-sampling-launch.json').read_text())
assert launch['role'] == 'corrected_initial_online_sampling_launch'
archive = Path('/content/semantic-online-sampling-input.tar.gz')
assert digest(archive) == launch['archive_sha256']
root = Path('/content/icips-rl')
if root.exists():
    raise ValueError('Refusing to reuse sampling root')
root.mkdir()
with tarfile.open(archive) as tar:
    members = tar.getmembers()
    allowed = {'manifest.json', 'requests.json', 'selection.json', 'config.json',
        'sampler.py', 'qwen-resume-check.json', 'run.json', 'request.json'}
    assert {m.name for m in members} == allowed and len(members) == len(allowed)
    assert all(m.isfile() for m in members)
    tar.extractall(root, filter='data')
assert digest(root/'request.json') == launch['request_sha256']
request = json.loads((root/'request.json').read_text())
assert request['role'] == 'online_policy_sampling_request' and request['round_index'] == 0
for name, expected in request['files_sha256'].items():
    assert Path(name).name == name and digest(root/name) == expected
run = json.loads((root/'run.json').read_text())
assert digest(Path(run['adapter_path'])/'adapter_model.safetensors') == launch['initial_adapter_sha256']
print('CORRECTED_ONLINE_SAMPLING_START', flush=True)
runpy.run_path(str(root/'sampler.py'), run_name='__main__')
result = root/run['output_name']
complete = json.loads((result/'complete.json').read_text())
assert complete['requests'] == 128 and complete['groups'] == 32
assert digest(result/'samples.jsonl') == complete['samples_sha256']
output = Path('/content/semantic-online-round000-samples.tar.gz')
if output.exists():
    raise ValueError('Refusing to overwrite sample archive')
with tarfile.open(output, 'w:gz') as tar:
    for p in sorted(result.iterdir()):
        assert p.is_file()
        tar.add(p, arcname='result/'+p.name)
print('CORRECTED_ONLINE_SAMPLES_ARCHIVE', json.dumps(dict(path=str(output),
    bytes=output.stat().st_size, sha256=digest(output))), flush=True)
