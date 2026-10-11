"""Package later corrected-policy sampling without changing the frozen sampler."""
import argparse
import json
import shutil
import tarfile
from pathlib import Path
from cexsearch.provenance import sha256_file, write_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--rollouts', type=Path, required=True)
p.add_argument('--adapter', type=Path, required=True)
p.add_argument('--remote-adapter', required=True)
p.add_argument('--previous-rollouts', type=Path, required=True)
p.add_argument('--previous-samples', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
read = lambda p: json.loads(p.read_text())
protocol_path = Path('configs/online-rloo-semantic-v2.json')
protocol = read(protocol_path)
manifest = read(a.rollouts/'manifest.json')
previous = read(a.previous_rollouts/'manifest.json')
index = manifest['round_index']
assert 1 <= index < protocol['rounds'] and previous['round_index'] == index-1
for m in [manifest, previous]:
    assert m['online_protocol_sha256'] == sha256_file(protocol_path)
    assert m['semantic_reward_protocol_sha256'] == protocol['semantic_reward_protocol_sha256']
for name in ['requests', 'config', 'selection']:
    assert sha256_file(a.rollouts/(name+'.json')) == manifest[name+'_sha256']
assert sha256_file(a.adapter/'adapter_model.safetensors') == manifest['config']['adapter_sha256']
previous_complete = read(a.previous_samples/'complete.json')
previous_metadata = read(a.previous_samples/'metadata.json')
assert previous_metadata['manifest_sha256'] == sha256_file(a.previous_rollouts/'manifest.json')
assert previous_complete['requests'] == previous['requests']
assert sha256_file(a.previous_samples/'samples.jsonl') == previous_complete['samples_sha256']
sampler = Path('scripts/colab/sample_training_groups.py')
assert sha256_file(sampler) == protocol['implementation_sha256'][str(sampler)]
runner = Path('scripts/colab/run_next_semantic_online_sampling_v2.py')
archive = a.output.parent/'sampling-input.tar.gz'
launch = a.output.parent/'sampling-launch.json'
if a.output.exists() or archive.exists() or launch.exists():
    raise ValueError('Refusing to overwrite sampling inputs')
shutil.copytree(a.rollouts, a.output)
shutil.copyfile(sampler, a.output/'sampler.py')
shutil.copyfile(protocol_path, a.output/'protocol.json')
write_json(a.output/'run.json', dict(adapter_path=a.remote_adapter,
    output_name=f'semantic-online-round{index:03d}-result'))
write_json(a.output/'request.json', dict(role='online_policy_sampling_request',
    round_index=index, protocol_sha256=sha256_file(protocol_path),
    preparer_sha256=sha256_file(Path(__file__)),
    files_sha256={p.name:sha256_file(p) for p in a.output.iterdir()}))
with tarfile.open(archive, 'x:gz') as tar:
    for path in sorted(a.output.iterdir()):
        tar.add(path, arcname=path.name)
write_json(launch, dict(role='corrected_next_online_sampling_launch',
    round_index=index, archive_sha256=sha256_file(archive),
    request_sha256=sha256_file(a.output/'request.json'),
    runner_sha256=sha256_file(runner),
    previous_rollout_manifest_sha256=sha256_file(a.previous_rollouts/'manifest.json'),
    previous_sampling_completion_sha256=sha256_file(a.previous_samples/'complete.json')))
print(dict(round_index=index, requests=manifest['requests'], archive_sha256=sha256_file(archive)))
