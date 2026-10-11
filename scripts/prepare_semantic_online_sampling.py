"""Package the frozen corrected initial rollout for unchanged GPU sampling."""
import argparse
import json
import shutil
import tarfile
from pathlib import Path
from cexsearch.provenance import sha256_file, write_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
if a.output.exists():
    raise ValueError('Refusing to overwrite sampling inputs')
protocol_path = Path('configs/online-rloo-semantic-v2.json')
protocol = json.loads(protocol_path.read_text())
source = Path('outputs/online-rloo-semantic-v2/round-000/rollouts')
manifest = json.loads((source/'manifest.json').read_text())
assert manifest['round_index'] == 0 and manifest['online_protocol_sha256'] == sha256_file(protocol_path)
assert manifest['config']['adapter_sha256'] == protocol['initial_adapter_sha256']
for name in ['requests', 'config', 'selection']:
    assert sha256_file(source/(name+'.json')) == manifest[name+'_sha256']
check_path = Path('reports/qwen-online-semantic-resume-check-v2.json')
check = json.loads(check_path.read_text())
assert check['initial_adapter_sha256'] == protocol['initial_adapter_sha256']
for field in ['saved_adapter_reload_exact', 'skipped_round_weights_and_moments_exact',
              'restored_moments_exact', 'resumed_weights_exact', 'resumed_moments_exact',
              'resumed_preupdate_log_probabilities_exact']:
    assert check[field] is True
sampler = Path('scripts/colab/sample_training_groups.py')
assert sha256_file(sampler) == protocol['implementation_sha256'][str(sampler)]
shutil.copytree(source, a.output)
shutil.copyfile(sampler, a.output/'sampler.py')
shutil.copyfile(check_path, a.output/'qwen-resume-check.json')
write_json(a.output/'run.json', dict(adapter_path='/content/icips-semantic-initial/result/adapter',
    output_name='semantic-online-round000-result'))
write_json(a.output/'request.json', dict(role='online_policy_sampling_request', round_index=0,
    protocol_sha256=sha256_file(protocol_path), preparer_sha256=sha256_file(Path(__file__)),
    files_sha256={p.name:sha256_file(p) for p in a.output.iterdir()}))
archive = a.output.parent/'sampling-input.tar.gz'
if archive.exists():
    raise ValueError('Refusing to overwrite sampler archive')
with tarfile.open(archive, 'w:gz') as tar:
    for path in sorted(a.output.iterdir()):
        tar.add(path, arcname=path.name)
write_json(a.output.parent/'sampling-launch.json', dict(role='corrected_initial_online_sampling_launch',
    archive_sha256=sha256_file(archive), request_sha256=sha256_file(a.output/'request.json'),
    initial_adapter_sha256=protocol['initial_adapter_sha256']))
print('Prepared 128 fresh corrected-policy actions; no optimizer update')
