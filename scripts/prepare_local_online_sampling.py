"""Package frozen online requests for the documented local sampler adaptation."""
import argparse
import json
from pathlib import Path
import shutil
from cexsearch.provenance import sha256_file, write_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--rollouts', type=Path, required=True)
p.add_argument('--adapter', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
read = lambda path: json.loads(path.read_text())
amendment = Path('configs/online-local-sampling-v1.json')
amend = read(amendment)
manifest = read(a.rollouts/'manifest.json')
if (manifest['role'] != 'training_policy_rollout_export'
    or manifest['online_protocol_sha256'] != amend['protocol_sha256']
    or not 1 <= manifest['round_index'] < 32):
    raise ValueError('Wrong later-round training export')
for name in ['requests', 'config', 'selection']:
    if sha256_file(a.rollouts/(name+'.json')) != manifest[name+'_sha256']:
        raise ValueError('Frozen rollout input changed: '+name)
if sha256_file(a.adapter/'adapter_model.safetensors') != manifest['config']['adapter_sha256']:
    raise ValueError('Wrong sampling adapter')
source_path = Path('scripts/colab/sample_training_groups.py')
if sha256_file(source_path) != amend['source_sampler_sha256']:
    raise ValueError('Frozen sampler changed')
source = source_path.read_text()
old_root = "Path('/content/icips-rl')"
old_install = """subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet',
    'transformers==4.57.1', 'accelerate==1.10.1', 'peft==0.17.1'], check=True)"""
new_check = """import importlib.metadata
for package, version in {'transformers':'4.57.1', 'accelerate':'1.10.1', 'peft':'0.17.1', 'torch':'2.11.0+cu130'}.items():
    if importlib.metadata.version(package) != version:
        raise ValueError('Install the pinned local environment: '+package)"""
if source.count(old_root) != 1 or source.count(old_install) != 1:
    raise ValueError('Unexpected frozen sampler structure')
if a.output.exists():
    raise ValueError('Refusing to overwrite sampler inputs or responses')
shutil.copytree(a.rollouts, a.output)
source = source.replace(old_root, f'Path({str(a.output.resolve())!r})').replace(old_install, new_check)
(a.output/'sampler.py').write_text(source)
shutil.copyfile(amendment, a.output/'local-sampling-amendment.json')
write_json(a.output/'run.json', dict(adapter_path=str(a.adapter.resolve()), output_name='result'))
request = dict(role='online_policy_sampling_request', round_index=manifest['round_index'],
    protocol_sha256=manifest['online_protocol_sha256'], preparer_sha256=sha256_file(Path(__file__)),
    files_sha256={path.name:sha256_file(path) for path in sorted(a.output.iterdir()) if path.is_file()})
write_json(a.output/'request.json', request)
wrapper = Path('scripts/colab/run_prepared_online_sampling.py').read_text()
if wrapper.count(old_root) != 1:
    raise ValueError('Unexpected wrapper root')
(a.output/'launch.py').write_text(wrapper.replace(old_root, f'Path({str(a.output.resolve())!r})'))
print(json.dumps(dict(round_index=manifest['round_index'], request_sha256=sha256_file(a.output/'request.json'),
    launcher_sha256=sha256_file(a.output/'launch.py'), output=str(a.output))))
