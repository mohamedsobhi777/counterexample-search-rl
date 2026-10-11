"""Preserve a prepared update while adapting only its execution paths/check."""
import argparse
import json
from pathlib import Path
import shutil
from cexsearch.provenance import sha256_file, write_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--source', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--adapter', type=Path, required=True)
p.add_argument('--parent-optimizer', type=Path)
a = p.parse_args()
read = lambda path: json.loads(path.read_text())
amendment = Path('configs/online-local-execution-v1.json')
amend = read(amendment)
request = read(a.source/'request.json')
original_request_hash = sha256_file(a.source/'request.json')
if request['role'] != 'online_policy_update_request':
    raise ValueError('Wrong prepared request')
for name, expected in request['files_sha256'].items():
    if Path(name).name != name or sha256_file(a.source/name) != expected:
        raise ValueError('Original update input changed: '+name)
if sha256_file(a.source/'trainer.py') != amend['source_trainer_sha256']:
    raise ValueError('Wrong frozen trainer')
if sha256_file(a.source/'protocol.json') != amend['protocol_sha256']:
    raise ValueError('Wrong frozen protocol')
for name, field in [('adapter_model.safetensors', 'parent_adapter_sha256'),
                    ('adapter_config.json', 'parent_adapter_config_sha256')]:
    if sha256_file(a.adapter/name) != request[field]:
        raise ValueError('Wrong local parent adapter')
if bool(request['round_index']) != bool(a.parent_optimizer):
    raise ValueError('Later rounds require their own saved optimizer')
if a.parent_optimizer:
    if sha256_file(a.parent_optimizer) != read(a.source/'parent-receipt.json')['optimizer_sha256']:
        raise ValueError('Wrong local parent optimizer')
check = Path('reports/local-qwen-online-resume-check-v1.json')
if sha256_file(check) != amend['local_resume_check_sha256']:
    raise ValueError('Local integration check changed')
source = (a.source/'trainer.py').read_text()
old = "Path('/content/icips-online-update')"
if source.count(old) != 1:
    raise ValueError('Unexpected trainer root declaration')
if a.output.exists():
    raise ValueError('Refusing to overwrite a prepared local update')
shutil.copytree(a.source, a.output)
(a.output/'trainer.py').write_text(source.replace(old, f'Path({str(a.output.resolve())!r})'))
shutil.copyfile(check, a.output/'qwen-resume-check.json')
shutil.copyfile(amendment, a.output/'local-execution-amendment.json')
request['adapter_path'] = str(a.adapter.resolve())
request['parent_optimizer_path'] = str(a.parent_optimizer.resolve()) if a.parent_optimizer else None
request['execution_migration'] = dict(original_request_sha256=original_request_hash,
    preparer_sha256=sha256_file(Path(__file__)), amendment_sha256=sha256_file(amendment))
for name in ['trainer.py', 'qwen-resume-check.json', 'local-execution-amendment.json']:
    request['files_sha256'][name] = sha256_file(a.output/name)
write_json(a.output/'request.json', request)
print(json.dumps(dict(branch=request['branch'], round_index=request['round_index'],
    request_sha256=sha256_file(a.output/'request.json'), output=str(a.output))))
