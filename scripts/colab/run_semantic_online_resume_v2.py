"""Run the unchanged isolated resume diagnostic from the corrected SFT endpoint."""
import hashlib
import json
import runpy
import subprocess
import sys
import tarfile
from pathlib import Path
import torch

digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert 'A100' in torch.cuda.get_device_name() and torch.__version__ == '2.11.0+cu130'
assert torch.cuda.memory_allocated() == 0
subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet',
    'transformers==4.57.1', 'accelerate==1.10.1', 'peft==0.17.1'], check=True)
checkpoint = Path('/content/semantic-initial-sft.tar.gz')
assert digest(checkpoint) == 'e1f3c4fcbda7a36f85c063341dafd8e86e8a6860ae0c4ef554162f5943961420'
initial = Path('/content/icips-semantic-initial')
root = Path('/content/qwen-online-resume-check-v1')
if initial.exists() or root.exists():
    raise ValueError('Refusing to reuse diagnostic roots')
initial.mkdir()
with tarfile.open(checkpoint) as tar:
    members = tar.getmembers()
    assert all(m.isfile() and m.name.startswith('result/') and '..' not in Path(m.name).parts for m in members)
    assert len({m.name for m in members}) == len(members)
    tar.extractall(initial, filter='data')
assert digest(initial/'result/adapter/adapter_model.safetensors') == 'b33e4423f655f47be776e08601ed782256de5c01bd47943bff329d41d3d8d831'
archive = Path('/content/semantic-online-resume-input.tar.gz')
assert digest(archive) == '8cd957db2fb6b8a9abb3243f0c624fd6b0b7fc467aa947f442a6dc839446ec04'
root.mkdir()
with tarfile.open(archive) as tar:
    members = tar.getmembers()
    allowed = {'protocol.json', 'check_qwen_online_resume.py', 'sequence_update.py',
        'policy_gradient.py', 'optimizer_resume.py', 'run.json', 'manifest.json'}
    assert {m.name for m in members} == allowed and len(members) == len(allowed)
    assert all(m.isfile() for m in members)
    tar.extractall(root, filter='data')
assert digest(root/'manifest.json') == '95f3aa49088a789f02e9a0396034b120bb028733c316ee97cab0920e00e1eb24'
manifest = json.loads((root/'manifest.json').read_text())
for name, expected in manifest['files_sha256'].items():
    assert Path(name).name == name and digest(root/name) == expected
print('CORRECTED_RESUME_DIAGNOSTIC_START', flush=True)
runpy.run_path(str(root/'check_qwen_online_resume.py'), run_name='__main__')
complete = json.loads((root/'result/complete.json').read_text())
assert digest(root/'result/report.json') == complete['report_sha256']
output = Path('/content/semantic-online-resume-result.tar.gz')
if output.exists():
    raise ValueError('Refusing to overwrite diagnostic archive')
with tarfile.open(output, 'w:gz') as tar:
    for p in sorted((root/'result').rglob('*')):
        if p.is_file():
            tar.add(p, arcname='result/'+str(p.relative_to(root/'result')))
print('CORRECTED_RESUME_DIAGNOSTIC_ARCHIVE', json.dumps(dict(path=str(output),
    bytes=output.stat().st_size, sha256=digest(output))), flush=True)
