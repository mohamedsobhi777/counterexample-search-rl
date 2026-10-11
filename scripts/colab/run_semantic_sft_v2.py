"""Execute the frozen corrected SFT bundle on the allocated A100."""
import hashlib
import json
from pathlib import Path
import runpy
import tarfile
import torch

archive=Path('/content/icips-corrected-sft-v2.tar.gz')
assert hashlib.sha256(archive.read_bytes()).hexdigest()=='5bee9eb485fd8e41f5172a65996098cf9b47ffeab31f2df43e1b0f44f7160461'
root=Path('/content/icips-sft')
if root.exists(): raise ValueError('Refusing to reuse training root')
assert 'A100' in torch.cuda.get_device_name()
assert torch.__version__=='2.11.0+cu130'
root.mkdir()
with tarfile.open(archive) as tar:
    members=tar.getmembers()
    assert {m.name for m in members}=={'train.jsonl','manifest.json','config.json','train_sft.py','request.json'}
    assert all(m.isfile() for m in members)
    tar.extractall(root,filter='data')
request_path=root/'request.json'
assert hashlib.sha256(request_path.read_bytes()).hexdigest()=='58e017b84b41dbf4b0fd4872547304c8152802614884ce74ea2a65ea928ce9b7'
request=json.loads(request_path.read_text())
for name,digest in request['files_sha256'].items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest
runpy.run_path(str(root/'train_sft.py'),run_name='__main__')
complete=json.loads((root/'result/complete.json').read_text())
assert complete['optimizer_steps']==request['expected_steps'] and complete['epoch']==3.0
print('CORRECTED_SFT_FINISHED',json.dumps(complete),flush=True)
