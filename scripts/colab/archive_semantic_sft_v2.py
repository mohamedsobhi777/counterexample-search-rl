"""Archive the completed corrected SFT endpoint without intermediate checkpoints."""
from pathlib import Path
import hashlib,json,tarfile
root=Path('/content/icips-sft')
request=json.loads((root/'request.json').read_text())
complete=json.loads((root/'result/complete.json').read_text())
assert complete['optimizer_steps']==request['expected_steps']==330 and complete['epoch']==3.0
for name,key in [('adapter/adapter_model.safetensors','adapter_sha256'),('report.json','report_sha256'),('training-log.json','history_sha256')]:
 assert hashlib.sha256((root/'result'/name).read_bytes()).hexdigest()==complete[key]
archive=Path('/content/icips-corrected-sft-v2-result.tar.gz')
if archive.exists(): raise ValueError('Refusing to overwrite result archive')
with tarfile.open(archive,'w:gz') as tar:
 for path in sorted((root/'result').rglob('*')):
  if path.is_file() and 'checkpoints' not in path.relative_to(root/'result').parts:
   tar.add(path,arcname=str(path.relative_to(root)))
print(json.dumps(dict(path=str(archive),bytes=archive.stat().st_size,sha256=hashlib.sha256(archive.read_bytes()).hexdigest())),flush=True)
