"""Run the frozen Qwen resume diagnostic locally, recording the path-only adaptation."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

root=Path('outputs/local-qwen-resume-check-v1').resolve()
root.mkdir(parents=True,exist_ok=False)
original=Path('scripts/colab/check_qwen_online_resume.py')
source=original.read_text()
if hashlib.sha256(original.read_bytes()).hexdigest()!='b65c9617602a2f4c29ea5fae53887fe90068af947d31f83ab879a992e72a4341':
    raise ValueError('Frozen full-model diagnostic changed')
old="Path('/content/qwen-online-resume-check-v1')"
if source.count(old)!=1:raise ValueError('Unexpected diagnostic root declaration')
source=source.replace(old,f'Path({str(root)!r})')
(root/'check_qwen_online_resume.py').write_text(source)
for name in ['sequence_update.py','policy_gradient.py','optimizer_resume.py']:
    (root/name).write_bytes((Path('src/cexsearch')/name).read_bytes())
(root/'protocol.json').write_bytes(Path('configs/online-rloo-development-v1.json').read_bytes())
(root/'run.json').write_text(json.dumps(dict(adapter_path=str(Path('outputs/sft-human-repaired-v1/result/adapter').resolve())),indent=2)+'\n')
manifest=dict(role='local_qwen_resume_diagnostic_inputs',original_check_script_sha256=hashlib.sha256(original.read_bytes()).hexdigest(),
    adaptation='Only the absolute output/input root literal changes; numerical diagnostic is unchanged.',
    files_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir()})
(root/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
subprocess.run([sys.executable,str(root/'check_qwen_online_resume.py')],check=True)
