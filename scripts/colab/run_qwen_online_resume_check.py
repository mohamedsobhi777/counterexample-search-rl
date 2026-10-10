"""Run the staged isolated Qwen resume diagnostic on a fresh kernel or after completed inference."""
import gc
import hashlib
import json
from pathlib import Path
import torch

inference_root = Path('/content/icips-episodes')
if inference_root.exists():
    run = json.loads((inference_root/'run.json').read_text())
    if Path(run['output_name']).name != run['output_name']:
        raise ValueError('Unsafe inference result name')
    completed = inference_root/run['output_name']
    completion = json.loads((completed/'complete.json').read_text())
    if completion['examples'] != 112 or hashlib.sha256((completed/'predictions.jsonl').read_bytes()).hexdigest() != completion['predictions_sha256']:
        raise ValueError('Do not interrupt incomplete inference for the diagnostic')
elif torch.cuda.memory_allocated() != 0:
    raise ValueError('Expected a fresh kernel or a complete prior inference')
root = Path('/content/qwen-online-resume-check-v1')
manifest = json.loads((root/'manifest.json').read_text())
if manifest['role'] != 'qwen_online_resume_diagnostic_inputs':
    raise ValueError('Wrong diagnostic inputs')
for name, expected in manifest['files_sha256'].items():
    if Path(name).name != name or hashlib.sha256((root/name).read_bytes()).hexdigest() != expected:
        raise ValueError('Diagnostic input changed: '+name)
if (root/'result').exists():
    raise ValueError('Preserve existing diagnostic output; do not rerun in place')
for key in ['model','tokenizer','trainer','batch','ids','result']:
    globals().pop(key,None)
gc.collect();torch.cuda.empty_cache()
print('Starting isolated diagnostic on an available kernel. Allocated bytes:',torch.cuda.memory_allocated(),flush=True)
diagnostic_namespace = {'__name__':'__main__','__file__':str(root/'check_qwen_online_resume.py')}
try:
    exec(compile((root/'check_qwen_online_resume.py').read_bytes(),str(root/'check_qwen_online_resume.py'),'exec'),diagnostic_namespace)
finally:
    diagnostic_namespace.clear()
    gc.collect();torch.cuda.empty_cache()
