"""Small hardware/runtime probe; does not load a model or research dataset."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import torch

output=Path('reports/local-cuda-runtime-check-v1.json')
if output.exists():raise ValueError('Refusing to overwrite the local runtime probe')
if torch.__version__!='2.11.0+cu130' or not torch.cuda.is_available():
    raise RuntimeError('Expected pinned CUDA-enabled Torch runtime')
if not torch.cuda.is_bf16_supported():raise RuntimeError('BF16 support required')
properties=torch.cuda.get_device_properties(0)
if properties.name!='NVIDIA GeForce RTX 4090 Laptop GPU':
    raise RuntimeError('Unexpected local GPU; do not use an unreviewed device')
a=torch.ones((128,128),dtype=torch.bfloat16,device='cuda')
b=a@a;torch.cuda.synchronize()
if not torch.isfinite(b).all() or not torch.equal(b,torch.full_like(b,128)):
    raise RuntimeError('Local BF16 matrix multiplication check failed')
report=dict(role='local_cuda_runtime_check',torch=torch.__version__,cuda_runtime=torch.version.cuda,
    gpu=properties.name,total_device_memory_bytes=properties.total_memory,compute_capability=list(torch.cuda.get_device_capability()),
    driver_version=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip(),
    bf16_supported=True,exact_small_bf16_matmul=True,
    packages={name:importlib.metadata.version(name) for name in ['torch','transformers','accelerate','peft','numpy','safetensors']},
    check_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    note='Environment readiness only. No model, benchmark, optimizer update or cross-hardware equivalence result.')
output.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report),flush=True)
