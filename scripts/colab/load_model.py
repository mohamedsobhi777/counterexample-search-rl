"""Prepare the pinned inference baseline in a persistent Colab kernel."""
import subprocess, sys, json
from pathlib import Path
subprocess.run([sys.executable,'-m','pip','install','--quiet','transformers==4.57.1','accelerate==1.10.1'],check=True)
import torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
MODEL='Qwen/Qwen3-4B'
REVISION='1cfa9a7208912126459214e8b04321603b3df60c'
tokenizer=AutoTokenizer.from_pretrained(MODEL,revision=REVISION)
model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REVISION,torch_dtype=torch.bfloat16,device_map='auto')
model.eval()
info={'model':MODEL,'revision':REVISION,'torch':torch.__version__,'transformers':transformers.__version__,
      'gpu':torch.cuda.get_device_name(),'gpu_memory_bytes':torch.cuda.get_device_properties(0).total_memory,
      'dtype':str(model.dtype)}
Path('/content/model-info.json').write_text(json.dumps(info,indent=2))
print(json.dumps(info),flush=True)
