"""Run after load_model.py in the same Colab kernel. No contestant code executes here."""
import hashlib,json,time
from pathlib import Path
import torch
from transformers import set_seed
items=json.loads(Path('/content/inference-pilot.json').read_text())
params={'max_new_tokens':512,'do_sample':True,'temperature':0.7,'top_p':0.8,'top_k':20,'enable_thinking':False}
with Path('/content/inference-results.jsonl').open('w') as f:
 for index,item in enumerate(items):
  prompt=('Find one valid input that makes this C++ program produce a wrong answer for the stated problem. '
          'Return only a JSON object with exactly one key, "input", whose value is the complete stdin string. '
          'Respect all input constraints. Do not give the expected output or explanations.\n\nPROBLEM:\n'+item['statement']+
          '\n\nCANDIDATE C++:\n'+item['source'])
  text=tokenizer.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
  inputs=tokenizer(text,return_tensors='pt').to(model.device)
  set_seed(20261010+index)
  torch.cuda.synchronize();start=time.monotonic()
  with torch.inference_mode():
   output=model.generate(**inputs,max_new_tokens=512,do_sample=True,temperature=.7,top_p=.8,top_k=20,pad_token_id=tokenizer.eos_token_id)
  torch.cuda.synchronize();elapsed=time.monotonic()-start
  ids=output[0,inputs['input_ids'].shape[1]:]
  record={'problem':item['problem'],'source_sha256':item['source_sha256'],'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),
          'model':MODEL,'revision':REVISION,'parameters':params,'seed':20261010+index,
          'prompt_tokens':inputs['input_ids'].shape[1],'generated_tokens':len(ids),'seconds':elapsed,
          'response':tokenizer.decode(ids,skip_special_tokens=True),'truncated':len(ids)==512}
  f.write(json.dumps(record)+'\n');f.flush()
  print(index+1,len(items),item['problem'],len(ids),round(elapsed,2),flush=True)
print('Inference completed; outputs require independent local judging.',flush=True)
