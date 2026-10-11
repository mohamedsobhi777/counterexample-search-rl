"""Deserialize and validate every saved AdamW moment against the actual adapter."""
import argparse
import json
from pathlib import Path
import torch
from safetensors.torch import load_file
from cexsearch.optimizer_resume import restore_adamw
from cexsearch.provenance import sha256_file, write_json

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--request',type=Path,required=True)
p.add_argument('--result',type=Path,required=True)
p.add_argument('--verification',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
if a.output.exists():raise ValueError('Refusing to overwrite optimizer verification')
read=lambda path:json.loads(path.read_text())
verified=read(a.verification);report=read(a.result/'report.json');receipt=read(a.result/'optimizer-receipt.json')
complete=read(a.result/'complete.json');request=read(a.request/'request.json');protocol=read(a.request/'protocol.json')
if (verified['role']!='verified_online_policy_round' or verified['report']!=report
    or verified['optimizer_receipt']!=receipt or verified['completion']!=complete
    or verified['verification']['verification_script_sha256']!=sha256_file(Path('scripts/verify_online_round.py'))):
    raise ValueError('Wrong independently verified checkpoint')
if report['request_sha256']!=sha256_file(a.request/'request.json') or report['protocol_sha256']!=sha256_file(a.request/'protocol.json'):
    raise ValueError('Optimizer request identity changed')
for name,expected in complete['files_sha256'].items():
    path=Path(name)
    if path.is_absolute() or '..' in path.parts or sha256_file(a.result/path)!=expected:
        raise ValueError('Verified result changed: '+name)
if sha256_file(a.result/'adapter/adapter_model.safetensors')!=receipt['adapter_sha256']:
    raise ValueError('Adapter receipt hash changed')
torch.set_num_threads(1)
weights=load_file(a.result/'adapter/adapter_model.safetensors',device='cpu')
pairs=[];seen=set()
for parameter in receipt['parameter_signature']:
    name=parameter['name'];key=name.replace('.lora_A.default.weight','.lora_A.weight').replace('.lora_B.default.weight','.lora_B.weight')
    if key not in weights or key in seen:raise ValueError('Ordered optimizer parameter mapping differs')
    seen.add(key)
    tensor=weights[key]
    if not torch.isfinite(tensor).all():raise ValueError('Nonfinite bound adapter parameter')
    pairs.append((name,torch.nn.Parameter(tensor,requires_grad=True)))
if seen!=weights.keys() or len(pairs)!=504:raise ValueError('Incomplete actual adapter coverage')
opt=protocol['optimizer']
optimizer=torch.optim.AdamW([value for _,value in pairs],lr=opt['learning_rate'],betas=tuple(opt['betas']),eps=opt['epsilon'],weight_decay=opt['weight_decay'])
restored=restore_adamw(optimizer,pairs,a.result/'optimizer.pt',receipt,branch=request['branch'],
    completed_round=request['round_index'],total_steps=report['total_optimizer_steps'],
    protocol_sha256=sha256_file(a.request/'protocol.json'),adapter_sha256=receipt['adapter_sha256'])
write_json(a.output,dict(role='verified_online_optimizer_payload',branch=request['branch'],round_index=request['round_index'],
    torch=torch.__version__,device='cpu',restoration=restored,adapter_sha256=receipt['adapter_sha256'],
    optimizer_sha256=receipt['optimizer_sha256'],result_verification_sha256=sha256_file(a.verification),
    scalar_trainable_parameters=sum(value.numel() for _,value in pairs),
    checks=dict(ordered_mapping_matches_actual_adapter=True,complete_moment_coverage=True,
        finite_correct_shape_dtype_moments=True,nonnegative_second_moments=True,exact_adamw_step_counters=True),
    verifier_sha256=sha256_file(Path(__file__)),restore_helper_sha256=sha256_file(Path('src/cexsearch/optimizer_resume.py')),
    note='CPU deserialization of every saved moment using actual adapter tensors. No optimizer step is performed, and this is not a model efficacy result.'))
print(dict(branch=request['branch'],round_index=request['round_index'],restored=restored),flush=True)
