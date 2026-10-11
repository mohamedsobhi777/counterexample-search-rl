"""Verify a retained epoch checkpoint without claiming the final endpoint."""
import hashlib,json,math
from pathlib import Path
import torch
from safetensors.torch import load_file

torch.set_num_threads(2)
root=Path('outputs/sft-human-semantic-v2/epoch-001-backup')
state=json.loads((root/'trainer_state.json').read_text())
assert state['global_step']==110 and state['epoch']==1.0
assert [r['step'] for r in state['log_history'] if 'loss' in r]==list(range(1,111))
assert all(math.isfinite(r['loss']) for r in state['log_history'] if 'loss' in r)
tensors=load_file(root/'adapter_model.safetensors',device='cpu')
assert len(tensors)==504 and all(torch.isfinite(v).all() for v in tensors.values())
assert sum(bool(torch.any(v)) for k,v in tensors.items() if '.lora_B.' in k)==252
optimizer=torch.load(root/'optimizer.pt',map_location='cpu',weights_only=True)
assert len(optimizer['state'])==504
for value in optimizer['state'].values():
 assert int(value['step'])==110
 assert torch.isfinite(value['exp_avg']).all() and torch.isfinite(value['exp_avg_sq']).all()
 assert torch.all(value['exp_avg_sq']>=0)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
files={p.name:sha(p) for p in sorted(root.iterdir()) if p.is_file()}
expected={'adapter_model.safetensors','adapter_config.json','trainer_state.json','optimizer.pt','scheduler.pt','rng_state.pth','training_args.bin'}
assert set(files)==expected
report=dict(role='corrected_sft_epoch_backup_verified',step=110,epoch=1.0,finite_adapter_tensors=504,nonzero_lora_B_tensors=252,finite_optimizer_states=504,files_sha256=files,request_sha256=sha(Path('outputs/sft-human-semantic-v2/input/request.json')),verifier_sha256=sha(Path(__file__)),completion_verified=False,note='First-epoch recovery backup from the continuing run, not the selected three-epoch endpoint. RNG/scheduler/arguments are byte-preserved; actual resume equivalence has not been tested.')
path=Path('reports/sft-human-semantic-v2-epoch001-backup.json');assert not path.exists();path.write_text(json.dumps(report,indent=2)+'\n')
print('Epoch1 backup:504 finite adapter tensors and504 finite optimizer states at step110')
