"""Synthetic artifact checks; these fixtures are not Qwen training results."""
import json
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np
from safetensors.numpy import save_file
from test_online_trainer_preflight import bundle, digest, write, REPO


def checkpoint(tmp_path):
    root = bundle(tmp_path)
    request = json.loads((root/'request.json').read_text())
    parent = Path(request['adapter_path'])
    tensors = {f'base_model.model.fixture.{i}.lora_A.weight': np.zeros((1,),dtype=np.float32) for i in range(504)}
    save_file(tensors,str(parent/'adapter_model.safetensors'))
    parent_hash = digest(parent/'adapter_model.safetensors')
    signature = [dict(name=name.replace('.lora_A.weight','.lora_A.default.weight'),shape=[1],dtype='torch.float32') for name in tensors]
    for name in ['rollout-manifest.json','reward-manifest.json']:
        value=json.loads((root/name).read_text());value['config']['adapter_sha256']=parent_hash
        if name=='reward-manifest.json':value['rollout_manifest_sha256']=digest(root/'rollout-manifest.json')
        write(root/name,value)
    write(root/'reward-complete.json',dict(manifest_sha256=digest(root/'reward-manifest.json')))
    parent_optimizer=tmp_path/'parent-optimizer.pt';parent_optimizer.write_bytes(b'synthetic opaque optimizer')
    receipt=dict(role='online_adamw_state',branch='rloo',completed_round=0,total_steps=0,
        protocol_sha256=digest(root/'protocol.json'),adapter_sha256=parent_hash,
        optimizer_sha256=digest(parent_optimizer),parameter_signature=signature)
    write(root/'parent-receipt.json',receipt)
    request.update(parent_adapter_sha256=parent_hash,parent_total_steps=0,parent_optimizer_path=str(parent_optimizer))
    request['files_sha256']={p.name:digest(p) for p in root.iterdir() if p.name!='request.json'}
    write(root/'request.json',request)
    result=tmp_path/'result';result.mkdir();shutil.copytree(parent,result/'adapter');shutil.copyfile(parent_optimizer,result/'optimizer.pt')
    write(result/'optimizer-receipt.json',dict(receipt,completed_round=1))
    (result/'pre-update-log-probabilities.jsonl').write_text('')
    selection=dict(groups=1,group_categories={'all_one':1},eligible_sequences=4,successful_sequences=4,
        eligible_completion_tokens=4,successful_completion_tokens=4)
    stats=dict(optimizer_steps=0,sequence_denominator=4,forwarded_sequences=0,gradient_sequences=0,
        forward_input_tokens=0,forward_completion_tokens=0,gradient_completion_tokens=0,
        status='skipped_no_objective_signal',pre_update_surrogate_loss=None,gradient_norm_before_clipping=None)
    write(result/'report.json',dict(role='online_policy_round_result',branch='rloo',round_index=1,
        request_sha256=digest(root/'request.json'),protocol_sha256=digest(root/'protocol.json'),
        parent_adapter_sha256=parent_hash,sampling_adapter_sha256=parent_hash,
        reward_manifest_sha256=digest(root/'reward-manifest.json'),selection=selection,update=stats,
        total_optimizer_steps=0,adapter_parameter_delta_l2=0.,update_seconds=0.,peak_allocated_bytes=0))
    seal(result)
    return root,result,parent


def seal(result):
    write(result/'complete.json',dict(role='online_policy_round_complete',files_sha256={str(p.relative_to(result)):digest(p) for p in result.rglob('*') if p.is_file() and p.name!='complete.json'}))


def run(root,result,parent,tmp_path):
    return subprocess.run([sys.executable,str(REPO/'scripts/verify_online_round.py'),'--request',str(root),
        '--result',str(result),'--parent-adapter',str(parent),'--output',str(tmp_path/'verified.json')],cwd=REPO,capture_output=True,text=True)


def test_complete_skipped_artifact(tmp_path):
    outcome=run(*checkpoint(tmp_path),tmp_path)
    assert outcome.returncode==0,outcome.stderr
    report=json.loads((tmp_path/'verified.json').read_text())
    assert report['verification']['changed_adapter_tensors']==0


def test_tampered_download_rejected(tmp_path):
    root,result,parent=checkpoint(tmp_path)
    with (result/'adapter/adapter_model.safetensors').open('ab') as stream:stream.write(b'changed')
    outcome=run(root,result,parent,tmp_path)
    assert outcome.returncode!=0 and 'Downloaded checkpoint changed' in outcome.stderr
    assert not (tmp_path/'verified.json').exists()


def test_skipped_optimizer_change_rejected_even_after_resealing(tmp_path):
    root,result,parent=checkpoint(tmp_path)
    (result/'optimizer.pt').write_bytes(b'different synthetic opaque optimizer')
    receipt=json.loads((result/'optimizer-receipt.json').read_text());receipt['optimizer_sha256']=digest(result/'optimizer.pt')
    write(result/'optimizer-receipt.json',receipt);seal(result)
    outcome=run(root,result,parent,tmp_path)
    assert outcome.returncode!=0 and 'Skipped round changed optimizer bytes' in outcome.stderr
    assert not (tmp_path/'verified.json').exists()


def test_parameter_signature_change_rejected(tmp_path):
    root,result,parent=checkpoint(tmp_path)
    receipt=json.loads((result/'optimizer-receipt.json').read_text());receipt['parameter_signature'][0]['shape']=[2]
    write(result/'optimizer-receipt.json',receipt);seal(result)
    outcome=run(root,result,parent,tmp_path)
    assert outcome.returncode!=0 and 'Receipt parameter signature differs' in outcome.stderr
    assert not (tmp_path/'verified.json').exists()


def updated_checkpoint(tmp_path):
    from safetensors.numpy import load_file
    root,result,parent=checkpoint(tmp_path)
    request=json.loads((root/'request.json').read_text());request['branch']='success_nll'
    parent_receipt=json.loads((root/'parent-receipt.json').read_text());parent_receipt['branch']='success_nll'
    write(root/'parent-receipt.json',parent_receipt);request['files_sha256']['parent-receipt.json']=digest(root/'parent-receipt.json')
    write(root/'request.json',request)
    tensors=load_file(result/'adapter/adapter_model.safetensors')
    for value in tensors.values():value[:]=1e-6
    save_file(tensors,str(result/'adapter/adapter_model.safetensors'))
    (result/'optimizer.pt').write_bytes(b'updated synthetic opaque optimizer')
    receipt=json.loads((result/'optimizer-receipt.json').read_text())
    receipt.update(branch='success_nll',total_steps=1,adapter_sha256=digest(result/'adapter/adapter_model.safetensors'),optimizer_sha256=digest(result/'optimizer.pt'))
    write(result/'optimizer-receipt.json',receipt)
    report=json.loads((result/'report.json').read_text())
    report.update(branch='success_nll',request_sha256=digest(root/'request.json'),total_optimizer_steps=1,
        adapter_parameter_delta_l2=float(np.sqrt(sum(np.square(v.astype(np.float64)).sum() for v in tensors.values()))))
    report['update'].update(optimizer_steps=1,forwarded_sequences=4,gradient_sequences=4,forward_input_tokens=8,
        forward_completion_tokens=4,gradient_completion_tokens=4,status='updated',pre_update_surrogate_loss=.1,gradient_norm_before_clipping=1.)
    write(result/'report.json',report)
    rows=[dict(group_id='round-1-group',sample_index=i,reward=1,advantage=1.,token_log_probabilities=[-.1]) for i in range(4)]
    (result/'pre-update-log-probabilities.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    seal(result)
    return root,result,parent


def test_complete_updated_artifact(tmp_path):
    outcome=run(*updated_checkpoint(tmp_path),tmp_path)
    assert outcome.returncode==0,outcome.stderr
    report=json.loads((tmp_path/'verified.json').read_text())
    assert report['verification']['changed_adapter_tensors']==504


def test_incorrect_update_denominator_rejected(tmp_path):
    root,result,parent=updated_checkpoint(tmp_path)
    report=json.loads((result/'report.json').read_text());report['update']['sequence_denominator']=3
    write(result/'report.json',report);seal(result)
    outcome=run(root,result,parent,tmp_path)
    assert outcome.returncode!=0 and 'Objective accounting differs: sequence_denominator' in outcome.stderr
    assert not (tmp_path/'verified.json').exists()


def test_incorrect_reported_objective_rejected(tmp_path):
    root,result,parent=updated_checkpoint(tmp_path)
    report=json.loads((result/'report.json').read_text());report['update']['pre_update_surrogate_loss']=.2
    write(result/'report.json',report);seal(result)
    outcome=run(root,result,parent,tmp_path)
    assert outcome.returncode!=0 and 'Reported objective differs from saved token probabilities' in outcome.stderr
    assert not (tmp_path/'verified.json').exists()
