"""CPU optimizer-payload integration tests with tiny synthetic adapters."""
import json
import subprocess
import sys
import pytest
torch = pytest.importorskip("torch")
from safetensors.torch import load_file
from test_online_round_verifier import checkpoint,updated_checkpoint,run,seal
from test_online_trainer_preflight import REPO,digest,write


def payload_fixture(tmp_path,steps):
    root,result,parent=(updated_checkpoint if steps else checkpoint)(tmp_path)
    receipt=json.loads((result/'optimizer-receipt.json').read_text())
    weights=load_file(parent/'adapter_model.safetensors')
    pairs=[torch.nn.Parameter(weights[r['name'].replace('.lora_A.default.weight','.lora_A.weight')].clone()) for r in receipt['parameter_signature']]
    optimizer=torch.optim.AdamW(pairs,lr=1e-6,betas=(.9,.999),eps=1e-8,weight_decay=0.)
    if steps:
        for parameter in pairs:parameter.grad=-torch.ones_like(parameter)
        optimizer.step()
    torch.save(optimizer.state_dict(),result/'optimizer.pt')
    receipt['optimizer_sha256']=digest(result/'optimizer.pt');write(result/'optimizer-receipt.json',receipt)
    if not steps:
        parent_receipt=json.loads((root/'parent-receipt.json').read_text());parent_receipt['optimizer_sha256']=receipt['optimizer_sha256'];write(root/'parent-receipt.json',parent_receipt)
        request=json.loads((root/'request.json').read_text());request['files_sha256']['parent-receipt.json']=digest(root/'parent-receipt.json');write(root/'request.json',request)
        report=json.loads((result/'report.json').read_text());report['request_sha256']=digest(root/'request.json');write(result/'report.json',report)
    seal(result)
    checked=run(root,result,parent,tmp_path)
    assert checked.returncode==0,checked.stderr
    return root,result,parent


def verify(root,result,tmp_path):
    return subprocess.run([sys.executable,str(REPO/'scripts/verify_online_optimizer.py'),'--request',str(root),
        '--result',str(result),'--verification',str(tmp_path/'verified.json'),'--output',str(tmp_path/'optimizer-verified.json')],cwd=REPO,capture_output=True,text=True)


def test_empty_optimizer_payload(tmp_path):
    root,result,_=payload_fixture(tmp_path,0)
    checked=verify(root,result,tmp_path)
    assert checked.returncode==0,checked.stderr
    assert json.loads((tmp_path/'optimizer-verified.json').read_text())['restoration']['total_steps']==0


def test_stepped_optimizer_payload(tmp_path):
    root,result,_=payload_fixture(tmp_path,1)
    checked=verify(root,result,tmp_path)
    assert checked.returncode==0,checked.stderr
    assert json.loads((tmp_path/'optimizer-verified.json').read_text())['restoration']['total_steps']==1


def test_resealed_incorrect_step_counter_rejected(tmp_path):
    root,result,parent=payload_fixture(tmp_path,1)
    state=torch.load(result/'optimizer.pt',weights_only=True)
    next(iter(state['state'].values()))['step'].fill_(2)
    torch.save(state,result/'optimizer.pt')
    receipt=json.loads((result/'optimizer-receipt.json').read_text());receipt['optimizer_sha256']=digest(result/'optimizer.pt');write(result/'optimizer-receipt.json',receipt);seal(result)
    (tmp_path/'verified.json').unlink()
    checked=run(root,result,parent,tmp_path);assert checked.returncode==0,checked.stderr
    checked=verify(root,result,tmp_path)
    assert checked.returncode!=0 and 'Optimizer step counter differs' in checked.stderr
    assert not (tmp_path/'optimizer-verified.json').exists()
