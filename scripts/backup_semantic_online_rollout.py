"""Read-only incremental backups of a corrected semantic online rollout."""
import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from cexsearch.provenance import sha256_file
from cexsearch.policy_rewards import validate_samples

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--session',required=True)
p.add_argument('--rollouts',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--observations',type=int,default=720)
a=p.parse_args()
manifest=json.loads((a.rollouts/'manifest.json').read_text())
requests=json.loads((a.rollouts/'requests.json').read_text())
if not a.session.startswith('icips-') or manifest['role']!='training_policy_rollout_export' or type(manifest['round_index']) is not int or a.observations<1:
    raise ValueError('Unexpected online rollout or observation count')
if sha256_file(a.rollouts/'requests.json')!=manifest['requests_sha256']:
    raise ValueError('Prepared requests changed')
protocol=Path('configs/online-rloo-semantic-v2.json')
if manifest['online_protocol_sha256']!=sha256_file(protocol):
    raise ValueError('Wrong corrected online protocol')
remote=f"/content/icips-rl/semantic-online-round{manifest['round_index']:03d}-result/"
a.output.mkdir(parents=True,exist_ok=False)
previous=b''
for index in range(a.observations):
    event=dict(observation=index,time_unix=time.time())
    try:
        with tempfile.TemporaryDirectory(dir=a.output) as temporary:
            temporary=Path(temporary)
            def download(name):
                result=subprocess.run(['colab','download','-s',a.session,remote+name,str(temporary/name)],capture_output=True,text=True,timeout=55)
                if result.returncode:raise RuntimeError('Remote file unavailable')
            download('samples.jsonl');download('metadata.json')
            raw=(temporary/'samples.jsonl').read_bytes()
            raw=raw[:raw.rfind(b'\n')+1]
            (temporary/'samples.jsonl').write_bytes(raw)
            if not raw.startswith(previous):
                raise ValueError('Incomplete line or modified saved prefix')
            rows=list(map(json.loads,raw.splitlines()));metadata=json.loads((temporary/'metadata.json').read_text())
            if (metadata['role']!='training_policy_rollout_samples' or metadata['manifest_sha256']!=sha256_file(a.rollouts/'manifest.json')
                or metadata['requests_sha256']!=manifest['requests_sha256'] or metadata['config']!=manifest['config']
                or metadata['use_model_defaults'] is not False or len(rows)>len(requests)):
                raise ValueError('Wrong policy or request set')
            for row,request in zip(rows,requests):
                if any(row[k]!=request[k] for k in ['id','source_sha256','split','group_id','sample_index','seed','request_sha256']):
                    raise ValueError('Saved trajectory/request identity mismatch')
            digest=hashlib.sha256(raw).hexdigest();target=a.output/digest
            if not target.exists():
                target.mkdir();shutil.copyfile(temporary/'samples.jsonl',target/'samples.jsonl');shutil.copyfile(temporary/'metadata.json',target/'metadata.json')
            previous=raw;event.update(status='saved',samples=len(rows),samples_sha256=digest)
            if len(rows)==len(requests):
                validate_samples(requests,rows,manifest['config'])
                download('complete.json');complete=json.loads((temporary/'complete.json').read_text())
                if complete!={'requests':len(requests),'groups':manifest['groups'],'samples_sha256':digest}:
                    raise ValueError('Sampling completion differs')
                shutil.copyfile(temporary/'complete.json',target/'complete.json');event['status']='complete_saved'
    except (RuntimeError,OSError,subprocess.TimeoutExpired) as error:
        event.update(status='observation_failed',error_type=type(error).__name__)
    with (a.output/'observations.jsonl').open('a') as stream:stream.write(json.dumps(event)+'\n')
    print(json.dumps(event),flush=True)
    if event['status']=='complete_saved':break
    if index+1<a.observations:time.sleep(30)
