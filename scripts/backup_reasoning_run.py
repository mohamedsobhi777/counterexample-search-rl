"""Read-only periodic Colab backups; never restart, stop, or modify remote jobs."""
import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--session',required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--observations',type=int,default=720)
a=p.parse_args()
if a.session!='icips-reasoning-recovery-v1' or a.observations<1:raise ValueError('Unexpected owned session or observation count')
a.output.mkdir(parents=True,exist_ok=False)
remote='/content/icips-reasoning/base-thinking-round-000/'
last_rows=[]
for index in range(a.observations):
    event=dict(observation=index,time_unix=time.time())
    try:
        with tempfile.TemporaryDirectory(dir=a.output) as tmp:
            tmp=Path(tmp)
            def download(name):
                result=subprocess.run(['colab','download','-s',a.session,remote+name,str(tmp/name)],
                    capture_output=True,text=True,timeout=55)
                if result.returncode:raise RuntimeError('Remote download unavailable: '+name)
            download('predictions.jsonl');download('metadata.json')
            raw=(tmp/'predictions.jsonl').read_bytes()
            rows=[json.loads(line) for line in raw.splitlines()]
            if not raw.endswith(b'\n') or rows[:len(last_rows)]!=last_rows:
                raise ValueError('Snapshot incomplete or not an unchanged extension')
            digest=hashlib.sha256(raw).hexdigest();target=a.output/digest
            if not target.exists():
                target.mkdir();shutil.copyfile(tmp/'predictions.jsonl',target/'predictions.jsonl')
                shutil.copyfile(tmp/'metadata.json',target/'metadata.json')
            last_rows=rows;event.update(status='saved',examples=len(rows),predictions_sha256=digest)
            if len(rows)==112:
                download('complete.json');complete=json.loads((tmp/'complete.json').read_text())
                if complete['examples']!=112 or complete['predictions_sha256']!=digest:
                    raise ValueError('Completion hash differs from snapshot; retry observation')
                shutil.copyfile(tmp/'complete.json',target/'complete.json')
                for name in ['recovery.json','recovery_runner.py','prefix.jsonl','original_metadata.json','prefix-verification.json']:
                    download(name);shutil.copyfile(tmp/name,target/name)
                event['status']='complete_saved'
    except (RuntimeError,ValueError,subprocess.TimeoutExpired,OSError) as error:
        # Do not print CLI stderr: it can include a signed proxy credential.
        event.update(status='observation_failed',error_type=type(error).__name__)
    with (a.output/'observations.jsonl').open('a') as stream:stream.write(json.dumps(event)+'\n')
    print(json.dumps(event),flush=True)
    if event['status']=='complete_saved':break
    if index+1<a.observations:time.sleep(60)
