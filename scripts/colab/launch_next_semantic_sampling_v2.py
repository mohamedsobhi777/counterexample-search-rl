"""Start a hash-bound later-round sampler without a long-lived client socket."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

base = Path('/content')
launch = json.loads((base/'semantic-online-next-sampling-launch.json').read_text())
assert launch['role'] == 'corrected_next_online_sampling_launch'
index = launch['round_index']
assert type(index) is int and 1 <= index < 32
runner = base/'run_next_semantic_online_sampling_v2.py'
assert hashlib.sha256(runner.read_bytes()).hexdigest() == launch['runner_sha256']
archive = base/'semantic-online-next-sampling-input.tar.gz'
assert hashlib.sha256(archive.read_bytes()).hexdigest() == launch['archive_sha256']
log_path = base/f'semantic-online-round{index:03d}-sampling.log'
with log_path.open('xb') as log:
    process = subprocess.Popen([sys.executable, str(runner)], stdout=log,
                               stderr=subprocess.STDOUT, start_new_session=True)
print(json.dumps(dict(role='corrected_next_sampling_worker_launched',
                     round_index=index, pid=process.pid, log=str(log_path))), flush=True)
