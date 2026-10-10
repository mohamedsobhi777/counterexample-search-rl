"""Execute only the sampler and user-only inputs in a prepared online bundle."""
import hashlib
import json
from pathlib import Path

root = Path('/content/icips-rl')
request = json.loads((root/'request.json').read_text())
if request['role'] != 'online_policy_sampling_request':
    raise ValueError('Wrong online sampling request')
for name,expected in request['files_sha256'].items():
    if Path(name).name != name or hashlib.sha256((root/name).read_bytes()).hexdigest() != expected:
        raise ValueError('Frozen sampling input changed: '+name)
if not {'sampler.py','manifest.json','requests.json','run.json'} <= request['files_sha256'].keys():
    raise ValueError('Missing required sampler input hashes')
manifest = json.loads((root/'manifest.json').read_text())
if manifest['round_index'] != request['round_index'] or manifest['online_protocol_sha256'] != request['protocol_sha256']:
    raise ValueError('Wrong scheduled training round')
exec(compile((root/'sampler.py').read_bytes(),str(root/'sampler.py'),'exec'),globals())
