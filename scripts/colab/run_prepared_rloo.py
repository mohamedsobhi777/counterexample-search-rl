"""Execute exactly the trainer source frozen in the prepared optimizer bundle."""
import hashlib
import json
from pathlib import Path

bundle = Path('/content/icips-rloo')
request = json.loads((bundle/'manifest.json').read_text())
source = (bundle/'trainer.py').read_bytes()
if request['role'] not in ('rloo_update_request', 'successful_trajectory_update_request') or hashlib.sha256(source).hexdigest() != request['trainer_sha256']:
    raise ValueError('Prepared trainer source changed')
exec(compile(source, str(bundle/'trainer.py'), 'exec'), globals())
