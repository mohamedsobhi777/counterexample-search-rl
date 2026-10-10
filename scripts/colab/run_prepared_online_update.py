"""Execute the exact trainer bytes bound by a prepared online update request."""
import hashlib
import json
from pathlib import Path

root = Path('/content/icips-online-update')
request = json.loads((root/'request.json').read_text())
if request['role'] != 'online_policy_update_request':
    raise ValueError('Wrong online update request')
trainer = root/'trainer.py'
if hashlib.sha256(trainer.read_bytes()).hexdigest() != request['files_sha256']['trainer.py']:
    raise ValueError('Frozen trainer changed')
exec(compile(trainer.read_bytes(), str(trainer), 'exec'), globals())
