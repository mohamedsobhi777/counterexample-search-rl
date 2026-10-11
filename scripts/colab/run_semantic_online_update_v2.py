"""Enforce corrected reward provenance, then execute the unchanged online trainer."""
import hashlib
import json
import runpy
import sys
from pathlib import Path

root = Path('/content/icips-online-update')
read = lambda p: json.loads(p.read_text())
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
request = read(root/'request.json')
assert request['role'] == 'online_policy_update_request'
for name, expected in request['files_sha256'].items():
    assert Path(name).name == name and digest(root/name) == expected
required = {'semantic-protocol.json', 'semantic_online.py', 'source-export-manifest.json',
    'construction-manifest.json', 'protocol.json', 'reward-manifest.json', 'rollout-manifest.json', 'trainer.py'}
assert required <= request['files_sha256'].keys()
protocol = read(root/'protocol.json')
assert digest(root/'protocol.json') == request['protocol_sha256']
assert digest(root/'source-export-manifest.json') == protocol['training_export_manifest_sha256']
source = read(root/'source-export-manifest.json')
assert source['data_review_complete'] is True
construction_hash = digest(root/'construction-manifest.json')
assert construction_hash == source['original_export_manifest_sha256']
assert digest(root/'trainer.py') == protocol['implementation_sha256']['scripts/colab/train_online_round.py']
sys.path.insert(0, str(root))
from semantic_online import validate_semantic_reward_binding
validate_semantic_reward_binding(protocol, read(root/'semantic-protocol.json'),
    digest(root/'semantic-protocol.json'), read(root/'reward-manifest.json'),
    read(root/'rollout-manifest.json'), construction_hash)
runpy.run_path(str(root/'trainer.py'), run_name='__main__')
