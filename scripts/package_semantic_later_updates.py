"""Archive two already-validated later-round update requests for detached execution."""
import argparse
import json
import shutil
import tarfile
from pathlib import Path
from cexsearch.provenance import sha256_file, write_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--round-root', type=Path, required=True)
a = p.parse_args()
read = lambda p: json.loads(p.read_text())
protocol_path = Path('configs/online-rloo-semantic-v2.json')
protocol = read(protocol_path)
requests = {b:read(a.round_root/(b+'-update-input')/'request.json')
            for b in ['rloo', 'success_nll']}
index = requests['rloo']['round_index']
assert type(index) is int and 1 <= index < protocol['rounds']
for branch, request in requests.items():
    source = a.round_root/(branch+'-update-input')
    assert request['role'] == 'online_policy_update_request'
    assert request['branch'] == branch and request['round_index'] == index
    assert request['protocol_sha256'] == sha256_file(protocol_path)
    assert request['parent_optimizer_path'] is not None
    for name, expected in request['files_sha256'].items():
        assert Path(name).name == name and sha256_file(source/name) == expected
    parent = read(source/'parent-receipt.json')
    assert parent['branch'] == branch and parent['completed_round'] == index-1
    assert parent['adapter_sha256'] == request['parent_adapter_sha256']
    assert parent['total_steps'] == request['parent_total_steps']
for name in ['protocol.json', 'schedule-manifest.json', 'rollout-manifest.json',
             'requests.json', 'reward-manifest.json', 'reward-complete.json',
             'rewards.jsonl', 'groups.json', 'trainer.py', 'semantic-protocol.json']:
    assert requests['rloo']['files_sha256'][name] == requests['success_nll']['files_sha256'][name]
assert requests['rloo']['selection'] == requests['success_nll']['selection']
stage = a.round_root/'paired-update-input'
archive = a.round_root/'paired-update-input.tar.gz'
launch_path = a.round_root/'paired-update-launch.json'
if stage.exists() or archive.exists() or launch_path.exists():
    raise ValueError('Refusing to overwrite paired update artifacts')
wrapper = Path('scripts/colab/run_semantic_online_update_v2.py')
launcher = Path('scripts/colab/launch_semantic_later_updates_v2.py')
stage.mkdir()
for branch in requests:
    shutil.copytree(a.round_root/(branch+'-update-input'), stage/branch)
shutil.copyfile(wrapper, stage/'wrapper.py')
with tarfile.open(archive, 'x:gz') as tar:
    for path in sorted(stage.rglob('*')):
        if path.is_file():
            tar.add(path, arcname=str(path.relative_to(stage)))
launch = dict(role='corrected_later_update_pair_launch', round_index=index,
    protocol_sha256=sha256_file(protocol_path), archive_sha256=sha256_file(archive),
    launcher_sha256=sha256_file(launcher), wrapper_sha256=sha256_file(wrapper),
    packager_sha256=sha256_file(Path(__file__)),
    request_sha256={b:sha256_file(stage/b/'request.json') for b in requests},
    files_sha256={str(path.relative_to(stage)):sha256_file(path)
                  for path in sorted(stage.rglob('*')) if path.is_file()})
write_json(launch_path, launch)
print(dict(round_index=index, archive_bytes=archive.stat().st_size,
           archive_sha256=launch['archive_sha256']))
