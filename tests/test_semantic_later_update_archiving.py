"""Exercise subprocess isolation, archival, and failure preservation without GPUs."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import tarfile

import pytest


def setup_worker(tmp_path, fail=False):
    path = Path('scripts/colab/launch_semantic_later_updates_v2.py')
    spec = importlib.util.spec_from_file_location('isolated_update_launcher', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.base = tmp_path
    module.stage = tmp_path/'stage'
    module.working = tmp_path/'working'
    module.stage.mkdir()
    launch = dict(role='corrected_later_update_pair_launch', round_index=1, protocol_sha256='frozen', request_sha256={})
    for branch in ['rloo', 'success_nll']:
        source = module.stage/branch
        source.mkdir()
        request = source/'request.json'
        request.write_text(json.dumps(dict(branch=branch, round_index=1,
                                          protocol_sha256='frozen')))
        launch['request_sha256'][branch] = module.digest(request)
    wrapper = module.stage/'wrapper.py'
    wrapper.write_text(f'''
import hashlib, json, os
from pathlib import Path
root = Path({str(module.working)!r})
request = json.loads((root/'request.json').read_text())
if {fail!r}:
    raise RuntimeError('injected update failure')
result = root/'result'
result.mkdir()
report = dict(branch=request['branch'], round_index=1, pid=os.getpid(),
    request_sha256=hashlib.sha256((root/'request.json').read_bytes()).hexdigest())
(result/'report.json').write_text(json.dumps(report))
(result/'complete.json').write_text(json.dumps(dict(role='online_policy_round_complete',
    files_sha256={{'report.json':hashlib.sha256((result/'report.json').read_bytes()).hexdigest()}})))
''')
    launch['wrapper_sha256'] = module.digest(wrapper)
    (module.stage/'launch.json').write_text(json.dumps(launch))
    return module


def test_each_branch_has_separate_process_and_verified_archive(tmp_path):
    module = setup_worker(tmp_path)
    module.worker(module.stage)
    complete = json.loads((module.stage/'complete.json').read_text())
    pids = []
    for branch in ['rloo', 'success_nll']:
        receipt = complete['archives'][branch]
        archive = Path(receipt['path'])
        assert module.digest(archive) == receipt['sha256']
        with tarfile.open(archive) as tar:
            report = json.load(tar.extractfile('result/report.json'))
        assert report['branch'] == branch
        pids.append(report['pid'])
    assert len(set(pids)) == 2
    assert not module.working.exists()
    original = {p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                for p in tmp_path.glob('*.tar.gz')}
    with pytest.raises(ValueError, match='Existing update state'):
        module.worker(module.stage)
    assert original == {p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in tmp_path.glob('*.tar.gz')}


def test_failed_update_preserved_without_starting_other_branch(tmp_path):
    module = setup_worker(tmp_path, fail=True)
    with pytest.raises(subprocess.CalledProcessError):
        module.worker(module.stage)
    assert module.working.exists()
    assert not list(tmp_path.glob('*.tar.gz'))
    assert not (module.stage/'complete.json').exists()
    with pytest.raises(ValueError, match='Existing update state'):
        module.worker(module.stage)


def test_modified_request_fails_before_subprocess(tmp_path):
    module = setup_worker(tmp_path)
    (module.stage/'rloo/request.json').write_text('{}')
    with pytest.raises(AssertionError):
        module.worker(module.stage)
    assert not module.working.exists()


@pytest.mark.parametrize('index', [0, 32])
def test_initial_or_post_endpoint_round_rejected(tmp_path, index):
    module = setup_worker(tmp_path)
    path = module.stage/'launch.json'
    launch = json.loads(path.read_text())
    launch['round_index'] = index
    path.write_text(json.dumps(launch))
    with pytest.raises(AssertionError):
        module.worker(module.stage)
    assert not module.working.exists()
