"""Run the two frozen later-round updates in fresh processes and archive each result.

Upload this file and the hash-bound launch/input artifacts before calling it via
Colab exec. The worker survives a client disconnect. Existing stages are never
reused: inspect their log and completion files instead of relaunching.
"""
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

base = Path('/content')
script = base/'launch_semantic_later_updates_v2.py'
launch_path = base/'semantic-later-updates-launch.json'
archive = base/'semantic-later-updates-input.tar.gz'
working = base/'icips-online-update'
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
read = lambda p: json.loads(p.read_text())


def worker(stage):
    launch = read(stage/'launch.json')
    index = launch['round_index']
    assert type(index) is int and 1 <= index < 32
    assert launch['role'] == 'corrected_later_update_pair_launch'
    for branch in ['rloo', 'success_nll']:
        retained = base/(f'semantic-online-round{index:03d}-'+branch)
        output_archive = base/(retained.name+'-result.tar.gz')
        if working.exists() or retained.exists() or output_archive.exists():
            raise ValueError('Existing update state; inspect rather than rerun')
        source = stage/branch
        assert digest(source/'request.json') == launch['request_sha256'][branch]
        request = read(source/'request.json')
        assert request['branch'] == branch and request['round_index'] == index
        assert request['protocol_sha256'] == launch['protocol_sha256']
        assert digest(stage/'wrapper.py') == launch['wrapper_sha256']
        shutil.copytree(source, working)
        print('CORRECTED_UPDATE_START', branch, flush=True)
        subprocess.run([sys.executable, str(stage/'wrapper.py')], check=True)
        result = working/'result'
        complete = read(result/'complete.json')
        assert complete['role'] == 'online_policy_round_complete'
        actual = {str(p.relative_to(result)) for p in result.rglob('*')
                  if p.is_file() and p != result/'complete.json'}
        assert actual == complete['files_sha256'].keys()
        for name, expected in complete['files_sha256'].items():
            path = Path(name)
            assert not path.is_absolute() and '..' not in path.parts
            assert digest(result/path) == expected
        report = read(result/'report.json')
        assert report['branch'] == branch and report['round_index'] == index
        assert report['request_sha256'] == launch['request_sha256'][branch]
        with tarfile.open(output_archive, 'x:gz') as tar:
            for path in sorted(result.rglob('*')):
                if path.is_file():
                    tar.add(path, arcname='result/'+str(path.relative_to(result)))
        working.rename(retained)
        receipt = dict(branch=branch, path=str(output_archive),
                       bytes=output_archive.stat().st_size,
                       sha256=digest(output_archive),
                       completion_sha256=digest(retained/'result/complete.json'))
        (stage/(branch+'-archive.json')).write_text(json.dumps(receipt, indent=2)+'\n')
        print('CORRECTED_UPDATE_ARCHIVE', json.dumps(receipt), flush=True)
    (stage/'complete.json').write_text(json.dumps(dict(
        role='corrected_later_update_pair_archived', round_index=index,
        archives={b:read(stage/(b+'-archive.json')) for b in ['rloo', 'success_nll']}), indent=2)+'\n')


def launch_worker():
    launch = read(launch_path)
    assert launch['role'] == 'corrected_later_update_pair_launch'
    index = launch['round_index']
    assert type(index) is int and 1 <= index < 32
    stage = base/f'icips-semantic-round{index:03d}-updates'
    assert digest(script) == launch['launcher_sha256']
    assert digest(archive) == launch['archive_sha256']
    if stage.exists() or working.exists():
        raise ValueError('Existing update stage; inspect rather than relaunch')
    with tarfile.open(archive) as tar:
        members = tar.getmembers()
        assert len(members) == len(launch['files_sha256'])
        assert {m.name for m in members} == launch['files_sha256'].keys()
        assert all(m.isfile() and not Path(m.name).is_absolute()
                   and '..' not in Path(m.name).parts for m in members)
        stage.mkdir()
        tar.extractall(stage, filter='data')
    for name, expected in launch['files_sha256'].items():
        assert digest(stage/name) == expected
    (stage/'launch.json').write_bytes(launch_path.read_bytes())
    with (stage/'worker.log').open('xb') as log:
        process = subprocess.Popen([sys.executable, str(script), '--worker', str(stage)],
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    print(json.dumps(dict(role='corrected_later_update_worker_launched', round_index=index,
                          pid=process.pid, log=str(stage/'worker.log'))), flush=True)


if __name__ == '__main__':
    worker(Path(sys.argv[2])) if len(sys.argv) == 3 and sys.argv[1] == '--worker' else launch_worker()
