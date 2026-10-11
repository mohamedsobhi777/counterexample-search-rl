"""Restore exact parent archives using temporary, artifact-scoped download URLs.

The private URL payload is deliberately excluded from research artifacts and is
removed after use. Only hashes, sizes, roles and exception classes are printed.
This script performs file transport and verification, never model execution.
"""
import hashlib
import json
import tarfile
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

base = Path('/content')
payload_path = base/'private-semantic-recovery-urls.json'
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()

try:
    payload_path.chmod(0o600)
    payload = json.loads(payload_path.read_text())
    assert payload['role'] == 'corrected_online_parent_transport'
    assert set(payload['parents']) == {'rloo', 'success_nll'}
    receipts = {}
    for branch, parent in payload['parents'].items():
        assert urlsplit(parent['url']).scheme == 'https'
        assert urlsplit(parent['url']).hostname == 'storage.googleapis.com'
        archive = base/f'semantic-recovery-{branch}.tar.gz'
        if not archive.exists():
            partial = archive.with_suffix('.partial')
            with urlopen(parent['url'], timeout=60) as response, partial.open('wb') as stream:
                while chunk := response.read(4*1024*1024):
                    stream.write(chunk)
            assert partial.stat().st_size == parent['bytes'] and digest(partial) == parent['sha256']
            partial.rename(archive)
        assert archive.stat().st_size == parent['bytes'] and digest(archive) == parent['sha256']
        index = payload['parent_round_index']
        assert type(index) is int and 0 <= index < 31
        destination = base/f'semantic-online-round{index:03d}-{branch}'
        if not destination.exists():
            with tarfile.open(archive) as tar:
                members = tar.getmembers()
                assert all(m.isfile() and not Path(m.name).is_absolute()
                           and '..' not in Path(m.name).parts and Path(m.name).parts[0] == 'result'
                           for m in members)
                destination.mkdir()
                tar.extractall(destination, filter='data')
        result = destination/'result'
        assert digest(result/'complete.json') == parent['completion_sha256']
        complete = json.loads((result/'complete.json').read_text())
        actual = {str(p.relative_to(result)) for p in result.rglob('*')
                  if p.is_file() and p != result/'complete.json'}
        assert actual == complete['files_sha256'].keys()
        for name, expected in complete['files_sha256'].items():
            path = Path(name)
            assert not path.is_absolute() and '..' not in path.parts
            assert digest(result/path) == expected
        optimizer = json.loads((result/'optimizer-receipt.json').read_text())
        assert optimizer['branch'] == branch and optimizer['completed_round'] == index
        assert optimizer['adapter_sha256'] == parent['adapter_sha256']
        assert optimizer['optimizer_sha256'] == parent['optimizer_sha256']
        receipts[branch] = {k:v for k,v in parent.items() if k != 'url'}
        receipts[branch]['all_completion_files_verified'] = True
        print('CORRECTED_PARENT_RESTORED', branch, parent['sha256'], flush=True)
    report = dict(role='corrected_online_parent_archives_restored',
                  parent_round_index=payload['parent_round_index'], parents=receipts)
    (base/'semantic-online-parents-restored-v2.json').write_text(json.dumps(report, indent=2)+'\n')
except Exception as error:
    print(json.dumps(dict(role='parent_restore_failed', error_type=type(error).__name__)), flush=True)
    raise SystemExit(1)
finally:
    payload_path.unlink(missing_ok=True)
