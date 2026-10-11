"""Reassemble transport chunks without altering the verified SFT archive bytes."""
import hashlib
import json
from pathlib import Path

manifest = json.loads(Path('/content/semantic-initial-parts.json').read_text())
expected = 'e1f3c4fcbda7a36f85c063341dafd8e86e8a6860ae0c4ef554162f5943961420'
assert manifest['archive_sha256'] == expected and len(manifest['parts']) == 8
destination = Path('/content/semantic-initial-sft.tar.gz')
if destination.exists():
    if hashlib.sha256(destination.read_bytes()).hexdigest() == expected:
        print('CHECKPOINT_ALREADY_VERIFIED', expected, flush=True)
        raise SystemExit(0)
    failed = destination.with_name('semantic-initial-sft-failed-upload.tar.gz')
    assert not failed.exists()
    destination.rename(failed)
for index, part in enumerate(manifest['parts']):
    assert part['name'] == f'part-{index:03d}'
    data = Path('/content/semantic-initial-'+part['name']).read_bytes()
    assert len(data) == part['bytes'] and hashlib.sha256(data).hexdigest() == part['sha256']
with destination.open('xb') as stream:
    for part in manifest['parts']:
        stream.write(Path('/content/semantic-initial-'+part['name']).read_bytes())
assert hashlib.sha256(destination.read_bytes()).hexdigest() == expected
print('CHECKPOINT_ASSEMBLED_AND_VERIFIED', json.dumps(dict(bytes=destination.stat().st_size,
    sha256=expected, parts=8)), flush=True)
