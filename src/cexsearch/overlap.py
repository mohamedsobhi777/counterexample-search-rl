"""Read-only exact-source protection against generated-code leakage."""
import json
from pathlib import Path
from .provenance import sha256_file, sha256_text


def heldout_source_hashes(manifest, pool=Path('data/pool')):
    hashes = set()
    for meta in manifest:
        if meta['split'] == 'train':
            continue
        path = pool / (meta['id'] + '.json')
        if sha256_file(path) != meta['record_sha256']:
            raise ValueError('Held-out source record changed')
        record = json.loads(path.read_text())
        if record['split'] != meta['split'] or record['id'] != meta['id']:
            raise ValueError('Held-out partition or identity mismatch')
        for field in ['correct_submissions', 'incorrect_submissions']:
            hashes.update(sha256_text(source['code']) for source in record[field])
    return hashes


def hash_set_digest(hashes):
    return sha256_text('\n'.join(sorted(hashes)))
