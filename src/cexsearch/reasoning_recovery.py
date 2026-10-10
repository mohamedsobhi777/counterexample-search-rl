"""Verify provenance and byte preservation for a resumed reasoning artifact."""
import json
from .provenance import sha256_file


def verify_recovery(root, metadata, rows, frozen_amendment, round_manifest_sha256):
    amendment = json.loads(frozen_amendment.read_text())
    if amendment['role'] != 'reasoning_recovery_amendment':
        raise ValueError('Wrong recovery amendment role')
    digest = sha256_file(frozen_amendment)
    if sha256_file(root/'recovery.json') != digest:
        raise ValueError('Recovery amendment differs from frozen local copy')
    if amendment['round_manifest_sha256'] != round_manifest_sha256:
        raise ValueError('Recovery targets a different episode')
    for name,key in [('recovery_runner.py','recovery_runner_sha256'),('prefix.jsonl','prefix_sha256'),
                     ('original_metadata.json','original_metadata_sha256'),('prefix-verification.json','prefix_verification_sha256')]:
        if sha256_file(root/name) != amendment[key]:
            raise ValueError('Recovery artifact changed: '+name)
    original = json.loads((root/'original_metadata.json').read_text())
    if any(metadata.get(k) != v for k,v in original.items()):
        raise ValueError('Runtime or protocol differs from original metadata')
    expected = dict(amendment_sha256=digest,executable_runner_sha256=amendment['recovery_runner_sha256'],
        prefix_examples=amendment['prefix_examples'],prefix_sha256=amendment['prefix_sha256'],
        original_metadata_sha256=amendment['original_metadata_sha256'],
        previous_session=amendment['previous_session'],replacement_session=amendment['replacement_session'],
        unrecovered_work_cost='unknown')
    if metadata.get('recovery') != expected:
        raise ValueError('Recovery execution identity differs')
    prefix_bytes = (root/'prefix.jsonl').read_bytes()
    prefix = [json.loads(line) for line in prefix_bytes.splitlines()]
    if not prefix_bytes.endswith(b'\n') or len(prefix) != amendment['prefix_examples']:
        raise ValueError('Invalid preserved prefix')
    if rows[:len(prefix)] != prefix or not (root/'predictions.jsonl').read_bytes().startswith(prefix_bytes):
        raise ValueError('Completed predictions were modified during recovery')
    verified = json.loads((root/'prefix-verification.json').read_text())
    if (verified['role'] != 'reasoning_prefix_verification' or verified['complete'] is not False
            or verified['examples'] != len(prefix) or verified['predictions_sha256'] != amendment['prefix_sha256']):
        raise ValueError('Prefix verification identity differs')
    return expected
