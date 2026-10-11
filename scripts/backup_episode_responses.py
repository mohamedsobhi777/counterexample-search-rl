"""Read-only Colab response backups; transport failures never restart GPU work."""
import argparse
import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def validated_prefix(raw, previous, requests, manifest):
    # A download can race the writer. Retain only complete JSONL lines.
    raw = raw[:raw.rfind(b'\n') + 1]
    if not raw.startswith(previous):
        raise ValueError('Saved response prefix changed or shrank')
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) > len(requests):
        raise ValueError('Too many responses')
    for row, request in zip(rows, requests):
        for key in ('id', 'source_sha256', 'attempt', 'request_sha256'):
            if row[key] != request[key]:
                raise ValueError('Response/request identity mismatch')
        identity = request['id'] + request['source_sha256']
        seed = (manifest['seed'] + int(sha(identity.encode())[:8], 16)
                + request['attempt'] * 1_000_003) % 2**32
        if row['seed'] != seed:
            raise ValueError('Response seed mismatch')
    return raw, rows


def collect(args):
    if not args.session.startswith('icips-'):
        raise ValueError('Expected an owned ICIPS session')
    remote = Path(args.remote_output)
    if not remote.is_relative_to('/content') or '..' in remote.parts:
        raise ValueError('Expected an absolute /content output directory')
    if args.observations < 1 or not 5 <= args.interval <= 60:
        raise ValueError('Invalid observation limits')
    manifest_raw = (args.requests_dir/'manifest.json').read_bytes()
    requests_raw = (args.requests_dir/'requests.json').read_bytes()
    manifest = json.loads(manifest_raw)
    requests = json.loads(requests_raw)
    assert manifest['role'] == 'validation_episode_round'
    assert sha(requests_raw) == manifest['requests_sha256']
    assert len(requests) == manifest['active']
    assert all(r['split'] == 'validation' and r['attempt'] == manifest['round_index'] for r in requests)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'manifest.json').write_bytes(manifest_raw)
    (args.output/'requests.json').write_bytes(requests_raw)
    previous = b''
    metadata_raw = None
    for index in range(args.observations):
        event = dict(observation=index, time_unix=time.time())
        integrity_error = None
        try:
            with tempfile.TemporaryDirectory(dir=args.output) as temporary:
                temporary = Path(temporary)

                def download(name):
                    destination = temporary/name
                    result = subprocess.run(['colab', 'download', '-s', args.session,
                        str(remote/name), str(destination)], capture_output=True, timeout=55)
                    if result.returncode:
                        raise OSError('Remote file unavailable')
                    return destination.read_bytes()

                if metadata_raw is None:
                    candidate = download('metadata.json')
                    metadata = json.loads(candidate)
                    assert metadata['role'] == 'episode_round_inference'
                    assert metadata['manifest_sha256'] == sha(manifest_raw)
                    for key in ('requests_sha256', 'adapter_sha256', 'seed', 'round_index'):
                        assert metadata[key] == manifest[key]
                    assert metadata['parameters'] == manifest['generation_config']
                    metadata_raw = candidate
                    (args.output/'metadata.json').write_bytes(candidate)
                raw, rows = validated_prefix(download('predictions.jsonl'), previous, requests, manifest)
                digest = sha(raw)
                snapshot = args.output/digest
                if not snapshot.exists():
                    snapshot.mkdir()
                    (snapshot/'predictions.jsonl').write_bytes(raw)
                    (snapshot/'metadata.json').write_bytes(metadata_raw)
                previous = raw
                event.update(status='prefix_saved', examples=len(rows), predictions_sha256=digest)
                if len(rows) == len(requests):
                    complete_raw = download('complete.json')
                    complete = json.loads(complete_raw)
                    assert complete['examples'] == len(requests)
                    assert complete['predictions_sha256'] == digest
                    assert download('metadata.json') == metadata_raw
                    (snapshot/'complete.json').write_bytes(complete_raw)
                    event['status'] = 'complete_saved'
        except (OSError, subprocess.TimeoutExpired) as error:
            event.update(status='observation_unavailable', error_type=type(error).__name__)
        except (AssertionError, ValueError, KeyError, TypeError) as error:
            event.update(status='integrity_failure', error_type=type(error).__name__)
            integrity_error = error
        # Raw CLI errors may contain transient proxy credentials. Never log them.
        with (args.output/'observations.jsonl').open('a') as stream:
            stream.write(json.dumps(event)+'\n')
        print(json.dumps(event), flush=True)
        if integrity_error is not None:
            raise ValueError('Backup integrity check failed; inspect preserved evidence') from None
        if event['status'] == 'complete_saved':
            return
        if index + 1 < args.observations:
            time.sleep(args.interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', required=True)
    parser.add_argument('--requests-dir', type=Path, required=True)
    parser.add_argument('--remote-output', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--observations', type=int, default=720)
    parser.add_argument('--interval', type=int, default=30)
    collect(parser.parse_args())


if __name__ == '__main__':
    main()
