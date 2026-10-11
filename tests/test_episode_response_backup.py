import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

spec = importlib.util.spec_from_file_location('backup', Path(__file__).parents[1]/'scripts/backup_episode_responses.py')
backup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(backup)


def fixture(tmp_path):
    requests = [dict(id='problem', source_sha256='source', attempt=0,
                     request_sha256='request', split='validation')]
    raw = json.dumps(requests).encode()
    manifest = dict(role='validation_episode_round', requests_sha256=backup.sha(raw),
                    active=1, round_index=0, seed=42, adapter_sha256='adapter', generation_config={})
    manifest_raw = json.dumps(manifest).encode()
    requests_dir = tmp_path/'input'
    requests_dir.mkdir()
    (requests_dir/'requests.json').write_bytes(raw)
    (requests_dir/'manifest.json').write_bytes(manifest_raw)
    row = {k: requests[0][k] for k in ('id','source_sha256','attempt','request_sha256')}
    row['seed'] = (42 + int(backup.sha(b'problemsource')[:8],16)) % 2**32
    predictions = (json.dumps(row)+'\n').encode()
    metadata = dict(role='episode_round_inference', manifest_sha256=backup.sha(manifest_raw),
                    parameters={}, **{k:manifest[k] for k in ('requests_sha256','adapter_sha256','seed','round_index')})
    files = {'metadata.json':json.dumps(metadata).encode(), 'predictions.jsonl':predictions,
             'complete.json':json.dumps(dict(examples=1,predictions_sha256=backup.sha(predictions))).encode()}
    args = SimpleNamespace(session='icips-test', remote_output='/content/results', observations=2,
                           interval=5, requests_dir=requests_dir, output=tmp_path/'saved')
    return args, files, requests, manifest


def test_partial_tail_and_changed_saved_prefix(tmp_path):
    _, files, requests, manifest = fixture(tmp_path)
    raw = files['predictions.jsonl']
    saved, rows = backup.validated_prefix(raw+b'{"partial":', b'', requests, manifest)
    assert saved == raw and len(rows) == 1
    with pytest.raises(ValueError):
        backup.validated_prefix(b'', saved, requests, manifest)


def test_transport_failure_retries_only_reads_and_preserves_completion(tmp_path, monkeypatch):
    args, files, _, _ = fixture(tmp_path)
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        assert command[:2] == ['colab','download']
        if len(calls) == 3:  # Completion transport fails after the prefix is safely saved.
            return SimpleNamespace(returncode=1)
        Path(command[-1]).write_bytes(files[Path(command[-2]).name])
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(backup.subprocess, 'run', run)
    monkeypatch.setattr(backup.time, 'sleep', lambda _: None)
    backup.collect(args)
    snapshot = args.output/backup.sha(files['predictions.jsonl'])
    assert (snapshot/'predictions.jsonl').read_bytes() == files['predictions.jsonl']
    assert (snapshot/'complete.json').read_bytes() == files['complete.json']
    events = [json.loads(line) for line in (args.output/'observations.jsonl').read_text().splitlines()]
    assert [event['status'] for event in events] == ['observation_unavailable','complete_saved']


def test_wrong_metadata_stops_before_response_download(tmp_path, monkeypatch):
    args, files, _, _ = fixture(tmp_path)
    metadata = json.loads(files['metadata.json'])
    metadata['adapter_sha256'] = 'different-model'
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        Path(command[-1]).write_text(json.dumps(metadata))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(backup.subprocess, 'run', run)
    with pytest.raises(ValueError, match='integrity'):
        backup.collect(args)
    assert len(calls) == 1
    assert not list(args.output.glob('*/predictions.jsonl'))
