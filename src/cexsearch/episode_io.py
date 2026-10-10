"""Content-addressed episode state and inference-only request artifacts."""
import json
from dataclasses import asdict
from .episodes import Episode
from .provenance import sha256_file, write_json


def save_round(destination, episodes, metadata):
    destination.mkdir(parents=True, exist_ok=False)
    write_json(destination/'states.json', [asdict(e) for e in episodes])
    write_json(destination/'requests.json', [r for e in episodes if (r := e.request()) is not None])
    write_json(destination/'manifest.json', dict(metadata,
        role='validation_episode_round', states_sha256=sha256_file(destination/'states.json'),
        requests_sha256=sha256_file(destination/'requests.json'), eligible=len(episodes),
        active=sum(not e.done for e in episodes)))


def load_round(root):
    meta = json.loads((root/'manifest.json').read_text())
    if meta['role'] != 'validation_episode_round': raise ValueError('Wrong episode artifact role')
    for name in ['states', 'requests']:
        if sha256_file(root/(name+'.json')) != meta[name+'_sha256']:
            raise ValueError('Episode artifact hash mismatch')
    episodes = [Episode(**r) for r in json.loads((root/'states.json').read_text())]
    if len({(e.problem_id, e.source_sha256) for e in episodes}) != len(episodes):
        raise ValueError('Duplicate episode source')
    if any(e.split != 'validation' for e in episodes): raise ValueError('Unexpected episode split')
    requests = [r for e in episodes if (r := e.request()) is not None]
    if requests != json.loads((root/'requests.json').read_text()):
        raise ValueError('Requests differ from episode state')
    if meta['eligible'] != len(episodes) or meta['active'] != len(requests):
        raise ValueError('Episode counts differ')
    return episodes, meta
