import json
import pytest
from cexsearch.episodes import Episode
from cexsearch.episode_io import save_round, load_round


def test_round_trip_and_request_tampering(tmp_path):
    root = tmp_path/'round'
    e = Episode('p', 'hash', 'validation', 'prompt')
    save_round(root, [e], {'round_index': 0})
    loaded, metadata = load_round(root)
    assert loaded[0].request() == e.request() and metadata['active'] == 1
    (root/'requests.json').write_text(json.dumps([]))
    with pytest.raises(ValueError, match='hash'): load_round(root)


def test_existing_round_cannot_be_overwritten(tmp_path):
    with pytest.raises(FileExistsError): save_round(tmp_path, [], {})
