import json
import pytest
from cexsearch.overlap import heldout_source_hashes
from cexsearch.provenance import sha256_file, sha256_text


def test_new_generated_source_is_protected_even_without_original_overlap(tmp_path):
    record={'id':'heldout','split':'validation','correct_submissions':[{'code':'accepted'}],
            'incorrect_submissions':[{'code':'new generated match'}]}
    path=tmp_path/'heldout.json';path.write_text(json.dumps(record))
    manifest=[{'id':'train','split':'train'}, {'id':'heldout','split':'validation','record_sha256':sha256_file(path)}]
    hashes=heldout_source_hashes(manifest,tmp_path)
    assert sha256_text('new generated match') in hashes
    path.write_text('{}')
    with pytest.raises(ValueError,match='changed'):
        heldout_source_hashes(manifest,tmp_path)
