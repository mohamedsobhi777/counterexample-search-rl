import pytest
from cexsearch.response import parse_input


@pytest.mark.parametrize('response', ['```json\n{"input":"1"}\n```', '{"input":4}',
                                     '{"input":"1", "expected":"2"}', '[]'])
def test_extra_format_or_fields_rejected(response):
    text, status = parse_input(response)
    assert text is None and status != 'parsed'


def test_input_preserved_and_utf8_limit_enforced():
    assert parse_input('{"input":"1\\n"}') == ('1\n', 'parsed')
    assert parse_input('{"input":"é"}', max_bytes=1) == (None, 'input_size_limit')


def test_duplicate_keys_and_unpaired_surrogates_rejected():
    assert parse_input('{"input":"1","input":"2"}') == (None, 'invalid_json')
    assert parse_input('{"input":"\\ud800"}') == (None, 'invalid_encoding')
