import pytest
from cexsearch.generator_commands import parse_generator_command


def test_comments_do_not_parse_apostrophes_as_quotes():
    assert parse_generator_command("# Small n's") == (None, 'empty')
    assert parse_generator_command("./gen 5 # n's value") == (['5'], 'supported')
    assert parse_generator_command('./gen "a#b"') == (['a#b'], 'supported')


@pytest.mark.parametrize('line', ['./gen "unterminated', './gen 1;other', './gen 1 | other', 'for i in 1 2'])
def test_shell_syntax_and_malformed_commands_excluded(line):
    assert parse_generator_command(line) == (None, 'unsupported')
