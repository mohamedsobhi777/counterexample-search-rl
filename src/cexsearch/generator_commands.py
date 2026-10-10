"""Parse only direct generator invocations; no shell is ever executed."""
import shlex


def parse_generator_command(line):
    lexer = shlex.shlex(line, posix=True, punctuation_chars=';&|<>')
    lexer.whitespace_split = True
    try:
        parts = list(lexer)
    except ValueError:
        return None, 'unsupported'
    if not parts:
        return None, 'empty'
    if parts[0] not in ['./gen', 'gen'] or any(set(p) <= set(';&|<>') for p in parts if p):
        return None, 'unsupported'
    return parts[1:], 'supported'
