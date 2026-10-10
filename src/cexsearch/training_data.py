"""Training-only chat records, with explicit witness targets and provenance checks."""
import json
from .provenance import sha256_text


def counterexample_prompt(statement, source, variant='original'):
    if variant not in {'original', 'public_pass'}:
        raise ValueError('Unknown prompt variant')
    prefix = ('The candidate passed the supplied public examples during screening. '
              'Find a different valid input; do not copy a public example.\n\n'
              if variant == 'public_pass' else '')
    return prefix + (
        'Find one valid input that makes this C++ program produce a wrong answer for the stated problem. '
        'Return only a JSON object with exactly one key, "input", whose value is the complete stdin string. '
        'Respect all input constraints. Do not give the expected output or explanations.\n\nPROBLEM:\n'
        + statement + '\n\nCANDIDATE C++:\n' + source
    )


def make_example(record, problem, quarantined, prompt_variant='original'):
    if record['split'] != 'train' or problem['split'] != 'train':
        raise ValueError('Refusing held-out data')
    if record['id'] != problem['id']:
        raise ValueError('Problem identity mismatch')
    source_hash = sha256_text(record['source'])
    if source_hash != record['source_sha256']:
        raise ValueError('Candidate hash mismatch')
    if source_hash in quarantined or quarantined.intersection(record['reference_hashes']):
        raise ValueError('Quarantined source')
    if len(set(record['reference_hashes'])) < 2:
        raise ValueError('Two distinct references required')
    if record['validator_sha256'] != problem['validator_sha256']:
        raise ValueError('Validator provenance mismatch')
    if not record['input']:
        raise ValueError('Missing witness')
    prompt = counterexample_prompt(record['statement'], record['source'], prompt_variant)
    return {
        'id': record['id'], 'source_sha256': source_hash,
        'source_kind': record['source_kind'], 'split': 'train',
        'witness_sha256': sha256_text(record['input']),
        'messages': [{'role': 'user', 'content': prompt},
                     {'role': 'assistant', 'content': json.dumps({'input': record['input']}, ensure_ascii=False)}],
    }
