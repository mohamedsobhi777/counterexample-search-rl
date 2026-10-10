"""Opt-in statement repairs; original records and old prompts stay immutable."""
from .provenance import sha256_text


def repair_statement(problem_id, statement, document=None):
    if document is None:
        return statement
    if document.get('role') != 'statement_repairs':
        raise ValueError('Wrong statement-repair document type')
    patch = document['patches'].get(problem_id)
    if patch is None:
        return statement
    if sha256_text(statement) != patch['original_sha256']:
        raise ValueError('Original statement hash changed')
    parts = statement.split('<image>'); replacements = patch['replacements']
    if len(parts)-1 != len(replacements) or not replacements or not all(isinstance(v, str) and v for v in replacements):
        raise ValueError('Statement placeholder count or replacements invalid')
    result = parts[0]+''.join(value+parts[i+1] for i, value in enumerate(replacements))
    if sha256_text(result) != patch['repaired_sha256']:
        raise ValueError('Repaired statement hash mismatch')
    return result
