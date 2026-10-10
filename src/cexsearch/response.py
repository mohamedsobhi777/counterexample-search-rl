"""Strict model-response parsing shared by evaluation and future feedback loops."""
import json


def parse_input(response, max_bytes=8192):
    def unique_object(pairs):
        if len({key for key, _ in pairs}) != len(pairs):
            raise ValueError('Duplicate JSON keys')
        return dict(pairs)
    try:
        value = json.loads(response, object_pairs_hook=unique_object)
    except (ValueError, TypeError):
        return None, 'invalid_json'
    if not isinstance(value, dict) or set(value) != {'input'} or not isinstance(value['input'], str):
        return None, 'invalid_schema'
    text = value['input']
    try:
        size = len(text.encode())
    except UnicodeEncodeError:
        return None, 'invalid_encoding'
    if not text or size > max_bytes:
        return None, 'input_size_limit'
    return text, 'parsed'
