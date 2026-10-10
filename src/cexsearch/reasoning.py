"""Token-level final-answer boundary; never mine reasoning text for test inputs."""


def final_answer_tokens(generated_ids, end_think_id):
    if type(end_think_id) is not int or end_think_id < 0:
        raise ValueError('A tokenizer-verified end-of-thinking token is required')
    if not isinstance(generated_ids, list) or any(type(t) is not int or t < 0 for t in generated_ids):
        raise ValueError('Generated IDs must be nonnegative integer tokens')
    positions = [i for i, token in enumerate(generated_ids) if token == end_think_id]
    boundary = positions[-1] + 1 if positions else None
    return {
        'answer_ids': generated_ids[boundary:] if boundary is not None else [],
        'answer_start': boundary,
        'boundary_count': len(positions),
        'reasoning_tokens_including_boundary': boundary if boundary is not None else len(generated_ids),
        'answer_tokens': len(generated_ids)-boundary if boundary is not None else 0,
        'generated_tokens': len(generated_ids),
    }
