"""Sequence-level leave-one-out policy-gradient arithmetic."""
import math


def leave_one_out_advantages(rewards):
    if len(rewards) < 2 or any(type(r) not in (int, float) or r not in (0, 1) for r in rewards):
        raise ValueError('At least two binary rewards required')
    total = sum(rewards)
    return [r-(total-r)/(len(rewards)-1) for r in rewards]


def sequence_policy_loss(log_probability_sum, advantage, eligible_sequences):
    if not math.isfinite(advantage) or type(eligible_sequences) is not int or eligible_sequences <= 0:
        raise ValueError('Finite advantage and positive sequence denominator required')
    return -log_probability_sum * (advantage/eligible_sequences)


def completion_log_probabilities(logits, completion_ids):
    """Model must return its last C+1 logits for C completion tokens (batch one)."""
    import torch.nn.functional as functional
    if completion_ids.ndim != 1 or not len(completion_ids): raise ValueError('Nonempty completion vector required')
    if logits.ndim != 3 or logits.shape[:2] != (1, len(completion_ids)+1):
        raise ValueError('Expected exactly C+1 causal prediction positions')
    return functional.log_softmax(logits[0, :-1].float(), dim=-1).gather(
        -1, completion_ids[:, None]).squeeze(-1)
