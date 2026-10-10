"""One full-batch completion-sequence update, with explicit no-signal skipping."""
import math
import random

if __package__:
    from .policy_gradient import completion_log_probabilities, sequence_policy_loss
else:
    from policy_gradient import completion_log_probabilities, sequence_policy_loss


def apply_sequence_update(model, optimizer, rows, *, seed, max_grad_norm=1.0):
    """Rows already carry audited RLOO advantages or success-only NLL weights.

    All forwards and backwards precede the only optimizer step. The caller owns
    checkpoint provenance, objective-weight selection and dropout configuration.
    """
    import torch
    rows = list(rows)
    keys = [(r['group_id'], r['sample_index']) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate update trajectory')
    for row in rows:
        if row['split'] != 'train' or row['group_eligible_for_update'] is not True:
            raise ValueError('Held-out or excluded update trajectory')
        if not math.isfinite(row['advantage']):
            raise ValueError('Nonfinite objective weight')
        if not row['prompt_ids'] or not row['completion_ids']:
            raise ValueError('Empty prompt or completion')
        if any(type(t) is not int or t < 0 for t in row['prompt_ids']+row['completion_ids']):
            raise ValueError('Invalid token ID')
    parameters = [p for p in model.parameters() if p.requires_grad]
    if not parameters or [id(p) for group in optimizer.param_groups for p in group['params']] != [id(p) for p in parameters]:
        raise ValueError('Optimizer does not cover the ordered trainable model parameters')
    if not math.isfinite(max_grad_norm) or max_grad_norm <= 0:
        raise ValueError('Positive finite gradient cap required')
    optimizer.zero_grad(set_to_none=True)
    stats = dict(optimizer_steps=0, sequence_denominator=len(rows), forwarded_sequences=0,
        gradient_sequences=0, forward_input_tokens=0, forward_completion_tokens=0,
        gradient_completion_tokens=0, pre_update_surrogate_loss=None,
        gradient_norm_before_clipping=None)
    if not any(r['advantage'] != 0 for r in rows):
        return dict(stats, status='skipped_no_objective_signal'), []
    random.Random(seed).shuffle(rows)
    records = []
    loss_sum = 0.0
    for row in rows:
        ids = torch.tensor([row['prompt_ids']+row['completion_ids']], dtype=torch.long, device=parameters[0].device)
        target = torch.tensor(row['completion_ids'], dtype=torch.long, device=parameters[0].device)
        with torch.set_grad_enabled(row['advantage'] != 0):
            output = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                           logits_to_keep=len(target)+1)
            logp = completion_log_probabilities(output.logits, target)
            if not torch.isfinite(logp).all():
                raise RuntimeError('Nonfinite completion log probabilities')
            loss = sequence_policy_loss(logp.sum(), row['advantage'], len(rows))
            loss_sum += float(loss.detach())
            if row['advantage'] != 0:
                loss.backward()
                stats['gradient_sequences'] += 1
                stats['gradient_completion_tokens'] += len(target)
        stats['forwarded_sequences'] += 1
        stats['forward_input_tokens'] += ids.numel()
        stats['forward_completion_tokens'] += len(target)
        records.append(dict(group_id=row['group_id'], sample_index=row['sample_index'],
            reward=row['reward'], advantage=row['advantage'],
            token_log_probabilities=logp.detach().cpu().tolist()))
        del ids, target, output, logp, loss
    norm = torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm, error_if_nonfinite=True)
    if not math.isfinite(float(norm)) or float(norm) == 0:
        raise RuntimeError('No finite nonzero accumulated gradient; optimizer was not stepped')
    optimizer.step()
    if any(not torch.isfinite(p).all() for p in parameters):
        raise RuntimeError('Nonfinite parameters after update')
    stats.update(status='updated', optimizer_steps=1, pre_update_surrogate_loss=loss_sum,
                 gradient_norm_before_clipping=float(norm))
    return stats, records
