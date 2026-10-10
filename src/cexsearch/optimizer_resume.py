"""Strict single-group AdamW state restoration for the online development run."""
import hashlib
import math
import re


def parameter_signature(named_parameters):
    pairs = list(named_parameters)
    if not pairs or len({name for name, _ in pairs}) != len(pairs):
        raise ValueError('Nonempty unique parameter names required')
    if any(not parameter.requires_grad for _, parameter in pairs):
        raise ValueError('Only trainable parameters belong to the optimizer')
    return [dict(name=name, shape=list(parameter.shape), dtype=str(parameter.dtype))
            for name, parameter in pairs]


def validate_parent_receipt(receipt, *, branch, completed_round, total_steps,
                            protocol_sha256, adapter_sha256, optimizer_sha256,
                            signature):
    expected = dict(role='online_adamw_state', branch=branch,
        completed_round=completed_round, total_steps=total_steps,
        protocol_sha256=protocol_sha256, adapter_sha256=adapter_sha256,
        optimizer_sha256=optimizer_sha256, parameter_signature=signature)
    if branch not in {'rloo', 'success_nll'}:
        raise ValueError('Unknown optimization branch')
    if type(completed_round) is not int or completed_round < 0 or type(total_steps) is not int or not 0 <= total_steps <= completed_round+1:
        raise ValueError('Invalid round/step counters')
    for key in ['protocol_sha256', 'adapter_sha256', 'optimizer_sha256']:
        if not isinstance(expected[key], str) or not re.fullmatch('[0-9a-f]{64}', expected[key]):
            raise ValueError('Invalid content hash: '+key)
    for key, value in expected.items():
        if receipt.get(key) != value:
            raise ValueError('Optimizer parent mismatch: '+key)
    if any(type(receipt.get(key)) is not int for key in ['completed_round', 'total_steps']):
        raise ValueError('Parent counters must be integers')


def restore_adamw(optimizer, named_parameters, state_path, receipt, *, branch,
                  completed_round, total_steps, protocol_sha256, adapter_sha256):
    """Validate before loading. Caller must separately load the bound adapter."""
    import torch
    pairs = list(named_parameters)
    signature = parameter_signature(pairs)
    validate_parent_receipt(receipt, branch=branch, completed_round=completed_round,
        total_steps=total_steps, protocol_sha256=protocol_sha256,
        adapter_sha256=adapter_sha256,
        optimizer_sha256=hashlib.sha256(state_path.read_bytes()).hexdigest(), signature=signature)
    if not isinstance(optimizer, torch.optim.AdamW) or len(optimizer.param_groups) != 1:
        raise ValueError('Expected one AdamW parameter group')
    if [id(p) for p in optimizer.param_groups[0]['params']] != [id(p) for _, p in pairs]:
        raise ValueError('Live optimizer parameter order differs')
    saved = torch.load(state_path, map_location='cpu', weights_only=True)
    fresh = optimizer.state_dict()
    if set(saved) != {'state', 'param_groups'} or saved['param_groups'] != fresh['param_groups']:
        raise ValueError('Optimizer groups, order or hyperparameters differ')
    ids = saved['param_groups'][0]['params']
    if ids != list(range(len(pairs))):
        raise ValueError('Unexpected serialized parameter mapping')
    if set(saved['state']) != (set(ids) if total_steps else set()):
        raise ValueError('Optimizer moment coverage differs')
    for identifier, (_, parameter) in zip(ids, pairs):
        if not total_steps:
            continue
        state = saved['state'][identifier]
        if set(state) != {'step', 'exp_avg', 'exp_avg_sq'}:
            raise ValueError('Unexpected AdamW state fields')
        step = state['step']
        if not isinstance(step, torch.Tensor) or step.numel() != 1 or not math.isfinite(float(step)) or float(step) != total_steps:
            raise ValueError('Optimizer step counter differs')
        for field in ['exp_avg', 'exp_avg_sq']:
            value = state[field]
            if not isinstance(value, torch.Tensor) or value.shape != parameter.shape or value.dtype != parameter.dtype or not torch.isfinite(value).all():
                raise ValueError('Invalid optimizer moment: '+field)
        if (state['exp_avg_sq'] < 0).any():
            raise ValueError('Negative squared optimizer moment')
    # PyTorch loads by parameter order, not by semantic parameter name. The
    # separately bound ordered signature above prevents a silent reassignment.
    optimizer.load_state_dict(saved)
    return dict(parameters=len(pairs), total_steps=total_steps, branch=branch)
