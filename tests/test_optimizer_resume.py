from types import SimpleNamespace
import pytest
from cexsearch.optimizer_resume import parameter_signature, validate_parent_receipt


def test_parameter_order_and_parent_identity_are_bound():
    a = SimpleNamespace(shape=(2, 3), dtype='float32', requires_grad=True)
    signature = parameter_signature([('a', a), ('b', a)])
    args = dict(branch='rloo', completed_round=3, total_steps=2,
        protocol_sha256='a'*64, adapter_sha256='b'*64, optimizer_sha256='c'*64,
        signature=signature)
    receipt = dict(role='online_adamw_state', parameter_signature=signature,
                   **{k:v for k,v in args.items() if k != 'signature'})
    validate_parent_receipt(receipt, **args)
    for key, value in [('branch', 'success_nll'), ('completed_round', 2),
                       ('total_steps', 1), ('adapter_sha256', 'd'*64),
                       ('optimizer_sha256', 'e'*64), ('protocol_sha256', 'f'*64),
                       ('signature', signature[::-1])]:
        with pytest.raises(ValueError, match='mismatch'):
            validate_parent_receipt(receipt, **dict(args, **{key:value}))
    with pytest.raises(ValueError, match='integers'):
        validate_parent_receipt(dict(receipt, total_steps=2.0), **args)
    with pytest.raises(ValueError, match='counters'):
        validate_parent_receipt(receipt, **dict(args, total_steps=5))


def test_empty_duplicate_or_frozen_parameters_rejected():
    a = SimpleNamespace(shape=(2,), dtype='float32', requires_grad=True)
    for pairs in [[], [('a', a), ('a', a)]]:
        with pytest.raises(ValueError): parameter_signature(pairs)
    a.requires_grad = False
    with pytest.raises(ValueError, match='trainable'):
        parameter_signature([('a', a)])
