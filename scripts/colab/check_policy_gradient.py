"""Check completion alignment and gradients on the pinned Torch/Transformers stack."""
import hashlib
import importlib.metadata
import json
import math
import sys
from pathlib import Path
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

root = Path('/content/icips-rl')
sys.path.insert(0, str(root))
from policy_gradient import completion_log_probabilities, leave_one_out_advantages, sequence_policy_loss

# Exact categorical fixture: the final position predicts a token outside the
# sampled completion and must never receive a policy-loss gradient.
logits = torch.zeros(1, 3, 5, requires_grad=True)
target = torch.tensor([2, 4])
logp = completion_log_probabilities(logits, target)
assert torch.allclose(logp, torch.full((2,), -math.log(5)))
sequence_policy_loss(logp.sum(), 1., 4).backward()
assert torch.count_nonzero(logits.grad[0, -1]) == 0
assert logits.grad[0, 0, 2] < 0 and logits.grad[0, 1, 4] < 0
negative = torch.zeros(1, 3, 5, requires_grad=True)
sequence_policy_loss(completion_log_probabilities(negative, target).sum(), -1., 4).backward()
assert negative.grad[0, 0, 2] > 0

# Actual Qwen3 causal-model API: C+1 retained logits must equal the completion
# prediction slice of a full forward pass, including the final EOS target.
torch.manual_seed(20261011)
tiny_model = Qwen3ForCausalLM(Qwen3Config(vocab_size=17, hidden_size=32, intermediate_size=64,
    num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
    max_position_embeddings=64, attention_dropout=0., eos_token_id=5, bos_token_id=1,
    pad_token_id=0)).cpu().eval()
ids = torch.tensor([[1, 2, 3, 4, 5]])
assert int(ids[0, -1]) == tiny_model.config.eos_token_id
full = tiny_model(input_ids=ids, use_cache=False).logits
full.retain_grad()
tail = tiny_model(input_ids=ids, use_cache=False, logits_to_keep=3).logits
assert torch.allclose(tail, full[:, 2:, :], atol=1e-6, rtol=1e-5)
a = completion_log_probabilities(tail, ids[0, 3:])
b = completion_log_probabilities(full[:, 2:, :], ids[0, 3:])
assert torch.allclose(a, b, atol=1e-6, rtol=1e-5)
sequence_policy_loss(b.sum(), 1., 4).backward()
assert torch.count_nonzero(full.grad[:, :2]) == 0
assert torch.count_nonzero(full.grad[:, -1]) == 0
assert torch.isfinite(full.grad).all() and torch.count_nonzero(full.grad[:, 2:4]) > 0
assert any(p.grad is not None and torch.count_nonzero(p.grad) > 0 for p in tiny_model.parameters())
assert leave_one_out_advantages([1, 0, 0, 0]) == [1, -1/3, -1/3, -1/3]
report = {'role': 'policy_gradient_numerical_check', 'categorical_gradient_signs': True,
    'unused_final_prediction_masked': True, 'prompt_prediction_positions_masked': True,
    'qwen3_tail_logits_match_full_forward': True, 'model_gradients_finite_nonzero': True,
    'helper_sha256': hashlib.sha256((root/'policy_gradient.py').read_bytes()).hexdigest(),
    'torch': torch.__version__, 'transformers': importlib.metadata.version('transformers'),
    'note': 'Numerical and tiny-model API checks, not an optimizer update of the research checkpoint.'}
(root/'policy-gradient-check.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report))
