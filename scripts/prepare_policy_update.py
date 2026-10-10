"""Build a content-addressed optimizer bundle from completed training rewards."""
import argparse
import json
from pathlib import Path
from cexsearch.provenance import git_state, sha256_file, write_json
from cexsearch.update_selection import select_update_data

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--rewards', type=Path, required=True)
p.add_argument('--config', type=Path, default=Path('configs/rloo-smoke-update-v1.json'))
p.add_argument('--check', type=Path, default=Path('reports/policy-gradient-numerical-check-v1.json'))
p.add_argument('--adapter', type=Path, default=Path('outputs/sft-human-repaired-v1/result/adapter'))
p.add_argument('--output', type=Path, required=True)
args = p.parse_args()
if args.output.exists(): raise ValueError('Refusing to overwrite an optimizer bundle')
manifest = json.loads((args.rewards/'manifest.json').read_text())
complete = json.loads((args.rewards/'complete.json').read_text())
if manifest['role'] != 'training_policy_reward_batch' or complete['manifest_sha256'] != sha256_file(args.rewards/'manifest.json'):
    raise ValueError('Incomplete or changed reward batch')
for name, field in [('rewards.jsonl', 'rewards_sha256'), ('groups.json', 'groups_sha256'),
                    ('judgments.json', 'judgments_sha256'), ('summary.json', 'summary_sha256')]:
    if sha256_file(args.rewards/name) != manifest[field]: raise ValueError('Reward artifact changed: '+name)
config = json.loads(args.config.read_text())
control = config['role'] == 'successful_trajectory_single_update_protocol'
if config['role'] not in ('rloo_single_update_smoke_protocol', 'successful_trajectory_single_update_protocol'): raise ValueError('Wrong optimizer protocol')
adapter_hash = sha256_file(args.adapter/'adapter_model.safetensors')
if adapter_hash != config['initial_adapter_sha256'] or adapter_hash != manifest['config']['adapter_sha256']:
    raise ValueError('Optimizer does not start at the rollout policy')
helper = Path('src/cexsearch/policy_gradient.py')
diagnostic = json.loads(args.check.read_text())
if diagnostic['role'] != 'policy_gradient_numerical_check' or diagnostic['helper_sha256'] != sha256_file(helper):
    raise ValueError('Numerical check does not cover the current loss helper')
for field in ['categorical_gradient_signs', 'unused_final_prediction_masked', 'prompt_prediction_positions_masked',
              'qwen3_tail_logits_match_full_forward', 'model_gradients_finite_nonzero']:
    if diagnostic[field] is not True: raise ValueError('Numerical check failed: '+field)
rows = [json.loads(line) for line in (args.rewards/'rewards.jsonl').read_text().splitlines()]
groups = json.loads((args.rewards/'groups.json').read_text())
eligible, positives, summary = select_update_data(rows, groups, manifest['config']['samples_per_source'])
args.output.mkdir(parents=True)
for name, source in [('reward-manifest.json', args.rewards/'manifest.json'),
                     ('reward-complete.json', args.rewards/'complete.json'),
                     ('config.json', args.config), ('numerical-check.json', args.check),
                     ('policy_gradient.py', helper), ('success_control.py', Path('src/cexsearch/success_control.py')), ('trainer.py', Path('scripts/colab/train_rloo.py'))]:
    (args.output/name).write_bytes(source.read_bytes())
for name, values in [('eligible.jsonl', eligible), ('matched-successes.jsonl', positives)]:
    with (args.output/name).open('x') as stream:
        for row in values: stream.write(json.dumps(row)+'\n')
write_json(args.output/'selection.json', summary)
write_json(args.output/'manifest.json', {'role': 'successful_trajectory_update_request' if control else 'rloo_update_request', 'git': git_state(),
    'files_sha256': {f.name: sha256_file(f) for f in args.output.iterdir()},
    'initial_adapter_sha256': adapter_hash,
    'initial_adapter_config_sha256': sha256_file(args.adapter/'adapter_config.json'),
    'trainer_sha256': sha256_file(Path('scripts/colab/train_rloo.py')),
    'note': 'Eligible RL trajectories and matched successful trajectories share the same completed reward batch. No construction targets are used. This bundle does not itself perform optimization.'})
print(summary)
