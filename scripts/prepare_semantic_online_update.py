"""Package one completed fresh rollout's rewards and one branch's parent state."""
import argparse
import json
from pathlib import Path
from cexsearch.provenance import git_state, sha256_file, write_json
from cexsearch.update_selection import select_update_data
from cexsearch.semantic_online import validate_semantic_reward_binding

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--rollouts', type=Path, required=True)
p.add_argument('--rewards', type=Path, required=True)
p.add_argument('--branch', choices=['rloo', 'success_nll'], required=True)
p.add_argument('--adapter', type=Path, required=True)
p.add_argument('--parent-result', type=Path)
p.add_argument('--remote-adapter', required=True)
p.add_argument('--remote-optimizer')
p.add_argument('--schedule', type=Path, default=Path('outputs/online-rloo-semantic-v2/schedule'))
p.add_argument('--output', type=Path, required=True)
args = p.parse_args()
if args.output.exists(): raise ValueError('Refusing to overwrite an online update bundle')
read = lambda path: json.loads(path.read_text())
protocol_path = Path('configs/online-rloo-semantic-v2.json')
protocol = read(protocol_path); protocol_hash = sha256_file(protocol_path)
rollout = read(args.rollouts/'manifest.json')
reward = read(args.rewards/'manifest.json')
schedule = read(args.schedule/'manifest.json')
semantic_path = Path(protocol['semantic_reward_protocol'])
semantic = read(semantic_path)
for name, expected in {**protocol['implementation_sha256'], **semantic['files_sha256']}.items():
    if sha256_file(Path(name)) != expected:
        raise ValueError('Frozen implementation/review changed: '+name)
source_manifest = read(Path(protocol['training_export'])/'manifest.json')
if sha256_file(Path(protocol['training_export'])/'manifest.json') != protocol['training_export_manifest_sha256']:
    raise ValueError('Corrected source manifest changed')
if source_manifest.get('data_review_complete') is not True:
    raise ValueError('Corrected training data gates are incomplete')
construction_hash = sha256_file(Path(protocol['construction_export'])/'manifest.json')
if construction_hash != source_manifest['original_export_manifest_sha256']:
    raise ValueError('Corrected data construction parent differs')
validate_semantic_reward_binding(protocol, semantic, sha256_file(semantic_path),
    reward, rollout, construction_hash)
resume_check = read(Path('reports/qwen-online-semantic-resume-check-v2.json'))
if resume_check['initial_adapter_sha256'] != protocol['initial_adapter_sha256']:
    raise ValueError('Resume diagnostic used another initialization')
index = rollout.get('round_index')
if type(index) is not int or not 0 <= index < protocol['rounds']:
    raise ValueError('Only numbered fresh online rounds can be updated')
if (schedule['role'] != 'prepared_fresh_rloo_training_schedule' or schedule['config'] != protocol
    or schedule['config_sha256'] != protocol_hash
    or rollout['role'] != 'training_policy_rollout_export'
    or rollout.get('online_protocol_sha256') != protocol_hash
    or rollout.get('online_schedule_sha256') != sha256_file(args.schedule/'manifest.json')):
    raise ValueError('Rollout is not bound to the frozen online schedule')
request_hash = sha256_file(args.rollouts/'requests.json')
if request_hash != rollout['requests_sha256'] or request_hash != schedule['requests_sha256'][f'round-{index:03d}-requests.json']:
    raise ValueError('Scheduled requests changed')
if (reward['role'] != 'training_policy_reward_batch'
    or reward['rollout_manifest_sha256'] != sha256_file(args.rollouts/'manifest.json')
    or reward['config'] != rollout['config']
    or read(args.rewards/'complete.json')['manifest_sha256'] != sha256_file(args.rewards/'manifest.json')):
    raise ValueError('Wrong completed reward batch')
for name, key in [('rewards.jsonl', 'rewards_sha256'), ('groups.json', 'groups_sha256'),
                  ('judgments.json', 'judgments_sha256'), ('summary.json', 'summary_sha256')]:
    if sha256_file(args.rewards/name) != reward[key]:
        raise ValueError('Reward artifact changed: '+name)
rows = list(map(json.loads, (args.rewards/'rewards.jsonl').read_text().splitlines()))
_, _, selection = select_update_data(rows, read(args.rewards/'groups.json'), protocol['samples_per_source'])
if len(rows) != protocol['groups_per_round']*protocol['samples_per_source']:
    raise ValueError('Incomplete scheduled batch')
adapter_hash = sha256_file(args.adapter/'adapter_model.safetensors')
if args.branch == 'rloo' and adapter_hash != reward['config']['adapter_sha256']:
    raise ValueError('RLOO parent differs from sampler')
parent_steps = 0
parent_receipt = None
if index == 0:
    if adapter_hash != protocol['initial_adapter_sha256'] or reward['config']['adapter_sha256'] != adapter_hash:
        raise ValueError('Wrong repaired-SFT initialization')
    if args.parent_result or args.remote_optimizer:
        raise ValueError('Round zero requires fresh optimizer state')
else:
    if not args.parent_result or not args.remote_optimizer:
        raise ValueError('Later rounds require a complete parent optimizer result')
    complete = read(args.parent_result/'complete.json')
    if complete['role'] != 'online_policy_round_complete':
        raise ValueError('Wrong parent completion role')
    required = {'adapter/adapter_model.safetensors', 'adapter/adapter_config.json', 'optimizer.pt', 'optimizer-receipt.json', 'report.json'}
    if not required <= complete['files_sha256'].keys():
        raise ValueError('Incomplete parent completion record')
    for name, expected in complete['files_sha256'].items():
        path = Path(name)
        if path.is_absolute() or '..' in path.parts or sha256_file(args.parent_result/path) != expected:
            raise ValueError('Parent artifact changed: '+name)
    parent_receipt = args.parent_result/'optimizer-receipt.json'
    receipt = read(parent_receipt); report = read(args.parent_result/'report.json')
    if (receipt['role'] != 'online_adamw_state' or receipt['branch'] != args.branch
        or receipt['completed_round'] != index-1 or receipt['protocol_sha256'] != protocol_hash
        or receipt['adapter_sha256'] != adapter_hash
        or receipt['optimizer_sha256'] != sha256_file(args.parent_result/'optimizer.pt')
        or report['branch'] != args.branch or report['round_index'] != index-1
        or report['protocol_sha256'] != protocol_hash or report['total_optimizer_steps'] != receipt['total_steps']):
        raise ValueError('Wrong branch, round or parent identity')
    if sha256_file(args.adapter/'adapter_config.json') != sha256_file(args.parent_result/'adapter/adapter_config.json'):
        raise ValueError('Parent adapter configuration differs')
    parent_steps = receipt['total_steps']
    if type(parent_steps) is not int or not 0 <= parent_steps <= index:
        raise ValueError('Invalid parent optimizer count')
files = {'semantic-protocol.json': semantic_path,
    'semantic_online.py': Path('src/cexsearch/semantic_online.py'),
    'source-export-manifest.json': Path(protocol['training_export'])/'manifest.json',
    'construction-manifest.json': Path(protocol['construction_export'])/'manifest.json',
    'protocol.json': protocol_path, 'schedule-manifest.json': args.schedule/'manifest.json',
    'rollout-manifest.json': args.rollouts/'manifest.json', 'requests.json': args.rollouts/'requests.json',
    'reward-manifest.json': args.rewards/'manifest.json', 'reward-complete.json': args.rewards/'complete.json',
    'rewards.jsonl': args.rewards/'rewards.jsonl', 'groups.json': args.rewards/'groups.json',
    'trainer.py': Path('scripts/colab/train_online_round.py'),
    'numerical-check.json': Path('reports/online-sequence-update-resume-check-v1.json'),
    'qwen-resume-check.json': Path('reports/qwen-online-semantic-resume-check-v2.json')}
for name in ['sequence_update', 'policy_gradient', 'optimizer_resume', 'update_selection', 'success_control']:
    files[name+'.py'] = Path('src/cexsearch')/(name+'.py')
if parent_receipt: files['parent-receipt.json'] = parent_receipt
# Read every source before making an output directory; failures leave no bundle.
contents = {name: source.read_bytes() for name, source in files.items()}
args.output.mkdir(parents=True)
for name, content in contents.items(): (args.output/name).write_bytes(content)
write_json(args.output/'request.json', dict(role='online_policy_update_request', git=git_state(),
    protocol_sha256=protocol_hash, branch=args.branch, round_index=index,
    adapter_path=args.remote_adapter, parent_adapter_sha256=adapter_hash,
    parent_adapter_config_sha256=sha256_file(args.adapter/'adapter_config.json'),
    parent_total_steps=parent_steps, parent_optimizer_path=args.remote_optimizer,
    files_sha256={name: sha256_file(args.output/name) for name in files}, selection=selection,
    preparer_sha256=sha256_file(Path(__file__))))
print(dict(branch=args.branch, round_index=index, selection=selection,
           note='Prepared update only; a complete scheduled training update has not yet been established by packaging alone.'))
