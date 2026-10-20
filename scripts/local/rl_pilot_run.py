"""Orchestrate the frozen RLOO learning-rate pilot (configs/online-rloo-lr-pilot-v1.json) on the local GPU.

Round 0 reuses the A100 round-000 reward batch of the base protocol: same SFT policy, requests and
seeds. Later rounds sample from the pilot's own RLOO adapter. GPU steps run in separate processes;
completed steps are skipped, so the run resumes after an interruption.
Run from the repository root: python3 scripts/local/rl_pilot_run.py
"""
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path('outputs/online-rloo-lr-pilot-v1')
PY = str(Path('outputs/local-gpu-env-v1/bin/python').absolute())
ENV = dict(os.environ, HF_HUB_OFFLINE='1', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
read = lambda path: json.loads(path.read_text())
pilot = read(Path('configs/online-rloo-lr-pilot-v1.json'))
protocol_path = Path('configs/online-rloo-semantic-v2.json'); protocol = read(protocol_path)
if digest(protocol_path) != pilot['base_protocol_sha256']:
    raise ValueError('Base protocol changed')
schedule = Path('outputs/online-rloo-semantic-v2/schedule')
if digest(schedule/'manifest.json') != pilot['schedule_manifest_sha256']:
    raise ValueError('Schedule changed')
initial = Path('outputs/sft-human-semantic-v2/result/adapter')
if digest(initial/'adapter_model.safetensors') != protocol['initial_adapter_sha256']:
    raise ValueError('Initial adapter changed')
round0 = Path('outputs/online-rloo-semantic-v2/round-000/rewards')
source = Path(protocol['training_export']); source_manifest = read(source/'manifest.json')


def run(command, log):
    print('RUN', ' '.join(map(str, command[:3])), '->', log, flush=True)
    with open(log, 'w') as stream:
        subprocess.run(list(map(str, command)), check=True, stdout=stream, stderr=subprocess.STDOUT, env=ENV)


def rollouts(index, adapter, output):
    if output.exists():
        return
    config = {k: protocol[k] for k in ['model', 'revision', 'seed', 'samples_per_source', 'max_new_tokens',
              'max_context_tokens', 'temperature', 'top_p', 'top_k', 'enable_thinking']}
    config.update(role='training_policy_rollout_protocol', problems=protocol['groups_per_round'],
                  adapter_sha256=digest(adapter/'adapter_model.safetensors'), note='RLOO learning-rate pilot round.')
    request_path = schedule/f'round-{index:03d}-requests.json'
    if digest(request_path) != read(schedule/'manifest.json')['requests_sha256'][request_path.name]:
        raise ValueError('Scheduled requests changed')
    output.mkdir(parents=True)
    (output/'requests.json').write_bytes(request_path.read_bytes())
    (output/'config.json').write_text(json.dumps(config, indent=2)+'\n')
    (output/'manifest.json').write_text(json.dumps(dict(role='training_policy_rollout_export', config=config,
        config_sha256=digest(output/'config.json'), requests_sha256=digest(output/'requests.json'),
        dataset_sha256=source_manifest['dataset_sha256'], source_manifest_sha256=digest(source/'manifest.json'),
        token_audit_sha256=protocol['training_token_audit_sha256'], split_manifest_sha256=protocol['split_manifest_sha256'],
        groups=protocol['groups_per_round'], requests=len(read(output/'requests.json')), round_index=index,
        pilot_protocol_sha256=digest(Path('configs/online-rloo-lr-pilot-v1.json'))), indent=2)+'\n')


for lr in pilot['learning_rates']:
    base = ROOT/f'lr-{lr:g}'
    parents = {'rloo': (initial, None), 'success_nll': (initial, None)}
    for index in range(pilot['rounds']):
        rd = base/f'round-{index:03d}'; rd.mkdir(parents=True, exist_ok=True)
        if index == 0:
            rewards = round0
        else:
            rollouts(index, parents['rloo'][0], rd/'rollouts')
            if not (rd/'samples/complete.json').exists():
                if (rd/'samples').exists():
                    raise ValueError(f'{rd}: partial samples; inspect before rerunning')
                run([PY, 'scripts/local/rl_pilot_sample.py', '--rollouts', rd/'rollouts', '--adapter', parents['rloo'][0],
                     '--output', rd/'samples'], rd/'sampling.log')
            rewards = rd/'rewards'
            if not (rewards/'manifest.json').exists():
                run(['uv', 'run', 'python', 'scripts/judge_training_groups_semantic_v2.py', '--rollouts', rd/'rollouts',
                     '--samples', rd/'samples', '--construction-export', protocol['construction_export'],
                     '--semantic-protocol', protocol['semantic_reward_protocol'], '--source-export', protocol['training_export'],
                     '--pool', 'outputs/verified-pool-rest-v1', '--pool', 'outputs/verified-pool-v1',
                     '--output', rewards, '--workers', '4'], rd/'judging.log')
        for branch in ['rloo', 'success_nll']:
            out = rd/branch
            if not (out/'report.json').exists():
                if out.exists():
                    raise ValueError(f'{out}: partial update; inspect before rerunning')
                adapter, optimizer = parents[branch]
                run([PY, 'scripts/local/rl_pilot_update.py', '--rewards', rewards, '--branch', branch, '--adapter', adapter,
                     *(['--optimizer', optimizer] if optimizer else []), '--learning-rate', lr, '--round-index', index,
                     '--output', out], rd/f'{branch}-update.log')
            parents[branch] = (out/'adapter', out/'optimizer.pt')
            previous = base/f'round-{index-1:03d}'/branch
            if index and (previous/'optimizer.pt').exists():  # disk: keep only the current parent state (hashes stay in report.json)
                (previous/'optimizer.pt').unlink()
                shutil.rmtree(previous/'adapter')
            report = read(out/'report.json')
            print('ROUND', lr, index, branch, report['update']['status'], 'reward_rate=%.3f' % (
                report['selection']['successful_sequences']/max(1, report['selection']['eligible_sequences'])),
                'rel_delta=%s' % report['adapter_relative_delta'], flush=True)
print('PILOT_TRAINING_COMPLETE', flush=True)
