"""Verify one downloaded later-round sample archive, judge, and package updates.

This local workflow never samples, trains, retries, or contacts Colab. Existing
partial work is preserved for inspection. Numerical and reward implementations
remain the separately frozen scripts. Invoke with the pinned local environment.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tarfile

from cexsearch.provenance import sha256_file, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--round-index', type=int, required=True)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.round_index < 32 or not 1 <= args.workers <= 4:
        raise ValueError('Expected a later scheduled round and one to four judge workers')
    index = args.round_index
    root = Path(f'outputs/online-rloo-semantic-v2/round-{index:03d}')
    previous = root.parent/f'round-{index-1:03d}'
    output = Path(f'reports/semantic-online-round{index:03d}-samples-to-updates-v2.json')
    new_paths = [root/n for n in ['samples-downloaded', 'rewards', 'rloo-update-input',
        'success_nll-update-input', 'paired-update-input', 'paired-update-input.tar.gz',
        'paired-update-launch.json', 'local-processing.log']]+[output]
    if any(p.exists() for p in new_paths):
        raise ValueError('Existing processing state; inspect rather than repeat')
    read = lambda p: json.loads(p.read_text())
    protocol_path = Path('configs/online-rloo-semantic-v2.json')
    protocol = read(protocol_path)
    for name, expected in protocol['implementation_sha256'].items():
        if sha256_file(Path(name)) != expected:
            raise ValueError('Frozen implementation changed: '+name)
    manifest = read(root/'rollouts/manifest.json')
    assert manifest['round_index'] == index
    assert manifest['online_protocol_sha256'] == sha256_file(protocol_path)
    parent_pair = Path(f'reports/semantic-online-round{index-1:03d}-paired-updates-verified-v2.json')
    pair = read(parent_pair)
    parent_role = ('completed_first_corrected_fresh_online_round' if index == 1
                   else 'verified_corrected_online_update_pair')
    assert pair['role'] == parent_role and pair['round_index'] == index-1
    for name, expected in pair['verification_sha256'].items():
        assert sha256_file(Path(name)) == expected
    receipt = read(root/'samples-receipt.json')
    assert receipt['role'] == 'corrected_online_sample_archive' and receipt['round_index'] == index
    archive = root/'samples.tar.gz'
    assert archive.stat().st_size == receipt['bytes'] and sha256_file(archive) == receipt['sha256']
    with tarfile.open(archive) as tar:
        members = tar.getmembers()
        expected = {'result/metadata.json', 'result/complete.json', 'result/samples.jsonl'}
        assert len(members) == 3 and {m.name for m in members} == expected
        assert all(m.isfile() for m in members)
        # Validate the completion and preserved prefixes before creating outputs.
        import hashlib
        contents = {m.name: tar.extractfile(m).read() for m in members}
        digest = lambda b: hashlib.sha256(b).hexdigest()
        assert digest(contents['result/complete.json']) == receipt['completion_sha256']
        complete = json.loads(contents['result/complete.json'])
        samples_bytes = contents['result/samples.jsonl']
        assert digest(samples_bytes) == complete['samples_sha256']
        assert complete['requests'] == 128 and complete['groups'] == 32
        prefixes = {}
        for prefix in sorted(root.glob('sampling-prefix-*.jsonl')):
            raw = prefix.read_bytes()
            assert raw.endswith(b'\n') and samples_bytes.startswith(raw)
            prefixes[prefix.name] = dict(sha256=digest(raw), rows=len(raw.splitlines()))
        metadata = json.loads(contents['result/metadata.json'])
        assert 'A100' in metadata['gpu'] and metadata['torch'] == '2.11.0+cu130'
        assert metadata['packages'] == {'transformers':'4.57.1','peft':'0.17.1','accelerate':'1.10.1'}
        assert metadata['manifest_sha256'] == sha256_file(root/'rollouts/manifest.json')
        assert metadata['config'] == manifest['config']
        samples = [json.loads(line) for line in samples_bytes.splitlines()]
        assert len(samples) == complete['requests']
        destination = root/'samples-downloaded'
        destination.mkdir()
        tar.extractall(destination, filter='data')
    commands = [[sys.executable, 'scripts/judge_training_groups_semantic_v2.py',
        '--rollouts', str(root/'rollouts'), '--samples', str(destination/'result'),
        '--construction-export', protocol['construction_export'],
        '--semantic-protocol', protocol['semantic_reward_protocol'],
        '--source-export', protocol['training_export'],
        '--pool', 'outputs/verified-pool-rest-v1', '--pool', 'outputs/verified-pool-v1',
        '--output', str(root/'rewards'), '--workers', str(args.workers)]]
    for branch in ['rloo', 'success_nll']:
        parent = previous/f'{branch}-downloaded/result'
        remote = f'/content/semantic-online-round{index-1:03d}-{branch}/result'
        commands.append([sys.executable, 'scripts/prepare_semantic_online_update.py',
            '--rollouts', str(root/'rollouts'), '--rewards', str(root/'rewards'),
            '--branch', branch, '--adapter', str(parent/'adapter'), '--parent-result', str(parent),
            '--remote-adapter', remote+'/adapter', '--remote-optimizer', remote+'/optimizer.pt',
            '--output', str(root/f'{branch}-update-input')])
    commands.append([sys.executable, 'scripts/package_semantic_later_updates.py', '--round-root', str(root)])
    with (root/'local-processing.log').open('x') as log:
        for command in commands:
            print('RUN', command[1], flush=True)
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            log.flush()
    write_json(output, dict(role='corrected_online_samples_judged_updates_prepared',
        round_index=index, parent_pair_verification_sha256=sha256_file(parent_pair),
        sample_archive=receipt, preserved_prefixes=prefixes,
        sample_counts=dict(requests=len(samples), generated_tokens=sum(r['generated_tokens'] for r in samples),
            prompt_tokens=sum(r['prompt_tokens'] for r in samples), seconds=sum(r['seconds'] for r in samples)),
        reward_summary=read(root/'rewards/summary.json'),
        reward_manifest_sha256=sha256_file(root/'rewards/manifest.json'),
        paired_update_launch=read(root/'paired-update-launch.json'),
        workflow_sha256=sha256_file(Path(__file__)),
        note='Exact frozen samples and preserved prefixes checked. Unchanged semantic execution judge and branch preparers completed. Training rewards are not independently audited validation findings. Updates are prepared, not executed.'))
    print('COMPLETE', output, flush=True)


if __name__ == '__main__':
    main()
