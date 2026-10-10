"""Exercise the real remote trainer's pre-model artifact checks without a GPU."""
import hashlib
import json
from pathlib import Path
import pytest

REPO = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value))


def bundle(tmp_path, branch='rloo', sampling_hash=None):
    root = tmp_path/'bundle'; root.mkdir()
    adapter = tmp_path/'adapter'; adapter.mkdir()
    (adapter/'adapter_model.safetensors').write_bytes(b'synthetic preflight fixture, never loaded')
    write(adapter/'adapter_config.json', {})
    parent = digest(adapter/'adapter_model.safetensors')
    protocol = json.loads((REPO/'configs/online-rloo-development-v1.json').read_text())
    protocol.update(groups_per_round=1)
    write(root/'protocol.json', protocol)
    requests = [dict(id='fixture', source_sha256='a'*64, split='train', group_id='round-1-group',
        sample_index=i, seed=i, request_sha256=str(i)*64, messages=[{'role':'user','content':'fixture'}]) for i in range(4)]
    write(root/'requests.json', requests)
    schedule = dict(role='prepared_fresh_rloo_training_schedule', config=protocol,
        config_sha256=digest(root/'protocol.json'), requests_sha256={'round-001-requests.json':digest(root/'requests.json')})
    write(root/'schedule-manifest.json', schedule)
    policy = {k:protocol[k] for k in ['model','revision','samples_per_source','max_new_tokens',
        'max_context_tokens','temperature','top_p','top_k','enable_thinking']}
    policy['adapter_sha256'] = sampling_hash or parent
    rollout = dict(role='training_policy_rollout_export', round_index=1,
        online_protocol_sha256=digest(root/'protocol.json'), online_schedule_sha256=digest(root/'schedule-manifest.json'),
        requests_sha256=digest(root/'requests.json'), config=policy)
    write(root/'rollout-manifest.json', rollout)
    rows = [dict(r, prompt_ids=[1], completion_ids=[2], status='generated', response='fixture',
        reward=1, judge_status='wrong_answer', group_eligible_for_update=True) for r in requests]
    (root/'rewards.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    write(root/'groups.json', [dict(group_id='round-1-group', id='fixture', source_sha256='a'*64,
        rewards=[1]*4, eligible_for_update=True, category='all_one')])
    write(root/'reward-manifest.json', dict(role='training_policy_reward_batch',
        rollout_manifest_sha256=digest(root/'rollout-manifest.json'), config=policy,
        rewards_sha256=digest(root/'rewards.jsonl'), groups_sha256=digest(root/'groups.json')))
    write(root/'reward-complete.json', dict(manifest_sha256=digest(root/'reward-manifest.json')))
    for name in ['sequence_update','policy_gradient','optimizer_resume','update_selection','success_control']:
        (root/(name+'.py')).write_bytes((REPO/'src/cexsearch'/(name+'.py')).read_bytes())
    (root/'trainer.py').write_bytes((REPO/'scripts/colab/train_online_round.py').read_bytes())
    (root/'numerical-check.json').write_bytes((REPO/'reports/online-sequence-update-resume-check-v1.json').read_bytes())
    (root/'qwen-resume-check.json').write_bytes((REPO/'reports/qwen-online-resume-check-v1.json').read_bytes())
    write(root/'request.json', dict(role='online_policy_update_request', branch=branch, round_index=1,
        protocol_sha256=digest(root/'protocol.json'), adapter_path=str(adapter), parent_adapter_sha256=parent,
        parent_adapter_config_sha256=digest(adapter/'adapter_config.json'),
        files_sha256={p.name:digest(p) for p in root.iterdir()}))
    return root


def preflight(root, monkeypatch):
    # Execute the production artifact/selection checks, stopping before importing
    # Torch. This test does not assert model loading, optimizer restoration or GPU execution.
    source = (REPO/'scripts/colab/train_online_round.py').read_text().split('\nimport torch\n')[0]
    source = source.replace("Path('/content/icips-online-update')", f'Path({str(root)!r})')
    monkeypatch.syspath_prepend(str(root))
    namespace = {}
    exec(compile(source, 'online-trainer-preflight', 'exec'), namespace)
    return namespace


def test_rloo_keeps_constant_groups_in_denominator(tmp_path, monkeypatch):
    result = preflight(bundle(tmp_path), monkeypatch)
    assert len(result['rows']) == 4
    assert all(row['advantage'] == 0 for row in result['rows'])


def test_success_branch_accepts_own_weights_and_all_one_successes(tmp_path, monkeypatch):
    result = preflight(bundle(tmp_path, branch='success_nll', sampling_hash='f'*64), monkeypatch)
    assert len(result['rows']) == 4
    assert all(row['advantage'] == 1 for row in result['rows'])


def test_rloo_rejects_off_policy_parent(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match='policy that sampled'):
        preflight(bundle(tmp_path, sampling_hash='f'*64), monkeypatch)


def test_changed_bound_input_rejected(tmp_path, monkeypatch):
    root = bundle(tmp_path)
    with (root/'sequence_update.py').open('a') as stream: stream.write('\n# modified\n')
    with pytest.raises(ValueError, match='Frozen update input changed'):
        preflight(root, monkeypatch)


def test_reward_from_other_rollout_rejected(tmp_path, monkeypatch):
    root = bundle(tmp_path)
    reward = json.loads((root/'reward-manifest.json').read_text())
    reward['rollout_manifest_sha256'] = 'f'*64
    write(root/'reward-manifest.json', reward)
    write(root/'reward-complete.json', dict(manifest_sha256=digest(root/'reward-manifest.json')))
    request = json.loads((root/'request.json').read_text())
    for name in ['reward-manifest.json','reward-complete.json']:
        request['files_sha256'][name] = digest(root/name)
    write(root/'request.json', request)
    with pytest.raises(ValueError, match='Wrong completed reward batch'):
        preflight(root, monkeypatch)
