"""Corrected online updates must not accept historical or mixed reward provenance."""
from copy import deepcopy
import pytest
from cexsearch.semantic_online import validate_semantic_reward_binding


def artifacts():
    files = {'scripts/judge_training_groups_semantic_v2.py': 'judge', 'review.json': 'review'}
    protocol = {'semantic_reward_protocol_sha256': 'semantic', 'training_export_manifest_sha256': 'corrected'}
    semantic = {'role': 'corrected_training_reward_protocol', 'files_sha256': files,
                'allowed_source_manifest_sha256': ['corrected']}
    rollout = {'semantic_reward_protocol_sha256': 'semantic', 'source_manifest_sha256': 'corrected'}
    reward = {'semantic_protocol_sha256': 'semantic', 'semantic_files_sha256': deepcopy(files),
              'judge_script_sha256': 'judge', 'construction_export_manifest_sha256': 'parent'}
    return protocol, semantic, reward, rollout


def test_bound_corrected_batch_is_accepted():
    protocol, semantic, reward, rollout = artifacts()
    validate_semantic_reward_binding(protocol, semantic, 'semantic', reward, rollout, 'parent')


@pytest.mark.parametrize('field', ['semantic_protocol_sha256', 'semantic_files_sha256',
                                  'judge_script_sha256', 'construction_export_manifest_sha256'])
def test_missing_or_changed_reward_provenance_is_rejected(field):
    protocol, semantic, reward, rollout = artifacts()
    reward.pop(field)
    with pytest.raises(ValueError):
        validate_semantic_reward_binding(protocol, semantic, 'semantic', reward, rollout, 'parent')


def test_historical_export_is_rejected_even_with_resealed_reward_metadata():
    protocol, semantic, reward, rollout = artifacts()
    rollout['source_manifest_sha256'] = 'historical'
    with pytest.raises(ValueError, match='another training export'):
        validate_semantic_reward_binding(protocol, semantic, 'semantic', reward, rollout, 'parent')


def test_changed_semantic_implementation_is_rejected():
    protocol, semantic, reward, rollout = artifacts()
    reward['semantic_files_sha256']['review.json'] = 'other-review'
    with pytest.raises(ValueError, match='review evidence differs'):
        validate_semantic_reward_binding(protocol, semantic, 'semantic', reward, rollout, 'parent')


def test_review_protocol_cannot_authorize_unlisted_source():
    protocol, semantic, reward, rollout = artifacts()
    semantic['allowed_source_manifest_sha256'] = ['another-corrected-cohort']
    with pytest.raises(ValueError, match='not approved'):
        validate_semantic_reward_binding(protocol, semantic, 'semantic', reward, rollout, 'parent')
