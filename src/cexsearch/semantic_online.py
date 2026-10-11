"""Reject historical or mismatched reward provenance before corrected updates."""


def validate_semantic_reward_binding(protocol, semantic, semantic_hash, reward, rollout,
                                    construction_hash):
    if semantic.get('role') != 'corrected_training_reward_protocol':
        raise ValueError('A corrected semantic reward protocol is required')
    if semantic_hash != protocol.get('semantic_reward_protocol_sha256'):
        raise ValueError('Semantic protocol differs from frozen online method')
    if rollout.get('semantic_reward_protocol_sha256') != semantic_hash:
        raise ValueError('Rollout lacks the corrected semantic protocol binding')
    if reward.get('semantic_protocol_sha256') != semantic_hash:
        raise ValueError('Reward batch lacks the corrected semantic protocol binding')
    if reward.get('semantic_files_sha256') != semantic['files_sha256']:
        raise ValueError('Reward implementation or review evidence differs')
    judge_hash = semantic['files_sha256']['scripts/judge_training_groups_semantic_v2.py']
    if reward.get('judge_script_sha256') != judge_hash:
        raise ValueError('Reward batch used another judging implementation')
    if reward.get('construction_export_manifest_sha256') != construction_hash:
        raise ValueError('Reward construction parent differs')
    source_hash = protocol['training_export_manifest_sha256']
    if source_hash not in semantic['allowed_source_manifest_sha256']:
        raise ValueError('Source export is not approved by the semantic protocol')
    if rollout.get('source_manifest_sha256') != source_hash:
        raise ValueError('Rollout used another training export')
