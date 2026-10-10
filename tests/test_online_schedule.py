from collections import Counter
import pytest
from cexsearch.online_schedule import build_online_schedule


def fixture():
    rows = [dict(id=f'p{i}', source_sha256=f'{i}-{j}', split='train', source_kind='human',
        messages=[dict(role='user', content=f'prompt {i}-{j}'), dict(role='assistant', content='SECRET TARGET')])
        for i in range(5) for j in range(3)]
    audit = [dict(id=r['id'], source_sha256=r['source_sha256'], split='train', source_kind='human',
                  included=True, prompt_tokens=10) for r in rows]
    return rows, audit, {r['id']:'train' for r in rows}, dict(rounds=7, groups_per_round=3,
        samples_per_source=4, seed=42, max_new_tokens=20, max_context_tokens=100)


def test_balanced_fresh_schedule_without_targets():
    rows, audit, partitions, config = fixture()
    rounds, summary = build_online_schedule(rows, audit, partitions, config)
    assert build_online_schedule(rows[::-1], audit[::-1], partitions, config) == (rounds, summary)
    counts = Counter()
    groups = set()
    for batch in rounds:
        assert len(batch) == 12
        assert len({r['id'] for r in batch}) == 3
        for row in batch:
            assert row['messages'] == [dict(role='user', content='prompt '+row['source_sha256'])]
            assert row['split'] == 'train'
            if row['sample_index'] == 0:
                counts[row['id']] += 1
                assert row['group_id'] not in groups
                groups.add(row['group_id'])
    assert max(counts.values())-min(counts.values()) == 1
    assert summary['selected_unique_sources'] == 15
    assert summary['requests'] == 84


def test_held_out_duplicate_and_insufficient_problems_rejected():
    rows, audit, partitions, config = fixture()
    with pytest.raises(ValueError, match='Held-out'):
        build_online_schedule(rows, audit, dict(partitions, p0='validation'), config)
    with pytest.raises(ValueError, match='Duplicate'):
        build_online_schedule(rows+[rows[0]], audit, partitions, config)
    with pytest.raises(ValueError, match='Insufficient'):
        build_online_schedule(rows, audit, partitions, dict(config, groups_per_round=6))
