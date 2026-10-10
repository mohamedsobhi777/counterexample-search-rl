"""Check exact successful-trajectory coverage before assigning NLL weights."""


def select_success_control(eligible, positives):
    def indexed(rows):
        result = {}
        for row in rows:
            key = row['group_id'], row['sample_index']
            if key in result or row['split'] != 'train' or row['group_eligible_for_update'] is not True:
                raise ValueError('Duplicate, held-out, or ineligible control input')
            if type(row['reward']) is not int or row['reward'] not in (0, 1):
                raise ValueError('Expected binary reward')
            result[key] = row
        return result
    batch = indexed(eligible)
    expected = {key: row for key, row in batch.items() if row['reward'] == 1}
    if indexed(positives) != expected:
        raise ValueError('Control must include exactly the unchanged eligible successes')
    return [dict(row, advantage=1.0) for row in expected.values()]
