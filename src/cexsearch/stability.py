"""Apply a completed, source-based repeat audit without consulting model outcomes."""


def stable_examples(examples, rows, summary):
    if (summary['audit_errors'] or summary['programs_expected'] != summary['programs_audited']
            or summary['programs_audited'] != len(rows)):
        raise ValueError('Incomplete stability audit')
    def keyed(items):
        result = {}
        for item in items:
            key = (item['id'], item['source_sha256'])
            if key in result or item['split'] != 'train':
                raise ValueError('Duplicate or held-out stability record')
            result[key] = item
        return result
    candidates, audited = keyed(examples), keyed(rows)
    if candidates.keys() != audited.keys():
        raise ValueError('Stability candidate sets differ')
    if any(candidates[k]['source_kind'] != audited[k]['source_kind'] for k in candidates):
        raise ValueError('Stability source kinds differ')
    return [item for key, item in candidates.items()
            if audited[key]['status'] == 'consistent_under_repeats']
