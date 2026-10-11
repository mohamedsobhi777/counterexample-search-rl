from cexsearch.prophecy_constraints import inspect_prophecy, exhaustive_date_counts, DATES


def test_statement_sample_and_overlapping_dates():
    sample = '777-444---21-12-2013-12-2013-12-2013---444-777\n'
    result = inspect_prophecy(sample)
    assert result['valid'] and result['winners'] == ['13-12-2013']
    assert result['counts'] == exhaustive_date_counts(sample)
    assert result['counts']['13-12-2013'] == 2


def test_observed_missing_and_tied_dates_are_invalid():
    assert inspect_prophecy('32--020120\n')['reason'] == 'no_valid_date'
    result = inspect_prophecy('12-04-2013-12-10-2013-12-14-2013\n')
    assert result['reason'] == 'tied_most_frequent_dates'
    assert result['winners'] == ['12-04-2013', '12-10-2013']


def test_calendar_and_lexical_boundaries():
    assert len(DATES) == 1095
    for text in ['29-02-2013', '31-04-2014', '00-01-2015', '01-13-2015', '01-01-2012', '1-1-2013']:
        assert not inspect_prophecy(text)['valid']
    assert inspect_prophecy('28-02-2013')['valid']
    assert inspect_prophecy('31-12-2015')['valid']
    assert not inspect_prophecy('01-01-2013\n02-01-2013')['valid']
    assert not inspect_prophecy('a01-01-2013')['valid']
    assert not inspect_prophecy('0'*100001)['valid']


def test_two_counting_routes_agree_on_every_date_and_adjacent_pairs():
    # Every valid calendar token plus overlapped/concatenated boundary patterns.
    text = ''.join(sorted(DATES))+'29-02-2013-02-2013-29-02-2013'
    assert inspect_prophecy(text)['counts'] == exhaustive_date_counts(text)
