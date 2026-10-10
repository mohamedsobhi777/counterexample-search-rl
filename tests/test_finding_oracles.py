import runpy
import pytest

oracles = runpy.run_path('scripts/audit_first_sft_findings.py')


def test_compression_checks_bits_within_each_hex_digit():
    assert oracles['compression']('4\n1\n1\n1\n1\n') == ['1']
    assert oracles['compression']('4\nF\nF\nF\nF\n') == ['4']
    assert oracles['compression']('4\n3\n3\nC\nC\n') == ['2']
    with pytest.raises(AssertionError): oracles['compression']('4\nf\nf\nf\nf\n')


def test_box_updates_and_weighted_movement():
    assert oracles['boxes']('2 3\n1 4\n1 3\n1 2\n-1 5\n1 2\n') == ['2', '6']
    with pytest.raises(AssertionError): oracles['boxes']('2 1\n1 1\n1 3\n1 2\n')


def test_other_small_oracles():
    assert oracles['segments']('2\n2\n1 2\n5 6\n2\n1 5\n3 7\n') == ['3', '0']
    assert oracles['cycles']('1\n3 1 7\n') == ['1', '2', '1', '3', '2', '3', '1']
    assert oracles['candles']('4 2') == ['7']
    assert oracles['candles']('6 3') == ['8']
    assert oracles['multiplication']('3') == ['1', '2', '2', '11']
    assert oracles['squares']('5\n0 0\n0 2\n2 0\n2 2\n1 1\n') == ['1']
    with pytest.raises(AssertionError): oracles['squares']('2\n0 0\n0 0\n')


def test_centroid_all_edge_replacements():
    assert oracles['centroids']('3\n1 2\n2 3\n') == ['1', '1', '1']
    assert oracles['centroids']('5\n1 2\n1 3\n1 4\n1 5\n') == ['1', '0', '0', '0', '0']
    with pytest.raises(AssertionError): oracles['centroids']('4\n1 2\n2 3\n3 1\n')


def test_reading_finishes_before_next_reread():
    assert oracles['reading']('5 5 10 5 4') == ['1']
    assert oracles['reading']('12 4 12 4 1') == ['3']
    assert oracles['reading']('15 1 100 0 0') == ['15']


def test_lamps_exhaustive_subsets_and_blocked_origin():
    assert oracles['lamps']('6 2 3\n1 3\n1 2 3\n') == ['6']
    assert oracles['lamps']('4 3 4\n1 2 3\n1 10 100 1000\n') == ['1000']
    assert oracles['lamps']('5 1 5\n0\n3 3 3 3 3\n') == ['-1']
    assert oracles['lamps']('7 4 3\n2 4 5 6\n3 14 15\n') == ['-1']


def test_lamp_endpoint_dp_matches_exhaustive_placement_for_every_small_blockage():
    for n in range(1, 7):
        costs = list(range(n, 0, -1))
        for mask in range(1 << n):
            blocked = {i for i in range(n) if mask & (1 << i)}
            text = f'{n} {len(blocked)} {n}\n'+ ' '.join(map(str, sorted(blocked)))+'\n'+' '.join(map(str, costs))+'\n'
            assert oracles['lamps_dynamic'](n, blocked, costs) == oracles['lamps'](text)
