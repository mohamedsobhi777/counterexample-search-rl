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
