import runpy
import pytest

oracles = runpy.run_path('scripts/audit_first_sft_findings.py')


def test_single_positive_bit_sequence_cannot_become_zero():
    for value in [1, 1099511627775, 10**18]:
        assert oracles['bit_rearrangements'](f'1\n{value}\n') == ['0']
    with pytest.raises(AssertionError): oracles['bit_rearrangements']('1\n0\n')


def test_toy_train_literal_simulation_and_loading_order():
    assert oracles['toy_train']('5 7\n2 4\n5 1\n2 3\n3 4\n4 1\n5 3\n3 5\n') == ['10','9','10','10','9']
    assert oracles['toy_train']('2 3\n1 2\n1 2\n1 2\n') == ['5','6']
    # Loading the farther destination first beats loading the nearer one first.
    assert oracles['toy_train']('3 2\n1 2\n1 3\n') == ['4','6','5']
    with pytest.raises(AssertionError): oracles['toy_train']('2 1\n1 1\n')


def test_prize_assignments_examples_midpoint_and_constraints():
    assert oracles['prizes']('3\n2 3 9\n') == ['8']
    assert oracles['prizes']('2\n2 999995\n') == ['5']
    assert oracles['prizes']('1\n500000\n') == ['499999']
    assert oracles['prizes']('1\n500001\n') == ['499999']
    with pytest.raises(AssertionError): oracles['prizes']('2\n3 2\n')
    with pytest.raises(AssertionError): oracles['prizes']('1\n1000000\n')


def test_garden_examples_order_and_solvability():
    assert oracles['garden']('3 6\n2 3 5\n') == ['2']
    assert oracles['garden']('6 7\n1 2 3 4 5 6\n') == ['7']
    assert oracles['garden']('2 2\n2 1\n') == ['1']
    assert oracles['garden']('2 2\n1 2\n') == ['1']
    with pytest.raises(AssertionError): oracles['garden']('2 7\n2 3\n')


def test_exhaustive_bit_arrangements_match_statement_examples():
    assert oracles['bit_rearrangements']('3\n6 7 14\n') == ['2']
    assert oracles['bit_rearrangements']('4\n1 2 1 16\n') == ['4']
    assert oracles['bit_rearrangements']('5\n1 2 4 8 16\n') == ['6']
    assert oracles['bit_rearrangements']('2\n7 1\n') == ['0']
    assert oracles['bit_rearrangements']('3\n3 1 2\n') == ['2']
    with pytest.raises(AssertionError): oracles['bit_rearrangements']('1\n0\n')


def test_digit_shuffle_order_lengths_and_modulus():
    for x, y, expected in [(1111, 2222, 12121212), (7777, 888, 7787878),
                            (33, 44444, 4443434), (555, 6, 5556), (111, 2222, 2121212)]:
        assert oracles['shuffle_digits'](x, y) == expected
    assert oracles['submarine']('3\n12 3 45\n') == ['12330']
    assert oracles['submarine']('2\n123 456\n') == ['1115598']
    assert oracles['submarine']('1\n123456789\n') == [str(112233445566778899 % 998_244_353)]
    with pytest.raises(AssertionError): oracles['submarine']('1\n1000000001\n')


def test_exhaustive_table_flips():
    assert oracles['table_flips']('3 4\n0110\n1010\n0111\n') == ['2']
    assert oracles['table_flips']('3 4\n0100\n1111\n0000\n') == ['1']
    assert oracles['table_flips']('2 2\n00\n01\n') == ['1']
    assert oracles['table_flips']('2 2\n01\n10\n') == ['0']
    assert oracles['table_flips']('1 4\n1011\n') == ['0']
    with pytest.raises(AssertionError): oracles['table_flips']('1 3\n012\n')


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


def test_wizard_game_powers_sample_and_terminal_states():
    assert oracles['wizard_game']('4\n10 21\n31 10\n0 1\n10 30\n') == ['First','Second','Second','First']
    assert oracles['wizard_game']('4\n2 7\n7 2\n0 0\n1 100\n') == ['First','First','Second','First']
    # Subtracting arbitrary multiples would incorrectly make (10,31) winning.
    with pytest.raises(AssertionError): oracles['wizard_game']('1\n-1 2\n')
    with pytest.raises(AssertionError): oracles['wizard_game']('2\n1 2\n')


def test_bit_weight_dp_matches_explicit_arrangements_exhaustively():
    import itertools
    for n in range(1,5):
        for counts in itertools.product(range(1,4),repeat=n):
            values=[(1 << c)-1 for c in counts]
            test=str(n)+'\n'+' '.join(map(str,values))+'\n'
            assert [str(oracles['bit_count_dp'](counts))] == oracles['bit_rearrangements'](test)
    assert oracles['bit_count_dp']([60,60,60]) == 3
    assert oracles['bit_rearrangements']('5\n1 1000000000000000000 1 1000000000000000000 1\n') == ['2']


def test_euler_walk_matches_exhaustive_lexicographic_search():
    for n in range(2,5):
        length=n*(n-1)+1
        assert list(map(str,oracles['lexicographic_euler_walk'](n))) == oracles['cycles'](f'1\n{n} 1 {length}\n')
    path=oracles['lexicographic_euler_walk'](38)
    assert set(zip(path,path[1:])) == {(a,b) for a in range(1,39) for b in range(1,39) if a!=b}
    assert oracles['cycles']('1\n38 948 963\n') == list(map(str,path[947:963]))


def test_large_bounded_toy_train_single_delivery():
    result=oracles['toy_train']('1000 1\n324 833\n')
    assert len(result)==1000
    assert [result[i] for i in [0,323,324,999]] == ['832','509','1508','833']


def test_remembering_certificates_certificate_and_constraints():
    assert oracles['remembering_certificates']('3 3\nabc\nada\nssa\n1 1 1\n1 1 1\n1 1 1\n') == ['0']
    assert oracles['remembering_certificates']('1 1\na\n1000000\n') == ['0']
    assert oracles['remembering_certificates']('2 1\na\na\n1\n1\n') == ['1']
    with pytest.raises(AssertionError): oracles['remembering_certificates']('1 1\na\n-1\n')


def test_remembering_identical_rows_and_single_column_certificates():
    assert oracles['remembering_certificates']('3 3\naaa\naaa\naaa\n1 100 100\n100 1 100\n100 100 1\n') == ['3']
    assert oracles['remembering_certificates']('4 1\na\na\nb\nb\n7\n3\n2\n5\n') == ['5']
    assert oracles['remembering_certificates']('4 5\nabcde\nabcde\nabcde\nabcde\n1 1 1 1 1\n1 1 1 1 1\n1 1 1 1 1\n1 1 1 1 1\n') == ['3']
    assert oracles['table_flips']('20 1\n'+'1\n'*20) == ['0']


def test_centroid_cut_search_matches_all_rewirings_on_small_trees():
    graphs=[(4,{(0,1),(0,2),(0,3)}),(5,{(0,1),(1,2),(2,3),(3,4)}),
            (6,{(0,1),(1,2),(1,3),(3,4),(3,5)})]
    for n,edges in graphs:
        text=str(n)+'\n'+''.join(f'{a+1} {b+1}\n' for a,b in sorted(edges))
        assert list(map(str,oracles['centroid_cut_enumeration'](n,edges))) == oracles['centroids'](text)
    assert oracles['centroid_cut_enumeration'](1000,{(0,i) for i in range(1,1000)}) == [1]+[0]*999
    with pytest.raises(AssertionError):oracles['centroid_cut_enumeration'](4,{(0,1),(1,2),(0,2)})


def test_prize_split_scan_matches_every_assignment():
    import itertools
    for n in range(1,5):
        for positions in itertools.combinations([2,3,499999,500000,500001,999998],n):
            text=str(n)+'\n'+' '.join(map(str,positions))+'\n'
            assert [str(oracles['prize_split_scan'](positions))] == oracles['prizes'](text)
    assert oracles['lamps']('100000 0 2\n\n5 7\n') == ['350000']


def test_deja_vu_literal_walks_and_length_convention():
    sample='6 6\n1 2 2 1 2\n2 3 1 3\n3 4 2 4 5\n4 5 0\n5 3 1 3\n6 1 1 6\n'
    assert oracles['deja_vu_walks'](sample) == ['1','2','1']*4
    assert oracles['deja_vu_walks']('2 1\n1 2 2 1 2\n') == ['1','0','0','0']
    assert oracles['deja_vu_walks']('1 0\n') == ['0','0']
    with pytest.raises(AssertionError): oracles['deja_vu_walks']('3 2\n1 2 0\n2 1 0\n')


def test_wizard_quotient_characterization_matches_exhaustive_games():
    pairs=[(a,b) for a in range(61) for b in range(61)]
    for start in range(0,len(pairs),100):
        batch=pairs[start:start+100]
        text=str(len(batch))+'\n'+''.join(f'{a} {b}\n' for a,b in batch)
        expected=oracles['wizard_game'](text)
        assert expected==['First' if oracles['wizard_quotient_game'](a,b) else 'Second' for a,b in batch]
    assert oracles['wizard_game']('3\n0 1000000000000000000\n1 1000000000000000000\n1000000000000000000 1000000000000000000\n') == ['Second','First','First']
