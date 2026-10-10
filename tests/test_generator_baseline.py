import pytest
from cexsearch.generator_baseline import instrument, schedule


def test_complete_cycles_and_duplicates():
    text='./gen -n 1\n./gen -n 2\n./gen -n 1\n# comment\n./gen -n 3'
    a=schedule(text,'task',10,8)
    assert a==schedule(text,'task',10,8)
    assert a['settings']==[['-n','1'],['-n','2'],['-n','3']]
    for start in [0,3]:
        assert sorted(p['setting_index'] for p in a['proposals'][start:start+3])==[0,1,2]
    assert len({p['seed'] for p in a['proposals']})==8
    assert a!=schedule(text,'other',10,8)


def test_instrumentation_consumes_seed_after_registration():
    source='int main(int argc,char* argv[]) { registerGen(argc, argv, 1); return 0; }'
    out=instrument(source)
    assert out==source.replace('registerGen(argc, argv, 1);',
        'registerGen(argc, argv, 1);\n    rnd.setSeed(opt<long long>("cex_seed"));')
    for invalid in [source+source, 'return 0;', out]:
        with pytest.raises(ValueError):instrument(invalid)


def test_shell_and_seed_collisions():
    result=schedule('./gen -n 1\n./gen -n 2 | cat', 'task',10,4)
    assert len(result['unsupported_lines'])==1
    assert len(result['settings'])==1
    for text in ['./gen -cex_seed 5','# nothing']:
        with pytest.raises(ValueError):schedule(text,'task',10,4)
