import pytest
from cexsearch.judge import VerifiedJudge
from cexsearch.semantic_judge import SemanticVerifiedJudge


@pytest.mark.parametrize('ident,text',[
    ('260_B','32--020120\n'),('260_B','01-01-2013-02-01-2013\n'),
    ('1236_A','2\n0 0 0\n1 2 0\n'),('1506_F','1\n2\n2 2\n1 2\n'),
    ('331_D2','0 1001\n1\n0 0 U 0\n'),('147_B','301 0\n')])
def test_semantic_rejection_never_calls_execution_judge(monkeypatch,ident,text):
    monkeypatch.setattr(VerifiedJudge,'__init__',lambda *args:None)
    def forbidden(*args): raise AssertionError('Invalid input reached execution judge')
    monkeypatch.setattr(VerifiedJudge,'evaluate',forbidden)
    judge=SemanticVerifiedJudge({'id':ident},[], '',reviewed_problem_ids=[ident])
    result=judge.evaluate('candidate',text)
    assert result['status']=='invalid_input' and not result['found']
    assert all(n==0 for n in result['executions'].values())


@pytest.mark.parametrize('ident,text',[('260_B','01-01-2013\n'),('1236_A','1\n0 50 100\n'),('1007_E','1 1 1\n0 0 0\n')])
def test_valid_supplement_still_requires_original_judge(monkeypatch,ident,text):
    calls=[]
    monkeypatch.setattr(VerifiedJudge,'__init__',lambda *args:None)
    def evaluate(self,source,input_text):
        calls.append((source,input_text)); return dict(found=False,status='validator_failure')
    monkeypatch.setattr(VerifiedJudge,'evaluate',evaluate)
    judge=SemanticVerifiedJudge({'id':ident},[], '',reviewed_problem_ids=[ident])
    result=judge.evaluate('candidate',text)
    assert calls==[('candidate',text)] and result['status']=='validator_failure'
    assert result['semantic_guard']['covered']==(ident!='1007_E')


def test_unreviewed_problem_rejected_before_compilation(monkeypatch):
    def forbidden(*args): raise AssertionError('Compilation started')
    monkeypatch.setattr(VerifiedJudge,'__init__',forbidden)
    with pytest.raises(ValueError,match='review scope'):
        SemanticVerifiedJudge({'id':'unreviewed'},[], '',reviewed_problem_ids=['260_B'])


def test_size_limit_precedes_semantic_parsing(monkeypatch):
    monkeypatch.setattr(VerifiedJudge,'__init__',lambda *args:None)
    monkeypatch.setattr('cexsearch.semantic_judge.check_supplement',lambda *args:pytest.fail('Parsed oversized input'))
    judge=SemanticVerifiedJudge({'id':'260_B'},[], '',reviewed_problem_ids=['260_B'])
    assert judge.evaluate('source','0'*8192)['status']=='input_size_limit'
