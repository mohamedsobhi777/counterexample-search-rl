"""Corrected judge for explicitly reviewed training tasks.

Historical VerifiedJudge and its frozen callers remain unchanged. New protocols
must bind this module, the supplements and the reviewed problem records.
"""
from .judge import VerifiedJudge
from .semantic_guards import check_supplement


class SemanticVerifiedJudge(VerifiedJudge):
    def __init__(self, problem, reference_hashes, header, *, reviewed_problem_ids):
        if problem['id'] not in set(reviewed_problem_ids):
            raise ValueError('Problem absent from semantic review scope')
        self.problem_id = problem['id']
        super().__init__(problem, reference_hashes, header)

    def evaluate(self, source, test):
        normalized = test.rstrip() + '\n'
        # Enforce the byte limit before semantic parsing. The 1311_C review
        # relies on this limit; accepting larger inputs changes its domain.
        if len(normalized.encode()) > 8192:
            return dict(found=False, status='input_size_limit',
                        executions=dict(validator_runs=0, reference_runs=0,
                                        candidate_runs=0, checker_runs=0),
                        final_whitespace_normalized=test != normalized)
        supplement = check_supplement(self.problem_id, normalized)
        if supplement['covered'] and supplement['valid'] is not True:
            return dict(found=False, status='invalid_input', semantic_guard=supplement,
                        executions=dict(validator_runs=0, reference_runs=0,
                                        candidate_runs=0, checker_runs=0),
                        final_whitespace_normalized=test != normalized)
        result = super().evaluate(source, test)
        result['semantic_guard'] = supplement
        return result
