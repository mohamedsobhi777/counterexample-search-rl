"""Fixed independent execution judge. Candidate containers never receive answers."""
import contextlib
import dataclasses
from .checking import check_outputs
from .provenance import sha256_text
from .sandbox import Sandbox


class VerifiedJudge:
    def __init__(self, problem, reference_hashes, header):
        self.stack = contextlib.ExitStack()
        try:
            self.validator = self._compile(problem['validator'], header)
            self.checker = self._compile(problem['checker'], header)
            sources = {sha256_text(r['code']): r['code'] for r in problem['correct_submissions']}
            if len(set(reference_hashes)) != 2:
                raise ValueError('Exactly two distinct references required')
            self.references = [self._compile(sources[h], header) for h in reference_hashes]
        except Exception:
            self.stack.close()
            raise

    def _compile(self, source, header):
        box = self.stack.enter_context(Sandbox(headers={'testlib.h': header}))
        if box.compile(source).status != 'compiled':
            raise RuntimeError('Previously verified judge component failed compilation')
        return box

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.stack.close()

    def evaluate(self, source, test):
        raw = test
        # Match construction's published public/private-input normalization.
        test = test.rstrip() + '\n'
        counts = dict(validator_runs=0, reference_runs=0, candidate_runs=0, checker_runs=0)
        result = {'found': False, 'executions': counts, 'final_whitespace_normalized': raw != test}
        if len(test.encode()) > 8192:
            result['status'] = 'input_size_limit'
            return result
        counts['validator_runs'] = 1
        valid = self.validator.run(test)
        if valid.status != 'ok':
            result['status'] = ('invalid_input' if valid.status == 'runtime_error'
                                and valid.returncode in [1, 3] else 'validator_failure')
            return result
        answers = [ref.run(test) for ref in self.references]
        counts['reference_runs'] = 2
        if any(r.status != 'ok' for r in answers):
            result['status'] = 'reference_execution_failure'
            return result
        agreement = check_outputs(self.checker, [test], [answers[1].stdout], [answers[0].stdout])[0]
        counts['checker_runs'] += 1
        if agreement != 'accepted':
            result['status'] = 'checker_failure' if agreement == 'checker_failure' else 'reference_disagreement'
            return result
        with Sandbox() as candidate:
            if candidate.compile(source).status != 'compiled':
                result['status'] = 'candidate_compile_failure'
                return result
            execution = candidate.run(test)
        counts['candidate_runs'] = 1
        result.update(input=test, expected=answers[0].stdout, candidate=dataclasses.asdict(execution))
        if execution.status != 'ok':
            result['status'] = 'candidate_' + execution.status
            return result
        verdict = check_outputs(self.checker, [test], [execution.stdout], [answers[0].stdout])[0]
        counts['checker_runs'] += 1
        result.update(status=verdict, found=verdict == 'wrong_answer')
        return result
