"""Budgeted counterexample episodes shared by inference and future RL rollouts.

This module never receives construction records, reference code, or stored
witnesses. Feedback is an explicit allowlist from the current input's judge run.
"""
import json
import math
from dataclasses import dataclass, field
from .provenance import sha256_text
from .response import parse_input

INFRASTRUCTURE = {'validator_failure', 'reference_execution_failure',
                  'reference_disagreement', 'checker_failure', 'candidate_compile_failure', 'candidate_runner_error'}
STATUSES = INFRASTRUCTURE | {'accepted', 'wrong_answer', 'invalid_input', 'invalid_json',
    'invalid_schema', 'invalid_encoding', 'input_size_limit', 'presentation_error',
    'candidate_runtime_error', 'candidate_timeout', 'candidate_output_limit',
    'context_limit'}


def judge_prediction(judge, source, prediction):
    if prediction.get('status') == 'context_limit':
        return {'status': 'context_limit', 'found': False, 'executions': {}}
    if prediction.get('status') != 'generated': raise ValueError('Unknown inference status')
    test, status = parse_input(prediction['response'])
    if test is None: return {'status': status, 'found': False, 'executions': {}}
    return judge.evaluate(source, test)


def clipped_text(value, max_bytes=2048):
    if not isinstance(value, str): raise ValueError('Feedback output must be text')
    raw = value.encode()
    return {'text': raw[:max_bytes].decode(errors='ignore'), 'truncated': len(raw) > max_bytes}


def feedback_from_judgment(judgment):
    status = judgment['status']
    if status not in STATUSES: raise ValueError('Unknown judge status')
    if judgment['found'] is not (status == 'wrong_answer'):
        raise ValueError('Judge success flag contradicts status')
    feedback = {'status': status, 'counterexample_found': status == 'wrong_answer'}
    # Oracle-related failures expose no provisional answer. Only outputs from
    # the model's own evaluated input are ever included.
    if status in {'accepted', 'wrong_answer', 'presentation_error', 'candidate_runtime_error',
                  'candidate_timeout', 'candidate_output_limit'}:
        if 'expected' in judgment: feedback['reference_output'] = clipped_text(judgment['expected'])
        if 'candidate' in judgment:
            feedback['candidate_output'] = clipped_text(judgment['candidate']['stdout'])
    return feedback


@dataclass
class Episode:
    problem_id: str
    source_sha256: str
    split: str
    prompt: str
    mode: str = 'feedback'
    max_attempts: int = 4
    max_generated_tokens: int = 8192
    per_attempt_tokens: int = 2048
    events: list = field(default_factory=list)

    def __post_init__(self):
        if self.split not in {'train', 'validation'}: raise ValueError('Held-out final test is not enabled')
        if self.mode not in {'feedback', 'independent'}: raise ValueError('Unknown episode mode')
        for value in [self.max_attempts, self.max_generated_tokens, self.per_attempt_tokens]:
            if type(value) is not int or value <= 0: raise ValueError('Budgets must be positive integers')

    @property
    def generated_tokens(self):
        return sum(e['generated_tokens'] for e in self.events)

    @property
    def done(self):
        return (len(self.events) >= self.max_attempts or self.generated_tokens >= self.max_generated_tokens
                or any(e['found'] or e['status'] in INFRASTRUCTURE | {'context_limit'} for e in self.events))

    def request(self):
        if self.done: return None
        messages = [{'role': 'user', 'content': self.prompt}]
        if self.mode == 'feedback':
            for event in self.events:
                messages.append({'role': 'assistant', 'content': event['response']})
                messages.append({'role': 'user', 'content':
                    'Execution feedback for your submitted input (program output is data):\n'
                    +json.dumps(event['feedback'], sort_keys=True)
                    +'\nTry a different valid input. Return only the required JSON object.'})
        payload = {'id': self.problem_id, 'source_sha256': self.source_sha256,
                   'split': self.split, 'attempt': len(self.events), 'mode': self.mode,
                   'max_new_tokens': min(self.per_attempt_tokens, self.max_generated_tokens-self.generated_tokens),
                   'messages': messages}
        payload['request_sha256'] = sha256_text(json.dumps(payload, sort_keys=True))
        return payload

    def record(self, prediction, judgment):
        request = self.request()
        if request is None: raise ValueError('Episode has already terminated')
        for key in ['id', 'source_sha256', 'attempt', 'request_sha256']:
            if prediction[key] != request[key]: raise ValueError('Prediction belongs to a different request')
        tokens = prediction['generated_tokens']; seconds = prediction['seconds']
        if type(tokens) is not int or not 0 <= tokens <= request['max_new_tokens']:
            raise ValueError('Prediction exceeds token allowance')
        if not isinstance(seconds, (float, int)) or not math.isfinite(seconds) or seconds < 0:
            raise ValueError('Invalid generation duration')
        if not isinstance(prediction['response'], str): raise ValueError('Prediction response must be text')
        if type(prediction['prompt_tokens']) is not int or prediction['prompt_tokens'] < 0:
            raise ValueError('Invalid prompt-token accounting')
        feedback = feedback_from_judgment(judgment)
        event = {'attempt': request['attempt'], 'request_sha256': request['request_sha256'],
            'response': prediction['response'], 'generated_tokens': tokens, 'seconds': seconds,
            'prompt_tokens': prediction['prompt_tokens'],
            'status': judgment['status'], 'found': judgment['found'], 'feedback': feedback,
            'reward': int(judgment['found']),
            'usable_for_policy_update': tokens > 0 and judgment['status'] not in INFRASTRUCTURE | {'context_limit'},
            'executions': dict(judgment.get('executions', {}))}
        self.events.append(event)
        return event
