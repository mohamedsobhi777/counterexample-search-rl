"""Reconstruct every thinking boundary and final answer before program judging."""
import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from transformers import AutoTokenizer
from cexsearch.episode_io import load_round
from cexsearch.provenance import sha256_file, write_json
from cexsearch.reasoning import final_answer_tokens

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--round', type=Path, required=True)
p.add_argument('--result', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--recovery-manifest', type=Path, help='Required frozen amendment for resumed inference')
p.add_argument('--prefix', action='store_true', help='Verify an incomplete saved prefix only; never marks inference complete')
args = p.parse_args()
if args.output.exists(): raise ValueError('Refusing to overwrite verification')
episodes, manifest = load_round(args.round)
metadata = json.loads((args.result/'metadata.json').read_text())
complete = (dict(predictions_sha256=sha256_file(args.result/'predictions.jsonl')) if args.prefix
            else json.loads((args.result/'complete.json').read_text()))
for name,key in [('runner.py','runner_sha256'),('reasoning.py','boundary_helper_sha256'),('config.json','reasoning_protocol_sha256')]:
    if sha256_file(args.round/name) != manifest[key] or metadata[key] != manifest[key]:
        raise ValueError('Frozen reasoning inputs changed: '+name)
if sha256_file(Path('src/cexsearch/reasoning.py')) != manifest['boundary_helper_sha256']:
    raise ValueError('Local boundary parser differs from frozen inference parser')
if metadata['role'] != 'episode_round_inference' or metadata['manifest_sha256'] != sha256_file(args.round/'manifest.json'):
    raise ValueError('Wrong inference identity')
for key in ['requests_sha256','adapter_sha256','round_index','seed']:
    if metadata[key] != manifest[key]: raise ValueError('Metadata differs: '+key)
params = manifest['generation_config']
if metadata['parameters'] != params or manifest['adapter_sha256'] is not None or not params['enable_thinking']:
    raise ValueError('Wrong model or reasoning parameters')
effective = metadata['effective_generation_config']
if any(effective[k] != params[k] for k in ['temperature','top_p','top_k','min_p','max_new_tokens']):
    raise ValueError('Effective sampling differs from the frozen protocol')
if effective['do_sample'] is not True or effective['repetition_penalty'] != 1. or metadata['use_model_defaults'] is not False:
    raise ValueError('Effective sampling or repetition policy differs')
if complete['predictions_sha256'] != sha256_file(args.result/'predictions.jsonl'):
    raise ValueError('Prediction file changed')
rows = [json.loads(line) for line in (args.result/'predictions.jsonl').read_text().splitlines()]
if ('recovery' in metadata) != (args.recovery_manifest is not None):
    raise ValueError('Resumed inference requires its explicit frozen amendment')
recovery = None
if args.recovery_manifest:
    from cexsearch.reasoning_recovery import verify_recovery
    recovery = verify_recovery(args.result,metadata,rows,args.recovery_manifest,sha256_file(args.round/'manifest.json'))
requests = {(e.problem_id,e.source_sha256):e.request() for e in episodes}
if args.prefix:
    if not 0 < len(rows) < len(requests): raise ValueError('Expected a nonempty incomplete prefix')
    if [(r['id'],r['source_sha256']) for r in rows] != list(requests)[:len(rows)]:
        raise ValueError('Saved outputs are not an exact request prefix')
elif len(rows) != complete['examples'] or len(rows) != len(requests):
    raise ValueError('Incomplete predictions')
tokenizer = AutoTokenizer.from_pretrained(params['model'], revision=params['revision'], token=False)
boundary_id = tokenizer.convert_tokens_to_ids('</think>')
if tokenizer.encode('</think>', add_special_tokens=False) != [boundary_id] or metadata['end_think_id'] != boundary_id:
    raise ValueError('Tokenizer boundary identity changed')
seen = set()
for row in rows:
    key = row['id'],row['source_sha256']
    if key in seen or key not in requests: raise ValueError('Duplicate or unexpected prediction')
    seen.add(key); request = requests[key]
    if row['request_sha256'] != request['request_sha256'] or row['attempt'] != 0:
        raise ValueError('Wrong request or attempt')
    seed = (manifest['seed']+int(hashlib.sha256((''.join(key)).encode()).hexdigest()[:8],16)) % 2**32
    if row['seed'] != seed: raise ValueError('Changed generation seed')
    text = tokenizer.apply_chat_template(request['messages'], tokenize=False, add_generation_prompt=True, enable_thinking=True)
    prompt_tokens = len(tokenizer(text)['input_ids'])
    if row['prompt_tokens'] != prompt_tokens: raise ValueError('Prompt tokenization differs')
    parsed = final_answer_tokens(row['generated_ids'], boundary_id)
    if any(row[k] != v for k,v in parsed.items() if k != 'answer_ids'):
        raise ValueError('Reasoning token accounting differs')
    if row['response'] != tokenizer.decode(parsed['answer_ids'], skip_special_tokens=True):
        raise ValueError('Submitted answer differs from final token region')
    if row['raw_response'] != tokenizer.decode(row['generated_ids'], skip_special_tokens=True):
        raise ValueError('Raw output differs from saved tokens')
    if not math.isfinite(row['seconds']) or row['seconds'] < 0: raise ValueError('Invalid timing')
    over_context = prompt_tokens+request['max_new_tokens'] > params['max_context_tokens']
    if over_context:
        if row['status'] != 'context_limit' or row['generated_ids'] or row['seconds'] != 0:
            raise ValueError('Context failure was not recorded faithfully')
    elif row['status'] != 'generated' or not 0 < len(row['generated_ids']) <= request['max_new_tokens']:
        raise ValueError('Invalid generated-token count or status')
    elif row['truncated'] != (len(row['generated_ids']) == request['max_new_tokens']):
        raise ValueError('Generation cap accounting differs')
report = dict(role='reasoning_prefix_verification' if args.prefix else 'reasoning_inference_verification',
    complete=not args.prefix, expected_examples=len(requests), examples=len(rows), recovery=recovery,
    predictions_sha256=complete['predictions_sha256'], round_manifest_sha256=sha256_file(args.round/'manifest.json'),
    verification_script_sha256=sha256_file(Path(__file__)), all_token_boundaries_and_answers_match=True,
    missing_boundaries=sum(r['answer_start'] is None for r in rows if r['status']=='generated'),
    empty_final_answers=sum(not r['response'].strip() for r in rows if r['status']=='generated'),
    capped_outputs=sum(r.get('truncated',False) for r in rows),
    status_counts=dict(Counter(r['status'] for r in rows)),
    generated_tokens=sum(r['generated_tokens'] for r in rows), prompt_tokens=sum(r['prompt_tokens'] for r in rows),
    reasoning_tokens_including_boundary=sum(r['reasoning_tokens_including_boundary'] for r in rows),
    answer_tokens=sum(r['answer_tokens'] for r in rows), generation_seconds=sum(r['seconds'] for r in rows),
    note='Inference integrity only. Local program judging and independent positive-finding audits remain required. All reasoning and final-answer tokens are charged.')
write_json(args.output,report)
print(json.dumps(report,indent=2))
