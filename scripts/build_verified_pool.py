"""Build witness-verified, sample-passing bug records on train or validation.

All external programs (including validators/generators) execute in isolated containers.
Reports include every attempted task and exclusion. Held-out construction (validation,
and test once configs/test-construction-v1.json authorizes it) supports human sources only
and preserves split labels.
"""
import argparse,collections,concurrent.futures,contextlib,dataclasses,json,random,shlex,time,subprocess
from pathlib import Path
from cexsearch.checking import check_outputs
from cexsearch.generator_commands import parse_generator_command
from cexsearch.provenance import git_state,sha256_file,sha256_text,write_json
from cexsearch.sandbox import Sandbox
from cexsearch.overlap import heldout_source_hashes,hash_set_digest

parser=argparse.ArgumentParser()
parser.add_argument('--problem-limit',type=int,default=12)
parser.add_argument('--problem-offset',type=int,default=0)
parser.add_argument('--split',choices=['train','validation','test'],default='train')
parser.add_argument('--scan-candidates',type=int,default=40)
parser.add_argument('--max-bugs',type=int,default=6)
parser.add_argument('--workers',type=int,default=3)
parser.add_argument('--output',default='outputs/verified-pool-v1')
parser.add_argument('--source-kind',choices=['human','synthetic_mutation','model_generated'],default='human')
parser.add_argument('--source-proposals',type=Path)
parser.add_argument('--generator-commands-manifest',type=Path)
args=parser.parse_args()
if args.split=='test' and not json.loads(Path('configs/test-construction-v1.json').read_text())['construction_authorized']:parser.error('Test construction is not authorized')
if args.problem_offset<0 or min(args.problem_limit,args.scan_candidates,args.max_bugs,args.workers)<1:
 parser.error('Offset must be nonnegative and all budgets must be positive')
if (args.source_kind=='human') != (args.source_proposals is None):parser.error('Nonhuman sources require --source-proposals; human sources forbid it')
if args.split!='train' and args.source_kind!='human':parser.error('Validation construction only supports human sources')
if args.generator_commands_manifest and args.split!='train':parser.error('Frozen command manifests currently support training only')
output=Path(args.output);output.mkdir(parents=True,exist_ok=False)
manifest=json.loads(Path('configs/problem-splits-v1.json').read_text())
quarantine_path=Path('reports/pool-overlap-audit.json')
if not quarantine_path.exists():raise RuntimeError('Run the cross-split source audit before construction')
quarantined=set(json.loads(quarantine_path.read_text())['cross_split_occurrences'])
heldout_hashes=heldout_source_hashes(manifest) if args.split=='train' else set()
quarantined.update(heldout_hashes)
selected=sorted([r for r in manifest if r['split']==args.split],key=lambda r:r['id'])[args.problem_offset:args.problem_offset+args.problem_limit]
if not selected:raise ValueError('No problems selected')
header_path=Path('data/dependencies/testlib/testlib.h')
ccconfig=json.loads(Path('configs/ccplus.json').read_text())
if sha256_file(header_path)!=ccconfig['testlib_sha256']:raise RuntimeError('Testlib hash mismatch')
header=header_path.read_text()
command_bank=json.loads(args.generator_commands_manifest.read_text())['problems'] if args.generator_commands_manifest else None
run_config={key:str(value) if isinstance(value,Path) else value for key,value in vars(args).items()}
write_json(output/'metadata.json',{'git':git_state(),'config':run_config,'selected_ids':[r['id'] for r in selected],
 'generator_commands_sha256':sha256_file(args.generator_commands_manifest) if args.generator_commands_manifest else None,
 'heldout_source_hashes_digest':hash_set_digest(heldout_hashes) if args.split=='train' else None,
 'testlib_sha256':sha256_file(header_path),'docker_image':subprocess.check_output(['docker','image','inspect','cexsearch-runner:pilot','--format','{{.Id}}'],text=True).strip(),'start_unix':time.time(),'split':args.split})


def cpp(s):return 'c++' in s['language'].lower() or s['language'].lower()=='cpp'

def unique_sources(sources):
 seen=set()
 for source in sources:
  h=sha256_text(source['code'])
  if cpp(source) and h not in seen:seen.add(h);yield h,source['code']

def build(meta):
 path=Path('data/pool')/(meta['id']+'.json')
 if sha256_file(path)!=meta['record_sha256']:raise RuntimeError('Problem record hash mismatch')
 r=json.loads(path.read_text());id=r['id']
 if r['split']!=args.split:raise RuntimeError('Problem partition mismatch')
 report={'id':id,'status':'in_progress','counts':collections.Counter(),'bugs':[],'split':args.split}
 def finish(status):
  report['status']=status;report['counts']=dict(report['counts']);write_json(output/(id+'.json'),report)
  return report
 with contextlib.ExitStack() as stack:
  def program(code,kind):
   box=stack.enter_context(Sandbox(headers={'testlib.h':header}))
   compilation=box.compile(code)
   if compilation.status!='compiled':report['counts'][kind+'_compile_failure']+=1;return None
   return box
  validator=program(r['validator'],'validator');checker=program(r['checker'],'checker');generator=program(r['generator'],'generator')
  if not all([validator,checker,generator]):return finish('component_compile_failure')
  # Canonicalize final whitespace only. Preserve internal formatting.
  public=[x.rstrip()+'\n' for x in r['original_public_tests']['input']]
  expected_public=r['original_public_tests']['output']
  if not public:return finish('no_public_examples')
  public_valid=validator.run_many(public)
  if any(v.status!='ok' for v in public_valid):return finish('public_validator_rejection')
  probes=validator.run_many(['',public[0]+'INVALID_TRAILING_TOKEN\n'])
  if any(v.status=='ok' for v in probes):return finish('validator_negative_probe_accepted')
  if any(v.status!='runtime_error' or v.returncode not in [1,3] for v in probes):return finish('validator_negative_probe_failure')
  # Choose at least two distinct accepted sources; exact label conflicts quarantined.
  correct=list(unique_sources(r['correct_submissions']));incorrect=list(unique_sources(r['incorrect_submissions']))
  conflict=({h for h,_ in correct}&{h for h,_ in incorrect}) | quarantined
  report['counts']['conflicting_sources']=len(({h for h,_ in correct}|{h for h,_ in incorrect}) & conflict)
  lineage={}
  if args.source_proposals is not None:
   proposal_path=args.source_proposals/(id+'.json')
   if not proposal_path.exists():return finish('no_source_proposals')
   proposed=json.loads(proposal_path.read_text())
   for proposal in proposed:
    if proposal['id']!=id or proposal['split']!='train' or proposal['source_kind']!=args.source_kind:
     raise ValueError('Proposal provenance mismatch')
    if sha256_text(proposal['source'])!=proposal['source_sha256']:raise ValueError('Proposal hash mismatch')
    if proposal['parent_sha256'] not in {h for h,_ in correct}:raise ValueError('Unknown reference parent')
    lineage[proposal['source_sha256']]=proposal
   incorrect=[(h,p['source']) for h,p in lineage.items()]
  refs=[]
  for h,code in correct[:10]:
   if h in conflict:continue
   box=program(code,'reference')
   if box is None:continue
   vals=box.run_many(public)
   if any(v.status!='ok' for v in vals):continue
   if any(x!='accepted' for x in check_outputs(checker,public,[v.stdout for v in vals],expected_public)):continue
   refs.append((h,box))
   if len(refs)==2:break
  if len(refs)<2:return finish('insufficient_references')
  report['reference_hashes']=[h for h,_ in refs]
  commands=[]
  for line in r['generator_cmd'].splitlines():
   command,status=parse_generator_command(line)
   if status=='empty':continue
   if status=='unsupported':report['counts']['unsupported_generator_command']+=1;continue
   commands.append(command)
  if command_bank is not None:
   entry=command_bank[id]
   if entry['record_sha256']!=meta['record_sha256']:raise ValueError('Frozen command record hash mismatch')
   if any(not isinstance(cmd,list) or any(not isinstance(arg,str) for arg in cmd) for cmd in entry['commands']):
    raise ValueError('Frozen command arguments must be lists of strings')
   commands=[list(command) for command in entry['commands']]
  # This initial construction pass uses up to eight published generator settings.
  random.Random(20261010).shuffle(commands);commands=commands[:8]
  generated=generator.run_many(['']*len(commands),args=commands,output_limit=262144)
  inputs=[x.stdout for x in generated if x.status=='ok' and len(x.stdout)<=8192]
  # Hidden tests establish eligibility; they are never exported to inference prompts.
  extras=r['original_private_tests']['input']+r['original_generated_tests']['input']
  extras=[x.rstrip()+'\n' for x in extras if len(x)<=8192]
  random.Random(20261010).shuffle(extras);inputs+=extras[:24]
  inputs=list(dict.fromkeys(inputs))[:32]
  if not inputs:return finish('no_candidate_inputs')
  vals=validator.run_many(inputs)
  report['counts']['invalid_candidate_inputs']=sum(x.status!='ok' for x in vals)
  inputs=[t for t,v in zip(inputs,vals) if v.status=='ok']
  if not inputs:return finish('no_valid_inputs')
  answers=[ref.run_many(inputs) for _,ref in refs]
  keep=[]
  for i in range(len(inputs)):
   if any(a[i].status!='ok' for a in answers):report['counts']['reference_execution_failure']+=1
   else:keep.append(i)
  agreed=check_outputs(checker,[inputs[i] for i in keep],[answers[1][i].stdout for i in keep],[answers[0][i].stdout for i in keep])
  if any(x!='accepted' for x in agreed):return finish('reference_disagreement')
  tests=[inputs[i] for i in keep];expected=[answers[0][i].stdout for i in keep]
  if not tests:return finish('no_reference_outputs')
  report['counts']['verified_inputs']=len(tests)
  random.Random(20261010).shuffle(incorrect)
  retained=[]
  for h,code in incorrect[:args.scan_candidates]:
   report['counts']['candidates_considered']+=1
   if h in conflict:continue
   # Candidate sandboxes have shorter lifetimes than the reference pool.
   with Sandbox() as box:
    if box.compile(code).status!='compiled':report['counts']['candidate_compile_failure']+=1;continue
    vals=box.run_many(public)
    if any(v.status!='ok' for v in vals):report['counts']['public_execution_failure']+=1;continue
    if any(x!='accepted' for x in check_outputs(checker,public,[v.stdout for v in vals],expected_public)):
     report['counts']['public_wrong_answer']+=1;continue
    report['counts']['sample_passing_candidates']+=1
    vals=box.run_many(tests)
    runnable=[i for i,v in enumerate(vals) if v.status=='ok']
    verdicts=check_outputs(checker,[tests[i] for i in runnable],[vals[i].stdout for i in runnable],[expected[i] for i in runnable])
    if 'checker_failure' in verdicts:return finish('candidate_checker_failure')
    witnesses=[i for i,v in zip(runnable,verdicts) if v=='wrong_answer']
    if not witnesses:report['counts']['no_wrong_answer_witness']+=1;continue
    i=min(witnesses,key=lambda i:len(tests[i]))
    record={'id':id,'source_sha256':h,'source':code,'source_kind':args.source_kind,'statement':r['description'],
      'input':tests[i],'expected':expected[i],'actual':vals[i].stdout,'split':args.split,
      'validator_sha256':meta['validator_sha256'],'reference_hashes':report['reference_hashes']}
    if h in lineage:record['lineage']={k:v for k,v in lineage[h].items() if k!='source'}
    retained.append(record);report['bugs'].append({'source_sha256':h,'witness_bytes':len(tests[i].encode())})
    if len(retained)>=args.max_bugs:break
  write_json(output/(id+'-records.json'),retained)
  return finish('verified' if retained else 'no_retained_bugs')

with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
 futures={executor.submit(build,r):r['id'] for r in selected}
 reports=[]
 for future in concurrent.futures.as_completed(futures):
  id=futures[future]
  try:report=future.result()
  except Exception as e:
   report={'id':id,'status':'infrastructure_failure','error':str(e),'bugs':[],'counts':{}}
   write_json(output/(id+'.json'),report)
  reports.append(report);print(id,report['status'],len(report['bugs']),flush=True)
summary={'role':{'train':'training_pool_construction','validation':'validation_pool_construction','test':'test_pool_construction'}[args.split],'problems_attempted':len(reports),
 'status_counts':dict(collections.Counter(r['status'] for r in reports)),
 'source_kind':args.source_kind,'retained_bugs':sum(len(r['bugs']) for r in reports),
 'counts':dict(sum((collections.Counter(r['counts']) for r in reports),collections.Counter()))}
write_json(output/'summary.json',summary);print(json.dumps(summary,indent=2))
