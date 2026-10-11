"""Prepare validation inputs only from the verified corrected final checkpoint."""
import argparse,json,shutil,tarfile
from pathlib import Path
from cexsearch.episode_io import load_round
from cexsearch.provenance import sha256_file,write_json,git_state

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--verification',type=Path,required=True)
p.add_argument('--adapter',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
if a.output.exists():raise ValueError('Refusing to overwrite validation inputs')
protocol_path=Path('configs/sft-semantic-validation-v2.json');protocol=json.loads(protocol_path.read_text())
v=json.loads(a.verification.read_text())
if v['role']!='corrected_sft_verified' or v['completion']['optimizer_steps']!=330 or v['completion']['epoch']!=3.0:
    raise ValueError('Only verified corrected final checkpoint allowed')
if v['verifier_sha256']!=protocol['training_verifier_sha256'] or not v['exact_gpu_tokenization'] or not v['exact_exposure']:
    raise ValueError('Missing final training verification')
if sha256_file(a.adapter/'adapter_model.safetensors')!=v['completion']['adapter_sha256']:
    raise ValueError('Checkpoint differs from verification')
config=Path('configs/sft-human-semantic-v2.json')
if sha256_file(config)!=protocol['training_config_sha256'] or json.loads(config.read_text())!=v['training_report']['config']:
    raise ValueError('Different training recipe')
source=Path(protocol['source_round']);episodes,manifest=load_round(source)
for name in ['manifest','requests','states']:
    if sha256_file(source/(name+'.json'))!=protocol['source_'+name+'_sha256']:raise ValueError('Frozen validation input changed')
if len(episodes)!=112 or len({e.problem_id for e in episodes})!=19:raise ValueError('Validation cohort changed')
if sha256_file(Path('scripts/colab/infer_episode_round.py'))!=protocol['inference_script_sha256']:raise ValueError('Inference code changed')
if sha256_file(Path('scripts/advance_episodes.py'))!=protocol['judge_script_sha256']:raise ValueError('Judge code changed')
a.output.mkdir(parents=True)
for name in ['states.json','requests.json']:shutil.copyfile(source/name,a.output/name)
manifest.update(git=git_state(),parent_validation_manifest_sha256=protocol['source_manifest_sha256'],adapter_sha256=v['completion']['adapter_sha256'],corrected_training_verification_sha256=sha256_file(a.verification),corrected_validation_protocol_sha256=sha256_file(protocol_path))
write_json(a.output/'manifest.json',manifest)
write_json(a.output/'run.json',dict(output_name='semantic-sft-round000-result',adapter_path='/content/icips-sft/result/adapter'))
shutil.copyfile('scripts/colab/infer_episode_round.py',a.output/'infer_episode_round.py')
files={p.name:sha256_file(p) for p in a.output.iterdir() if p.name!='states.json'}
write_json(a.output/'inference-input-receipt.json',dict(role='corrected_sft_validation_input_receipt',files_sha256=files,protocol_sha256=sha256_file(protocol_path),adapter_sha256=v['completion']['adapter_sha256'],preparer_sha256=sha256_file(Path(__file__))))
with tarfile.open(a.output/'inference-input.tar.gz','w:gz') as tar:
    for name in ['manifest.json','requests.json','run.json','infer_episode_round.py','inference-input-receipt.json']:
        tar.add(a.output/name,arcname=name)
print('Prepared112 validation requests; independent execution judging remains local')
