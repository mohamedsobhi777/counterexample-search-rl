"""Audit completed training pools against every held-out source, without execution."""
import argparse
import json
from pathlib import Path
from cexsearch.overlap import heldout_source_hashes, hash_set_digest
from cexsearch.provenance import sha256_file, sha256_text, write_json

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--pool',type=Path,action='append',required=True)
p.add_argument('--output',type=Path,required=True)
args=p.parse_args()
manifest_path=Path('configs/problem-splits-v1.json')
hashes=heldout_source_hashes(json.loads(manifest_path.read_text()))
hits=[];checked=0;inputs={}
for pool in args.pool:
    summary=json.loads((pool/'summary.json').read_text())
    metadata=json.loads((pool/'metadata.json').read_text())
    if metadata['split']!='train' or summary['problems_attempted']!=len(metadata['selected_ids']):
        raise ValueError('Only complete training pools can be audited')
    for path in pool.glob('*-records.json'):
        inputs[str(path)]=sha256_file(path)
        for record in json.loads(path.read_text()):
            if record['split']!='train' or sha256_text(record['source'])!=record['source_sha256']:
                raise ValueError('Training source provenance mismatch')
            checked+=1
            if record['source_sha256'] in hashes or hashes.intersection(record['reference_hashes']):
                hits.append({'id':record['id'],'source_sha256':record['source_sha256'],'source_kind':record['source_kind']})
write_json(args.output,{'role':'generated_source_overlap_audit','records_checked':checked,
    'heldout_source_hashes':len(hashes),'heldout_hashes_digest':hash_set_digest(hashes),
    'split_manifest_sha256':sha256_file(manifest_path),'input_files_sha256':inputs,'hits':hits,
    'note':'Exact source hashes only; no held-out programs executed. Near duplicates and pretraining contamination remain possible.'})
print('Checked',checked,'records against',len(hashes),'held-out hashes; hits:',len(hits))
