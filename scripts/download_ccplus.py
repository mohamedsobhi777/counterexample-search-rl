"""Download authors' pinned default release, without materialized test bundles."""
import json
from pathlib import Path
from huggingface_hub import snapshot_download
config=json.loads(Path('configs/ccplus.json').read_text())
print(snapshot_download(config['dataset'],repo_type='dataset',revision=config['revision'],
    allow_patterns=['part-*.parquet','README.md','LICENSE'],local_dir='data/ccplus',max_workers=4),flush=True)

import hashlib,urllib.request
header=Path('data/dependencies/testlib/testlib.h')
header.parent.mkdir(parents=True,exist_ok=True)
url='https://raw.githubusercontent.com/MikeMirzayanov/testlib/'+config['testlib_revision']+'/testlib.h'
if not header.exists():
    with urllib.request.urlopen(url,timeout=30) as response:header.write_bytes(response.read())
if hashlib.sha256(header.read_bytes()).hexdigest()!=config['testlib_sha256']:
    raise RuntimeError('Testlib header hash mismatch')
print('Pinned testlib header verified.',flush=True)
