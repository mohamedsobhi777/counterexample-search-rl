"""Download a pinned training shard; never loads validation or test data."""
import json
from pathlib import Path
from huggingface_hub import hf_hub_download
config = json.loads(Path('configs/pilot.json').read_text())
for filename in [config['shard'], 'README.md']:
    path = hf_hub_download(config['dataset'], filename, repo_type='dataset', revision=config['revision'], local_dir='data/code_contests')
    print(path, flush=True)
