"""Compare terminal validation episodes under one changed experimental factor."""
import argparse
from pathlib import Path
from cexsearch.episode_io import load_round
from cexsearch.episode_metrics import compare_episodes
from cexsearch.provenance import git_state, sha256_file, write_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--control', type=Path, required=True)
p.add_argument('--treatment', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--token-caps', type=int, nargs='+', default=[128, 256, 512, 1024, 2048, 4096, 8192])
p.add_argument('--attempt-limit', type=int, help='Report only this completed prefix; all active episodes must reach it')
args = p.parse_args()
if args.output.exists(): raise ValueError('Refusing to overwrite a comparison')
control, a = load_round(args.control)
treatment, b = load_round(args.treatment)
report = compare_episodes(control, treatment, a, b, token_caps=args.token_caps, attempt_limit=args.attempt_limit)
report.update(git=git_state(), control_manifest_sha256=sha256_file(args.control/'manifest.json'),
              treatment_manifest_sha256=sha256_file(args.treatment/'manifest.json'),
              control_metadata=a, treatment_metadata=b)
write_json(args.output, report)
print('Final problem-mean difference:', report['final']['problem_mean_difference'])
