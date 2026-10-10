# Expanded verified training pool v1

Use the authors' CodeContests+ default release at revision `96c850540fade31d384a25766461e0da6b08f5fc`, not a third-party mirror. Its CC BY 4.0 license is stored with the ignored download. The default release contains generator/validator/checker sources and submissions without pre-materialized test bundles. Testlib is pinned at `1e4e8a24c79c6bad3becbdb5a332ffc352b7d5dd`; keep its copyright/license notices intact.

## Split and inclusion rules

Crosswalk only to Codeforces problems in the previously pinned **original training shard**. Exclude all three development-pilot problems. Initial supported checker types are two exact-hash allowlisted standard testlib checkers (integer sequences and token sequences); custom/multiple-answer and floating-point checkers remain out of scope for this first construction pass. Group by normalized original statement and assign a deterministic 70/15/15 hash partition. All equivalent exact-normalized statements share a split. This does not replace the later near-duplicate/source-overlap audit.

`prepare_ccplus_pool.py` records immutable input hashes and creates `configs/problem-splits-v1.json`. The construction script runs only on `train`. No test-partition programs or outcomes are used to select training examples. The manifest is provisional until near-duplicate and source overlap audits finish; model training has not started.

## Verification

Compile validators, generators, standard checkers, and references separately in containers. Require public examples to pass validation and require malformed negative probes to be rejected. Canonicalize final sample whitespace only. Require two distinct accepted-reference source hashes to pass the public examples. Generate up to eight published generator settings and supplement with up to 24 small existing training-only private/generated inputs; validate every input. Require the reference programs to agree under the standard checker before using an input as a witness candidate.

Quarantine exact source hashes carrying conflicting labels. Scan a fixed seeded candidate order, require compilation and passing all public examples, then retain a verified wrong-answer witness. Crashes, output limits, timeouts, and presentation errors are recorded separately and do not earn wrong-answer credit in this construction pass. Cap retained bugs per problem to avoid large problem pools dominating.

## Limits of this pass

Two reference sources can share the same bug; agreement is evidence, not proof. Generated validators can be incorrect; the initial probes are limited and a larger validity audit remains necessary. The 8 KiB witness input cap favors small examples and excludes some complexity bugs. Candidate scanning and generator-setting caps affect selection. Report all attempts and exclusions. These are training-data construction measurements, not model performance results.

## Reproduction

```bash
uv run python scripts/download_ccplus.py
uv run python scripts/prepare_ccplus_pool.py
uv run python scripts/build_verified_pool.py --problem-limit 12 --scan-candidates 40 --max-bugs 6 --workers 3
```

The pinned testlib header must be present at `data/dependencies/testlib/testlib.h`; `scripts/download_ccplus.py` fetches it and verifies its pinned SHA-256. Docker image and dependency versions are recorded with each run. Shared infrastructure changes require rerunning targeted execution checks before training.
