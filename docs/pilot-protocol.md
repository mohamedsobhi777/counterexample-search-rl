# Development pilot v1

This pilot exercises the execution and measurement pipeline; it does not test the paper's RL hypothesis. All inspected problems come from one pinned CodeContests **training** shard. Validation/test data have not been downloaded.

The initial three tasks are Phone Numbers (1060A), Elections (1043A), and Helpful Maths (339A). They were selected for small, unambiguous input grammars and unique outputs, not to represent contest difficulty. Independent Python validators/oracles are cross-checked against dataset outputs and an accepted C++ solution. The pilot intentionally supports only C++17 submissions and token-exact output checking.

Candidate order is a seeded shuffle of deduplicated incorrect C++ sources. The fixed candidate cap applies before compilation and witness checks; failures and exclusions remain in the denominator report. Eligibility requires an independently verified **wrong-answer** witness. Crashes/timeouts are logged but are not credited as wrong-answer discoveries. This introduces a selection bias toward bugs exposed by the existing dataset tests; it must be reported and revisited for the main study.

Random testing samples valid inputs. A boundary-then-random baseline uses hand-authored edge cases, filling any remaining budget with the random sequence. Both get the same maximum execution budget. Neither receives dataset-private tests. Finding a witness stops that search. A no-witness outcome means only that no witness was found in the allotted budget.

Record raw input/output traces, source hashes, dataset revision/shard hash, code commit, container image ID, seed, and per-program runtime. Docker startup time is not the reported contestant execution time. Runtime limits are pilot limits, not faithful recreations of Codeforces limits. Bootstrap intervals and multiple seeds are deferred to the larger study; this pilot is too small for research conclusions.

## Reproduction

```bash
uv sync --extra dev
uv run python scripts/download_pilot.py
# UOJ metadata is read-only and not required by run_pilot.py:
git clone https://github.com/hehezhou/UOJ-Bench.git data/upstream/UOJ-Bench
git -C data/upstream/UOJ-Bench checkout ce1c006d9f6cf57670d15e62c3e63a08ea669adb
uv run python scripts/audit_data.py
docker build -t cexsearch-runner:pilot docker
env -u PYTHONPATH uv run pytest -q
uv run python scripts/run_pilot.py --candidates 10 --budget 24
```

`PYTHONPATH` is removed for testing because the workstation exports ROS Python 3.12 plugins into the Python 3.11 environment. The sandbox has no host-execution fallback. Container isolation is adequate for this local research pilot but is not yet a public multi-tenant service design.
