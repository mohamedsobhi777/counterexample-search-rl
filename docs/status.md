# Current state and next work

Updated 2026-10-10. The overall research goal remains active; neither paper is complete.

## Completed evidence

- Both private repositories and Overleaf projects exist.
- First CodeContests training shard pinned, downloaded, hashed, and audited: 342 problems.
- Docker-only C++17 execution harness and three explicit development validators/oracles; 15 tests passed.
- Conventional pilot: 29 verified wrong-answer candidates plus one compilation exclusion. Random@24: 25/29; boundary-then-random@24: 28/29.
- Qwen3-4B single-attempt inference pilot on Colab A100: 15/29; random@1: 13/29; boundary@1: 11/29. No training or generalization claim.
- All 53 invalid supplied inputs in the three-task audit occur in generated tests. Independent validation must precede reward computation.
- Transfer-source audit: 272 problems have paired C++ source pools; four exact within-problem label conflicts across three problems require quarantine.
- Private W&B projects under `mohamedsobhi777` contain audit and pilot artifacts.
- Colab session `icips-cex-pilot` was stopped after downloading all outputs. The inference job is complete.

- Expanded human pool: 72 sample-passing, witness-verified bugs on 12 training tasks; 128 candidates considered. See `reports/verified-human-pool-v1.json`.
- Two cross-partition hashes quarantined; zero retrospective hits among retained sources/references.
- Mutation construction finished: 37 verified bugs on 10 of 12 tasks, from 481 considered proposals. The matched-source audit selects 37 examples per source on those 10 tasks.
- Completion-only SFT export and four leakage/provenance tests pass. All 72 human examples fit the 8,192-token context (maximum 5,757).
- Four-step LoRA mechanics check completed on Colab A100: finite loss, saved adapter independently checked, 11.5 GiB peak allocated memory. Artifacts downloaded; session `icips-sft-dev` stopped. This is not an efficacy result.

## Next execution steps

1. Complete the closest-prior-work method/configuration review, especially Agentic Verifier and ATGen. Multi-turn RL itself is already prior art.
2. Expand verified training coverage beyond the first 12 tasks. All ten authors' CodeContests+ shards are downloaded and hashed: https://huggingface.co/datasets/ByteDance-Seed/Code-Contests-Plus. The metadata pool has 121 tasks (78 train / 20 validation / 23 test); validation construction has begun; final-test programs remain untouched.
3. Expand beyond the three trivial development tasks and require passing valid public examples: the post-hoc pilot model result on sample-passing programs was 0/11. Freeze problem-level train/development/test manifests with overlap checks and quarantine conflicting labels.
4. Generalize validator/checker execution and preserve independent oracles. Build authentic, mutation, and model-generated bug pools with verified witnesses.
5. Run untrained iterative and independent-sampling baselines under token/execution budgets. Implement supervised fine-tuning, then execution-guided RL with matched-data controls and ablations.
6. Run the separate controlled source-transfer study. Keep it a distinct paper only if it yields a standalone contribution.
7. Complete comprehensive evaluation, uncertainty estimates, reproducibility artifacts, and the demo. Update GitHub and Overleaf from evidence at each milestone.

## Running construction jobs

- Completed: `outputs/verified-mutations-v2`; see `reports/verified-mutations-v2.json`.
- `outputs/verified-pool-rest-v1`: remaining 66 training tasks (offset 12), up to 40 candidates/task, 2 workers.
- The remaining job does not execute validation/test programs. Only a completed `summary.json` establishes completion. Do not count partial outputs as final results.
- Completed human audit: https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/4dw0ousm
- Metadata pool audit: https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/newy54pe

- `outputs/verified-validation-v1`: validation construction on the preassigned 20 tasks, 2 workers. Final-test execution is disabled by the CLI.
- `outputs/validation-parser-retry-v1`: completed retry of 1030_E after fixing comment parsing; six bugs recovered. Original failure is preserved.
- 1291_E remains excluded: references disagreed, and an independent two-lamp probe proved that its supplied validator misses the explicit solvability constraint. See `reports/validator-semantics-1291E.json`.
- Validation inference/export/judging code implemented. Strict response parsing and sandbox judging tests pass, including reference disagreement and invalid input. Inference results are still pending.

## Operational notes

Use `env -u PYTHONPATH uv run pytest -q` because the workstation exports unrelated ROS plugins. Use the Colab operator skill for GPU jobs. W&B credentials are already in the user's credential store; never copy them into repositories or logs. Use `docs/workflow.md` to reconcile Overleaf before edits. Raw data, downloaded models, and experiment outputs remain gitignored.

Fine-tuning mechanics run and saved adapter: https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/ue2ok2v5

## Validation baseline underway

The repaired validation pool is complete: `outputs/verified-validation-v2` contains 114 programs on 19 problems. `reports/validation-pool-v1.json` records the construction counts and hashes. The initial and retry runs are preserved.

The untrained Qwen3-4B one-attempt baseline generated all 114 responses. Completion and prediction hashes were independently verified after the CLI reply timeout. Files and session history are downloaded to `outputs/validation-base-v1`, and Colab session `icips-validation-base` is stopped. Local judging is running in `outputs/validation-base-v1/judged`; only its completed `summary.json` establishes the result.

The three-epoch human-source SFT recipe is fixed in `configs/sft-human-baseline-v1.json` before inspecting model validation outcomes. It is not running yet: finish the remaining training construction and export only training records first. Final-test execution, model-generated sources, RL, and the comprehensive study remain outstanding.

## Active jobs after full-pool completion

- Human construction is complete: 441 retained examples on 75 of 78 training tasks. See `reports/human-training-pool-v1.json`; 209_B, 5_A, and 830_A are excluded for the recorded reasons.
- Full SFT is running on Colab `icips-sft-human-v1` with `configs/sft-human-baseline-v1.json`: 439 examples across 75 problems, three epochs / 330 optimizer steps. Token exclusions: one 1497_D example (8,565 tokens) and one 316_B2 example (10,109 tokens). Local token audit: `outputs/sft-human-v1/token-audit.json`. Download the final result/adapter and log with `--history-file` before stopping the session.
- Corrected base judging is running at `outputs/validation-base-v1/judged-v2`. The first judging run (`judged`) is superseded: it omitted construction's final-newline normalization and rejected public examples for formatting. The corrected judge applies the same final-whitespace rule; original predictions are unchanged. Do not publish the first run's invalid-input count.
- Expanded mutation verification is running at `outputs/verified-mutations-rest-v1` (2 workers; frozen generator argument bank). Another 2,975 proposals cover the 63 newly verified parent problems.
- The one-attempt non-thinking baseline repeats public examples across all 114 predictions; stronger eligibility-aware, reasoning, and multi-turn untrained controls remain necessary before claiming training gains.

## Stability audit discovered during baseline validation

Corrected one-attempt judging observed one wrong answer among 114 predictions, but every prediction matches a public example by tokens. The sole failure (915_A source `3dc1496213b49787b94948532b481f880e0969ababde29761e1ca68565e52e4f`) reads an uninitialized variable. On 20 identical runs it produced the expected output 9 times, so this is not discovery beyond public examples. See `reports/validation-base-diagnostic-v1.json` and `reports/validation-stability-915A.json`; do not present 1/114 as a clean benchmark success rate.

Full repeated-execution audits are running in `outputs/validation-stability-v1` and `outputs/training-stability-v1` (5 repetitions of each public input, 3 of each stored witness). Initial 441/114 pool counts precede this stability screen. The current three-epoch SFT run remains an initial-pool development experiment. Preserve it and compare on audited validation records; do not silently relabel its training data as stability-filtered.

Before training on synthetic/model-generated sources, check new source hashes against all held-out source hashes, not only the original two cross-partition duplicates. Apply stability screening to all source conditions consistently.
