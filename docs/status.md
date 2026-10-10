# Current research state — 2026-10-10

The research goal remains active. Neither paper, the comprehensive evaluation, nor the demo is complete.

## Authoritative completed results

- Both private GitHub repositories and Overleaf projects are maintained.
- Pinned original CodeContests shard: 342 tasks. The authors' CodeContests+ crosswalk yields 121 metadata-eligible tasks: 78 train / 20 validation / 23 final test. Final-test programs have not been executed.
- Initial human training construction is complete: **441 records on 75 tasks**, from 904 considered candidates. These counts precede stability filtering. `reports/human-training-pool-v1.json` combines both batches; raw runs are `outputs/verified-pool-v1` and `outputs/verified-pool-rest-v1`.
- Initial validation construction is complete: **114 records on 19 tasks**, at `outputs/verified-validation-v2`. The original parser failure and separate retry remain preserved. Task 1291_E is excluded for reference disagreement; an independent probe confirmed a missing solvability constraint in its validator.
- Validation stability audit is complete: **112/114 candidates** remain consistent under five repetitions per public input and three repetitions of the stored witness. Two 915_A candidates changed eligibility. See `reports/validation-stability-v1.json`.
- Untrained one-attempt non-thinking baseline: all 114 predictions copy public examples by tokens. One observed failure came from an uninitialized variable; it returned the expected output only 9/20 times on identical input. The stability-filtered baseline is **0/112**, not a clean 1/114 success rate. Raw results: `outputs/validation-base-v1/judged-v2`. The earlier `judged` run is superseded because it omitted construction's final-newline normalization.
- **Full human-source SFT completed:** Qwen3-4B, rank-16 LoRA, three epochs / 330 optimizer steps, 439 examples on 75 tasks. Two context exclusions: one 1497_D example (8,565 tokens), one 316_B2 example (10,109 tokens). Training took 946.7 seconds, mean training loss 0.8171, peak allocated memory about 19.2 GiB. Saved weights are finite and independently hashed. Original-prompt validation now gives 11/112 stability-filtered discoveries, versus 0/112 for the weak original base control. No general learned-method advantage is established yet.
- SFT artifacts are downloaded under `outputs/sft-human-v1/result`; report is `reports/sft-human-v1.json`. This run used the initial pool, not a retrospectively stability-filtered pool.
- Initial mutation construction: 603 proposals, 481 considered, **37 retained on 10 tasks**. Initial matching gives 37 examples per source. A retrospective audit of all 441 human and 37 mutation records found no exact matches against 37,614 held-out source hashes. Export now enforces this guard. Symmetric stability checks are still required for mutations.

## Active jobs and next actions

1. Original-prompt SFT inference is complete and downloaded at `outputs/validation-sft-human-v1/result` (114 predictions; hash verified). It has 111 parseable responses, three truncated/malformed responses, and two public-input token matches. Local judging is complete: 12/114 initial successes, 11/112 after the identical stability screen; report `reports/validation-sft-human-stable-v1.json`. Eight findings across seven tasks have independent bounded-oracle checks and 20/20 repeat wrong answers (`sft-first-findings-audit-v1.json` and `sft-additional-findings-audit-v1.json`). Three retained findings still need those targeted checks: 709_E, 820_A, and 990_E. Stronger comparative efficacy claims remain pending. The public-pass-aware untrained control has completed and is downloaded at `outputs/validation-base-publicpass-v1/result`; local judging is running. Colab `icips-sft-human-v1` is now running the matching SFT condition at `/content/icips-validation/result-sft-publicpass-v1`. Preserve all artifacts and export session history before stopping it. Both prompt variants use the same fixed decoding budget; do not compare different prompts as a pure training effect.
2. Original-prompt SFT judging is complete. Judge remaining prompt-control predictions locally using `scripts/judge_validation.py` and the same `outputs/verified-validation-v2` pool. Apply `scripts/summarize_stable_validation.py` with `outputs/validation-stability-v1` to every model. Independently audit any positive findings for input constraints and repeated failure before interpretation.
3. **Training stability audit is complete** at `outputs/training-stability-v1`: 440/441 candidates retain consistent outcomes; one 1361_E witness changes eligibility, and six candidates have variable witness-output tokens. See `reports/training-stability-v1.json`. Preserve the initial data and report filtering explicitly.
4. **Expanded mutation verification is running** at `outputs/verified-mutations-rest-v1` (two workers), from 2,975 proposals on the 63 additional verified parents. Frozen argument bank: `configs/training-generator-commands-v1.json`, matching the original human run despite a parser repair affecting three tasks.
5. The all-held-out-source guard is implemented and the initial 478 records pass. Run it retrospectively on the expanded mutation batch, which started before the guard was added. Stability-filtered training exports now validate exact pool provenance and candidate sets; `outputs/sft-human-stable-v1` contains 440 records for future runs, before tokenizer context filtering. It does not change the completed initial SFT run.
6. Complete stronger untrained controls (public-pass-aware prompts, reasoning, independent sampling, iterative execution feedback), SFT/RL matched-data controls, model-generated sources, and the controlled source-transfer study. The present public-copying baseline is insufficient for a training-advantage claim.
7. Statement-quality audit: 20 verified training tasks and three validation tasks contain literal `<image>` placeholders; 709_E omits the centroid threshold formula. See `reports/statement-placeholder-audit-v1.json`. Preserve current prompts and repair in a new version with matched reruns; do not silently repair one model condition.
8. Expand and complete the comprehensive benchmark, repeated seeds and uncertainty estimates, final-test evaluation, reproducibility release, and public demo. Keep the second paper only if it supports an independent contribution.

## W&B evidence

- Initial stability-filtered SFT evaluation: https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/oz7ysig3

- Initial independently checked SFT findings: https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/punbm2wg
- All-held-out exact-source audit: https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/8uij8kmq

- Full SFT and training curves: https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/sixwgcnl
- Combined human pool: https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/w94ktutg
- Validation pool: https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/40loiw30
- Baseline diagnostic: https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/2e3t9bdx
- Stability-filtered baseline: https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/hogyosi7
- Initial mutations: https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/yqydxr4e

## Operational notes

Use `env -u PYTHONPATH uv run pytest -q` to avoid unrelated ROS plugins. Follow `docs/workflow.md` for Overleaf synchronization. Raw data, model weights, and experiment outputs are gitignored. Other local/Colab jobs are unrelated; do not stop them. Colab may report a reply timeout after a job has saved its final artifacts: inspect the live session and verify files before deciding to retry. Preserve completed artifacts before stopping a GPU session.
