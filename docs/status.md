# Current research state — 2026-10-10

The goal remains active. RL, comprehensive baselines, controlled source-transfer training, final-test evaluation, release, and demo are unfinished.

## Completed evidence

- Both private GitHub repos and Overleaf drafts are maintained. Pinned CC+ crosswalk: 78 train / 20 validation / 23 final-test tasks. No final-test programs have been executed.
- Human construction: 441 records / 75 tasks; repeat screening retains 440. Validation: 114 initial records / 19 tasks; repeat screening retains 112. Repeat checks do not prove determinism. A separate missing-solvability constraint was confirmed in the excluded 1291_E validator.
- Initial Qwen3-4B SFT: 439 context-eligible examples, rank-16 LoRA, three epochs / 330 steps. Artifacts: `outputs/sft-human-v1/result`. This used the initial, unscreened training pool.
- Completed two-by-two validation: original prompt gives base 0/112 and SFT 11/112; public-pass-aware prompt gives base 6/112 and SFT 13/112. Every retained success now has a bounded independent oracle and 20 repeat checks. All runs are development diagnostics, one seed, with the same maximum decoding caps but unequal realized token costs.
- Public-pass SFT minus base: problem-mean difference 6.14 percentage points; paired whole-problem bootstrap descriptive 95% interval 0.88–12.28 points. SFT generated 7,071 tokens versus 3,309, and had 18 versus two validator-rejected inputs. This does not establish token efficiency. Reports: `publicpass-training-comparison-v1.json`, `validation-sft-publicpass-stable-v1.json`, and the targeted findings audits.
- Mutations: 225 initially verified / 60 tasks (37 initial + 188 expanded). Stability retains 223 / 59 tasks, with two 1361_E sources excluded and three variable-output witnesses. All 666 human/mutation records and reference hashes have zero exact matches against 37,614 held-out source hashes. Near-duplicate/pretraining contamination remains possible.
- After symmetric stability and tokenizer filtering, matched source selection contains 221 examples per source on 59 tasks. See companion `reports/matched-sources-token-eligible-v1.json`. Equal examples do not equal tokens: human targets 27,245 versus mutation targets 58,366; full sequences 332,708 versus 365,083 per pass.
- Statement audit found literal image placeholders in 20 training and three validation tasks. Nine missing formulas/pseudocode images on eight tasks have individually reviewed repairs, pinned in `configs/statement-repairs-v1.json`. Original records/prompts are preserved. Illustrative placeholders remain. The alternative Open R1 statements were not copied wholesale: a centroid OCR error and omitted pseudocode remain there. See `reports/statement-alternative-audit-v1.json`.

## Active computation

**Colab `icips-sft-repaired-v1` is training**, at `/content/icips-sft/result`. The recipe is `configs/sft-human-repaired-v1.json`; export is `outputs/sft-human-stable-repaired-v1`. It includes 438 examples after two context exclusions. It jointly changes stability filtering, statement repairs, and prompt alignment, so it is not a single-factor ablation. Select the final three-epoch checkpoint. When complete, verify `complete.json` against the report, history, and adapter; download artifacts and session history. Reuse only for a concrete next experiment, then stop the GPU.

The old `icips-sft-human-v1` session is terminated; all four first-model inference conditions are downloaded. Mutation construction, overlap checks, stability audit, and first-model judging are all complete.

## Next work

1. Validate the repaired checkpoint against the untrained model using `outputs/validation-inference-repaired-v1`. Pass `--statement-repairs configs/statement-repairs-v1.json` and the inference manifest to judging. Keep all initial results separate.
2. Complete reasoning-enabled, independent-sampling, and iterative-feedback controls; then SFT/RL with matched successful-trajectory controls. Several training targets exceed the current 2,048-token action cap: seven human and ten mutation examples in the full screened exports. See `reports/training-action-budget-audit-v1.json`; evaluate larger caps without truncating inputs.
3. Controlled source study: exported sets are `outputs/sft-matched-human-v1` and `outputs/sft-matched-mutation-v1`, 221 examples each. Add model-generated sources, explicit full-token/target-token budget controls, repeated seeds, and uncertainty analysis. The full-human SFT development result is not a source-transfer result.
4. Expand the benchmark, audit remaining statement/validator semantics, freeze final evaluation decisions, evaluate final test, prepare reproducibility release and public demo. A second paper requires an independent contribution.

## Evidence links

- Matched-prompt comparison: https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/0ng6wnc6
- Stronger untrained control: https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/zn10q4f5
- Initial SFT training curves/artifacts: https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/sixwgcnl
- Symmetric source matching before token filtering: https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/sfxibwdw

Use `env -u PYTHONPATH uv run pytest` for local tests; tokenizer-only work uses `uv run --extra tokenization`. Follow `docs/workflow.md` for Overleaf drift checks. Raw data/weights are ignored. Other local/Colab jobs are unrelated; do not stop them. A Colab reply timeout is not proof the job stopped: verify the same session and saved files before retrying.
