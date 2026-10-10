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

**Repaired supervised training completed.** The final three-epoch checkpoint has 330 optimizer steps, 438 included examples on 75 tasks, two context exclusions, training loss 0.8367, and 900.8 seconds training runtime on an A100 40 GB. The adapter, report, and history hashes match `complete.json`; artifacts and session history are downloaded to `outputs/sft-human-repaired-v1`. See `reports/sft-human-repaired-v1.json`. This jointly changes stability filtering, statement repairs, and prompt alignment; no isolated-effect or validation-improvement claim follows from training loss.

Both untrained and repaired-SFT feedback round-zero inference runs completed all 112 predictions and are downloaded to `outputs/episodes-base-feedback-v1/inference-000` and `outputs/episodes-sft-repaired-feedback-v1/inference-000`. Untrained round-zero judging completed: 5/112 wrong-answer discoveries, 105 accepted outputs, two invalid inputs, and 107 candidates continuing. It used 3,280 generated tokens and 132,877 prompt tokens; generation took 165.6 seconds. See `reports/episodes-base-feedback-round-000.json`. All five findings passed bounded independent-oracle checks and 20 repeat wrong-answer checks each; these targeted checks do not establish benchmark-wide validity. Repaired-SFT round-zero judging is complete: 19/112 discoveries, 81 accepted outputs, 11 invalid inputs, one candidate runtime error; 93 continue. All 19 findings passed bounded independent-oracle checks and 20 repeat wrong answers each. It used 3,519 generated tokens, 132,877 prompt tokens, and 351.6 generation seconds. The first-attempt problem-mean SFT-minus-base difference is 12.28 percentage points, descriptive paired-bootstrap 95% interval 2.63–22.81 points. This is one development seed, not a general efficiency claim. See `reports/repaired-first-attempt-comparison-v1.json`. Untrained independent-sampling round zero is also downloaded and judged (5/112 discoveries, 105 accepted, two invalid; 107 continue); its 112 first actions match the feedback condition exactly in responses, seeds, token counts, and statuses. Untrained feedback round one (the second attempt) completed 107 predictions; artifacts are downloaded to `outputs/episodes-base-feedback-v1/inference-001` and judging is active. Colab `icips-sft-repaired-v1` is now running repaired-SFT independent-sampling round zero. The validation-only engine and artifact pipeline support four attempts, 2,048 generated tokens per attempt, 8,192 total generated tokens, and a 16,384-token context cap. All 112 screened candidates remain in the denominator. Feedback includes bounded outputs only from the proposed input; construction witnesses and reference code are excluded. Independent sampling uses the same action caps with no history. Real-Docker integration and artifact/provenance tests passed (nine tests). This is evaluation infrastructure, not an RL optimizer. Terminal-round comparison reporting is implemented: paired whole-problem bootstrap, attempt prefixes, conservative generated-token caps, and separate prompt/execution costs. Eleven metric/comparison tests pass; see `docs/episode-reporting-design.md`.

The old `icips-sft-human-v1` session is terminated; all four first-model inference conditions are downloaded. Mutation construction, overlap checks, stability audit, and first-model judging are all complete.

Training-only RL preparation: `outputs/rl-rollouts-smoke-v1` contains 128 requests (four per source across 32 training problems), selected before observing rewards from 438 context-eligible sources. Policy requests exclude stored assistant targets. Seven exporter tests pass. A standalone sampler preserving exact prompt/completion token IDs is implemented and syntax-checked but has not run; no RL optimizer is implemented yet. See `docs/reinforcement-learning-protocol.md`.

## Next work

1. Validate the repaired checkpoint against the untrained model using `outputs/validation-inference-repaired-v1`. Pass `--statement-repairs configs/statement-repairs-v1.json` and the inference manifest to judging. Keep all initial results separate.
2. Complete reasoning-enabled, independent-sampling, and iterative-feedback controls; then SFT/RL with matched successful-trajectory controls. Several training targets exceed the current 2,048-token action cap: seven human and ten mutation examples in the full screened exports. See `reports/training-action-budget-audit-v1.json`; evaluate larger caps without truncating inputs.
3. Controlled source study: exported sets are `outputs/sft-matched-human-v1` and `outputs/sft-matched-mutation-v1`, 221 examples each. Add model-generated sources, explicit full-token/target-token budget controls, repeated seeds, and uncertainty analysis. The full-human SFT development result is not a source-transfer result.
4. Expand the benchmark, audit remaining statement/validator semantics, freeze final evaluation decisions, evaluate final test, prepare reproducibility release and public demo. A second paper requires an independent contribution.

## Evidence links

- Audited repaired-checkpoint first-attempt comparison: https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/3mguq4l3

- First repaired-prompt episode attempt and audits: https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/p21qigmq

- Repaired SFT training curves/artifacts: https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/mq1l9hm2

- Matched-prompt comparison: https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/0ng6wnc6
- Stronger untrained control: https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/zn10q4f5
- Initial SFT training curves/artifacts: https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/sixwgcnl
- Symmetric source matching before token filtering: https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/sfxibwdw

Use `env -u PYTHONPATH uv run pytest` for local tests; tokenizer-only work uses `uv run --extra tokenization`. Follow `docs/workflow.md` for Overleaf drift checks. Raw data/weights are ignored. Other local/Colab jobs are unrelated; do not stop them. A Colab reply timeout is not proof the job stopped: verify the same session and saved files before retrying.
