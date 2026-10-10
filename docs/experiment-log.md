# Experiment log

Development audits and conventional baselines have run; no model training has run.

For each run record: timestamp, hypothesis, Git commit, data manifest and hashes, model revision, configuration, random seed, hardware, dependency versions, token/execution budgets, cost, metrics, artifact paths, failures, and interpretation. Separate exploratory validation runs from final test evaluation. Never substitute expected results for measurements.

## 2026-10-10: conventional pilot v1

Code commit: `0f5bd3b`; full configuration and image ID are in `reports/pilot-v1-metadata.json`. Thirty distinct C++ candidates across three development-only tasks were selected before filtering. One failed compilation; 29 had a valid wrong-answer witness. Random@24 found 25/29 with 182 executions; boundary-then-random@24 found 28/29 with 127 executions. Problem-macro success was 0.8667 and 0.9667, respectively. The tasks are too easy and too few for a main research benchmark; these outcomes validate pipeline operation only.

Independent validators rejected 53 of 435 supplied tests. All 382 retained tests agreed with the independent oracles, and one accepted C++ solution per task passed the cross-check. Audit categories and examples are recorded separately. No RL advantage is claimed.

## 2026-10-10: Qwen3-4B inference pilot v1

Inference/judging scripts are tracked at `2969d0a`. Ran the pinned checkpoint on a Colab A100 40 GB in bfloat16, with Transformers 4.57.1 and non-thinking decoding. All 30 sampled candidates received one suggestion; analysis excludes the same one compilation failure as the conventional pilot. On 29 eligible sources, 15 suggestions exposed a verified wrong answer; all parsed and passed input validation. Random first-attempt success was 13/29; boundary first-attempt success was 11/29. These are matched input attempts, not matched compute. Eligible generations totaled 475 output tokens and 24.78 seconds of synchronized generation time, excluding model load and session setup.

The Colab CLI timed out waiting for the load reply after the kernel printed model-ready metadata. An independent status/kernel check confirmed the model remained loaded; the existing session was reused. Predictions and environment metadata were downloaded and the session was stopped. No training occurred. Full results remain a development smoke test, not a general effectiveness claim.

### Public-example bias diagnostic

Post-hoc examination of witness order shows 18/29 eligible programs already fail a valid public example; 11 pass all public examples. Qwen3-4B succeeds on 0/11 of the latter. Aggregate model success therefore does not demonstrate additional edge-case discovery. The diagnostic is reproducible with `scripts/audit_public_sample_bias.py`; the main-study eligibility rule must require passing public examples before candidate sampling. This is a development-driven protocol refinement, not a held-out finding.

The sample-passing split was subsequently confirmed by recompiling all 29 eligible programs and directly re-executing every public example; the split remained 18 failing / 11 passing. The confirmation records are attached to the W&B diagnostic artifact.

## 2026-10-10: repaired SFT completed; episode controls started

Verified and downloaded the final adapter, report, and 330-step training history. The run used 438 examples, three epochs, and the fixed recipe in `configs/sft-human-repaired-v1.json`; aggregate measurements and completion hashes are in `reports/sft-human-repaired-v1.json`. Training loss is not a validation result. The validation episode pipeline is implemented and its nine focused tests pass, including a real Docker two-attempt feedback integration. Started untrained feedback round zero on 112 screened candidates; no discovery result is available yet.

## 2026-10-10: first episode round and cost reporting

The untrained repaired-prompt episode run completed 112 predictions and independent local judging: five wrong answers, 105 accepted outputs, two invalid inputs. All five positives passed bounded independent oracles and 20 repeat wrong-answer executions each. There are 107 next-round conversations, containing only feedback on their own submitted inputs. This is attempt one, before any execution feedback has been received; it does not measure a feedback advantage. Repaired-SFT first-round predictions are secured and judging is active; untrained independent-sampling first-round inference is active.

Terminal episode comparison reporting now enforces one changed factor and matched provenance, and reports discovery after each attempt and at conservative generated-token caps. Ten focused metric/comparison tests passed. The protocol and reporting limitations are synchronized to Overleaf.

## 2026-10-10: repaired first-attempt comparison and RL export

Repaired supervised first-attempt judging found 19/112 counterexamples, versus 5/112 for the untrained checkpoint under the same prompts and decoding caps. All 19 positives passed bounded independent oracles and 20 repeated wrong-answer executions each. Two new oracles enumerate bounded bit rearrangements (1030E) and all ordered digit-shuffling pairs (1195D2); nine oracle tests pass. Generated-token counts were 3,519 versus 3,280; invalid inputs were 11 versus two. The problem-mean difference is 12.28 percentage points, with descriptive paired-bootstrap interval 2.63–22.81 points, conditional on this development split and seed. Full episode outcomes are not yet available. Independent-base first actions and judgments reproduce the same 5/112 first-attempt outcome.

Implemented the training-only grouped policy export and sampler preparation. The initial selection has 32 sources from 32 training tasks, four requests each, selected before rewards from 438 eligible sources. Seven leakage/selection tests pass. The sampler preserves raw token IDs for future log-probability checks and has only been syntax-checked so far. No RL optimizer has run.

## 2026-10-10: grouped sampler configuration failure and correction

The first training-only sampler inherited Qwen model defaults for temperature and top-p when the explicit GenerationConfig values equaled library defaults. The observed warning prompted an intentional kernel restart after 14 completed samples. Those samples are preserved but marked optimizer-ineligible; no training update occurred. The pinned Transformers generation-config preparation function reproduced the change to 0.6/0.95 and verified that `use_model_defaults=False` retains 1.0/1.0. The corrected sampler preflights effective settings, uses that flag at generation, and runs into a separate `smoke-v1-corrected` directory. See `reports/policy-sampling-config-diagnostic-v1.json`. Earlier validation scripts pass decoding values directly as keyword arguments, whose documented implementation precedence supersedes model defaults.

## 2026-10-10: second untrained feedback attempt audited

The second attempt adds six discoveries (two 1030E, two 379A, one 39H, one 662C), reaching 11/112 cumulatively with 6,286 generated tokens and 273,703 prompt tokens. All six pass bounded independent oracles and 20 repeat wrong-answer executions each. The new 662C oracle enumerates all row/column flip subsets on bounded inputs; ten oracle tests pass. There are 101 active candidates for attempt three. The matched independent second attempt remains outstanding, so these data do not establish a feedback advantage.

## 2026-10-10: corrected training samples secured; fixed rewards underway

All 128 corrected training samples completed and were downloaded with verified hashes: 7,895 generated tokens, 154,068 prompt tokens, 773.6 generation seconds. The batch comprises 32 four-sample groups from training problems only. The local reward pipeline passed request, dataset, partition, source, tokenizer, response, EOS, and effective-sampling checks, then began independent sandbox judging. Eleven reward validation tests pass.

Before viewing training rewards, the first-update protocol was frozen as sequence-level RLOO: leave-one-out baseline, one full-batch update, learning rate 1e-6, no dropout, no length normalization, and no KL term for this smoke check. Three arithmetic tests pass. A live Torch 2.11.0 / Transformers 4.57.1 diagnostic using a tiny Qwen3 model verified causal completion alignment and gradient masks/signs; this did not update the research checkpoint. Numerical evidence is in `reports/policy-gradient-numerical-check-v1.json`. No RL optimizer loop has run.
