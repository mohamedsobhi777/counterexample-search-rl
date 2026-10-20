# Experiment log

Entries below preserve historical execution states; see `docs/status.md` for the current state.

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

## 2026-10-10: training rewards and independent second attempt completed

The corrected training-only batch has 39 verified wrong answers among 128 actions: 63 accepted, 25 invalid, one candidate runtime error. All 32 groups are eligible; 20 have mixed rewards, ten all-zero, and two all-one. The prepared optimizer bundle retains all 128 actions (7,895 completion tokens) and separately preserves 39 matched successful trajectories (1,645 completion tokens). Twenty-one reward, objective, and selection tests pass. The frozen trainer and numerical-check hashes travel with the bundle.

Untrained independent sampling reaches 6/112 after two attempts, versus 11/112 with feedback. The new independent finding passed a bounded 709E oracle and 20 repeat wrong-answer checks. Both conditions have 219 actions. Independent sampling uses 6,463 generated / 260,801 prompt tokens; feedback uses 6,286 / 273,703. The equal-weight problem-mean difference is 4.39 percentage points, descriptive 95% paired-bootstrap interval -0.88 to 10.53 points. This single-seed interval includes zero. See `reports/base-two-attempt-feedback-comparison-v1.json`; full four-attempt outcomes remain outstanding.

## 2026-10-10: first RLOO update completed and independently verified

The frozen one-step trainer completed at the sampled repaired-SFT checkpoint. All 128 sequences remain in the denominator; 80 from mixed-reward groups contribute nonzero gradients. The pre-clipping gradient norm is 9.93579; the single AdamW step changes adapter parameters by L2 0.00571466. Runtime was 64.3 seconds, peak allocated GPU memory 10,869,104,128 bytes. No validation-improvement claim follows.

All completion hashes match downloaded weights, optimizer state, report, and pre-update token log probabilities. Local checks confirm exact coverage and finite nonpositive log probabilities for all 128 sampled completions, plus finite weights and nonzero changes in all 504 adapter tensors. An independent NumPy delta calculation agrees with the training report. The CLI timed out after printing successful completion; the saved result was verified in the same session and the optimizer was not rerun. Adapter SHA-256: `d044f58f23db96e07d35d7fd7892174abdf88180660c2022c92d75e9d68ca233`. See `reports/rloo-update-smoke-v1.json`. The initial adapter remains preserved; matched successful-trajectory SFT and fresh validation are next.

## 2026-10-10: bounded garden oracle design

The new repaired-SFT feedback finding on 915A uses a retained, deterministic-looking source that selects the first feasible bucket in reverse input order. The complete local problem statement permits arbitrary bucket order and requires choosing a single bucket, exact garden coverage, and at least one feasible choice. Extend the existing post-hoc audit with direct enumeration of hours 1 through the garden length and all buckets, accepting only exact products. This avoids copying the reference divisor-selection implementation; bounds are the full statement limits n,k,a_i <= 100. Tests cover both published examples, both orders of the new two-bucket case, and an infeasible input. Eleven finding-oracle tests pass. This is a targeted audit, not a change to the frozen judge or an exclusion of any evaluation candidate.

## 2026-10-10: repaired-SFT second feedback attempt audited

Three new findings on 39H, 709E, and 915A pass independent oracles and 20 repeat wrong-answer executions each. Cumulative discovery is 22/112 with 6,509 generated tokens, 260,864 prompt tokens, and 652.5 generation seconds; 90 candidates remain active. The 915A source hash `5d2b4ec75ded7202dfa12b7113dfb121be17a552351725a13e4592d1853c182b` differs from the two previously excluded unstable sources. The matched independent second attempt remains outstanding. Two Colab launches failed in the working-directory preamble before inference submission; a remote check confirmed no output after the first failure. All completed artifacts were downloaded and verified, and the owned GPU session was terminated. Continue from saved adapters in a fresh session.

## 2026-10-10: matched-success control frozen

Prepared `outputs/success-control-smoke-v1` from the same completed reward batch as the first RLOO step. The control includes exactly 39 successes and 1,645 completion tokens, starting at the original repaired-SFT adapter. One full-batch sequence-summed NLL update, learning rate 1e-6 and identical AdamW/clipping/dropout settings are fixed in `configs/success-control-smoke-v1.json`; 18 selection/objective/control tests pass. Shared rollout cost and equal updates do not mean equal optimizer token exposure. The prior RLOO bundle preserves its original trainer bytes and result. Fresh first-attempt RL validation is initialized on the same 112 candidates without executing final-test programs. A new owned A100 session `icips-controls-v1` has the same Torch 2.11.0 stack. A whole-archive upload failed before creating the file; chunked transfer with per-chunk and whole-archive hashes is underway.

## 2026-10-10: matched-success update completed and verified

The control completed one full-batch update on 39 successful sampled trajectories in 34.24 seconds, with gradient norm 30.2319 before clipping and adapter-change L2 0.00571342. All downloaded completion hashes match. The reusable independent verifier reconstructs the sequence NLL (35.6933657), checks all 39 saved trajectories, and verifies finite changed weights in all 504 adapter tensors. All 1,645 shared pre-update token log probabilities equal the prior RLOO run exactly, confirming the same starting policy on these samples. New adapter SHA-256: `6c257156d283c5cf4956407335637cafb0d59a287926b96a936d439b04db8c5b`. The CLI again timed out after printing successful completion; the saved result was checked and downloaded without rerunning training. See `reports/success-control-smoke-v1.json`.

Fresh RL first-attempt inference is active on the new A100 session, using exactly the same 112 requests as the unchanged SFT comparison. The matched-success checkpoint's requests are also initialized. No post-update discovery result or efficacy claim is available yet.

## 2026-10-10: first RL inference secured; matched control and runtime replay

Downloaded all 112 RL first-attempt outputs with prediction SHA-256 `22657a5f1e164a8c2a4c291c4c32241f0eeb9afe820418f51c48e233557894d5`. Actual generation is 5,709 tokens / 550.45 seconds, with one 2,048-token capped action retained in the fixed denominator. Local judging is active. The matched-success checkpoint is now generating on the same VM. Before attributing outcome changes to updates, prepare a full replay of the unchanged repaired-SFT adapter with the same requests and seed on this fresh runtime; preserve the original run unchanged. This is a post-hoc reproduction diagnostic prompted by different sampled outputs, not a change to the fixed decoding limits or candidate set.

## 2026-10-10: first RLOO validation attempt audited

One-step RLOO discovers 18/112 counterexamples on its first attempt: 82 accepted, ten invalid inputs, one invalid JSON output, one candidate runtime error. All 18 findings pass bounded independent oracles and 20 repeat wrong-answer checks. Generation costs 5,709 tokens / 550.45 seconds, with 132,877 prompt tokens and one 2,048-token capped action. No learned-improvement claim follows; matched-success judging and unchanged-SFT runtime replay remain active. The new reporting script independently reconstructs cumulative accounting from hashed episode states and checks judgments against saved feedback before deriving unchanged per-problem audit inputs. It reproduces the existing audited SFT second-round report exactly.

## 2026-10-10: one-step control comparison and exact inference replay

The successful-trajectory NLL update discovers 16/112, with 84 accepted outputs, 11 invalid inputs, and one runtime error; all 16 successes pass bounded independent oracles and 20 repeats. Costs are 4,428 generated tokens and 430.7598 seconds. Three paired 19-problem bootstrap reports compare RLOO (18), NLL (16), and supervised initialization (19): RLOO minus NLL +1.75 points [-1.75, 5.26], RLOO minus initialization -0.88 [-4.39, 2.63], and NLL minus initialization -2.63 [-5.26, 0.00]. These descriptive intervals include zero. The one-step check does not justify an efficacy claim. Rollout data and optimizer steps are matched; optimizer tokens differ.

A post-hoc unchanged-SFT replay on the fresh VM reproduces all 112 prediction fields exactly except generation seconds (responses, request hashes, seeds, token counts, and generation statuses match). See `reports/repaired-sft-inference-replay-v1.json`; independent program judgments are being repeated separately. This supports a same-runtime comparison without substituting or altering the original baseline. The previously interrupted independent second-attempt launch is now running on the fresh VM.

## 2026-10-10: full baseline execution replay reproduced

All 112 replay judgments match the original after recursively excluding only `seconds` and `judging_seconds`; candidate outputs, expected outputs, statuses, success flags, execution counts, and normalization are unchanged. The replay again finds 19/112. See `reports/repaired-sft-judgment-replay-v1.json`; it preserves both judgment hashes. This additional one-pass reproduction does not replace the original bounded-oracle and 20-repeat audits. Repaired-SFT independent second-attempt predictions are downloaded (SHA-256 `a2391735bf5231d04f62416e34492b3af402d13287e27fd5c8554bc638ebb911`) and judging is active. An attempted result-archive name collided with an existing input-only archive; the no-overwrite guard prevented replacement, and results were collected under a distinct name.

## 2026-10-10: repaired-SFT two-attempt controls and reasoning baseline

Independent sampling adds three counterexamples (1129_A2, 662_C, 990_E), reaching 22/112, the same pooled count as feedback on different candidates. All three pass bounded independent oracles and 20 repeat wrong-answer executions. The new 1129_A2 oracle enumerates loading orders and moves the train literally, with explicit small-instance bounds; public examples and an order-sensitive hand case pass, alongside the existing oracle tests (12 total). Independent cumulative costs are 8,370 generated tokens, 249,536 prompt tokens, and 818.3945 seconds. Feedback minus independent is +0.44 points in equal-weight problem means, descriptive interval [-4.39, 5.26]. Different candidate counts across problems explain the nonzero problem-weighted difference despite equal pooled totals.

Committed the reasoning baseline protocol and implementation before preparing its bundle (commit c933f65). It uses the unchanged base checkpoint, all 112 screened candidates, the same user prompts/seeds, and one 8,192-token action. Thinking/sampling/budget change together and are labeled a different inference strategy. A token-level boundary parser rejects missing final boundaries, never extracts intermediate JSON, and preserves raw generation and complete cost. Seven boundary tests, eight existing comparison tests, and an actual pinned-tokenizer check pass. The frozen runner checks effective sampling settings and content hashes; an independent result verifier reconstructs every final answer before program judging. Inference is now active on the controls A100; no discovery result yet.

## 2026-10-10: third untrained feedback attempt audited

The third attempt adds four discoveries (1107_D, 1227_A, 709_E, 938_B), all independently audited and repeated 20 times. Cumulative discovery is 15/112, with 9,156 generated tokens, 421,113 prompt tokens, and 460.5511 generation seconds. Ninety-seven candidates remain for attempt four. The matched independent third attempt is still being judged; no new paired feedback-effect claim follows yet. Reports and raw inference are logged to W&B run r8c1xu93.

## 2026-10-10: three-attempt untrained comparison

Independent sampling adds one verified 1195_D2 failure for cumulative 7/112; its new finding passes the independent oracle and 20 repeats. Cumulative independent costs are 9,624 generated tokens, 387,804 prompt tokens, and 488.5425 seconds. Feedback has 15/112 at the same attempt prefix; equal-weight problem-mean difference +7.02 percentage points, descriptive paired-bootstrap interval [1.75, 13.16]. These prefix comparisons are exploratory and correlated, not confirmatory significance tests. The fourth feedback attempt is secured locally and being judged; fourth independent inference is active.

Preserved the exact intermediate auditor used for the SFT independent second-attempt findings: reconstructed bytes match the original recorded SHA-256 `29d17b142265ae1fa1dc350181c92f32a9308dee57e13784f9ba72a17fc78aa8` after removing only the subsequently added prize-assignment oracle. The immutable snapshot and derivation report are archived in W&B run h2fr1cw1. No finding was rerun or changed.


## Completed untrained four-attempt endpoint

Feedback finds 18/112 and independent sampling 11/112. The final rounds add three and four findings respectively; all seven pass independent bounded semantic checks and 20 normal-exit wrong-answer repeats. Final problem-mean difference +6.14 points, paired problem-bootstrap 95% interval [0.00, 13.16], conditional on one development seed. Feedback uses 11,983 generated / 574,770 prompt tokens and 606.8799 seconds; independent uses 12,766 / 513,503 and 647.9136 seconds. Earlier prefixes remain immutable and exploratory. The final interval includes zero, unlike the preceding prefix.

Matched source validation in the companion project is audited: human 10/112, mutation 13/112, +2.63 points [-5.26, 10.53], unequal training and inference token costs. Its audit-bound report is logged at https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/aqiik561.


## Fresh-seed conventional baseline and third SFT feedback attempt

The published-generator manifest was committed before full generation. All 19 generators compiled; 608 slots produced 400 normal-exit, byte-bounded outputs and 208 output-limit events, with 30.3261 generator process seconds. Full candidate judging now runs under the unchanged shared judge. This privileged generator-access condition retains all failed slots and documents construction selection bias. Three scheduling tests and the sandbox seed/validator smoke pass. The initial GitHub push timed out; remote inspection showed the old head, and a later push successfully published through 82627b8.

SFT feedback attempt three reaches 27/112, adding five independently checked findings with 20 wrong-answer repeats each. Cumulative costs: 9,613 generated tokens, 397,264 prompt tokens, 968.5587 seconds. The 167_C oracle uses exhaustive legal power-subtraction moves: official https://codeforces.com/problemset/problem/167/C resolves the dataset's lost exponent. Frozen prompts are unchanged. All 15 oracle tests pass. Matched independent inference is hash-verified and downloaded; its judging is active. Feedback attempt four starts with 85 requests on the same repaired-SFT checkpoint.


## Expanded independent audits and confirmed reasoning runtime loss

Added bounded exact XOR-weight DP and Euler traversal checks, cross-checked against exhaustive small cases; enlarged literal train/digit-pair audit bounds. All 18 oracle tests pass. A completed-trace summarizer now checks candidate coverage, stop rules, input identity, outcome flags, and four-/32-slot arithmetic, while separating actual shared generator work from hypothetical unshared costs. Its full-run positive verification remains pending.

Colab authoritatively removed the reasoning VM after earlier observation failures. The five saved complete rows pass exact prefix verification; a reversed-prefix negative check fails as required. They contain 36,523 generated tokens, four capped/answerless rows, and 1,798.163 measured seconds. No outcomes are discarded. Later unrecovered computation has unknown cost. Recovery requirements are recorded in `docs/reasoning-recovery-v1.md`; replacement execution has not started.


## Three-attempt paired SFT comparison and recovery launch

Independent SFT reaches 28/112 after three attempts; six new positives each pass bounded independent checks and 20 repeat wrong answers. Feedback remains 27/112. The paired whole-problem bootstrap gives feedback minus independent -0.44 points [-6.14, 5.26], with generated token totals 9,613/12,878 and times 968.5587/1,272.8208 seconds. No feedback advantage is established. Independent attempt four launches with 84 requests; feedback attempt four is already in local judging.

The reasoning recovery amendment and runner were frozen at commit 66e8b38 before GPU launch. Real saved artifacts pass full tokenizer/prefix verification in recovery form; altered prefix bytes, runner bytes, amendment, or GPU metadata are rejected. The replacement A100 has been allocated and the original 112-request bundle transferred. Runtime equivalence checks and the next completed prediction are still being observed. Completed original actions must not be resampled; unpreserved work cost remains explicitly unknown.


## Four-attempt SFT feedback and conventional judging complete

Feedback reaches 31/112 after all four attempts; four new findings each pass bounded independent checks and 20 repeat wrong answers. Cumulative cost: 12,748 generated tokens, 537,934 prompt tokens, 1,286.9510 seconds. Independent fourth inference is hash-verified, downloaded, and in local judging. The CLI observer timed out after completion, so saved artifacts were checked without resampling. The source-study GPU was stopped after checking all three adapter backups and exporting its session.

Conventional judging finds 50/112 at four slots and 87/112 at 32. The new trace verifier passes on the full real output, checking coverage, stop rules, identities, flags, and arithmetic. Independent positive audits remain incomplete; do not label the full 87 fully audited. Twelve supported tasks with 62 findings are now in 20-repeat auditing. Oracle extensions use exact single-column/identical-string and one-dimensional bit-table certificates; all 20 tests pass. Larger inputs outside current oracle bounds remain explicit audit work. Raw conventional counts are stronger than model counts despite generator-access and construction-bias caveats; they must not be suppressed.

The conventional-baseline artifact upload initially failed because report and config both used `published-generator-validation-v1.json`. No local files were lost. The logger now disambiguates colliding names and preserves their source paths; the retry run `x2hb04j2` completes with the report, frozen config, and full raw generator/judge archive. Failed run `ykcyq3j2` is retained.


## All conventional findings independently audited

The three completed batches cover exactly 87 positives (62+19+6), each with an independent expected-output/constraint check and 20 normal-exit wrong-answer repeats. Binding the audit reports to the original hashed traces passes; an actual 19-repeat mutation is rejected without writing an audited report. The canonical audited result is logged at https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/shqi8ah2.

Larger inputs are checked through exhaustive cut enumeration for centroids, a proved uncrossing reduction for prizes, the no-blocked-position lamp bound, bounded literal walk/vision enumeration for 331_E2, and a documented quotient-game proof for 167_C. The game characterization matches exhaustive minimax on 3,721 ordered pairs in 0..60. All 24 oracle tests pass. This is targeted independent checking, not a global guarantee about all problem validators. Auditor script hashes are now captured at batch start; the earlier 62-finding batch's hash already matches its actual committed version.


## Final SFT feedback/independent comparison

Both conditions reach 31/112. The independent final round adds three findings on 1053_C, 1195_D2 and 1227_A, each independently checked and repeated 20 times. Feedback minus independent is +0.44 problem-mean percentage points, descriptive 95% interval [-8.33, 10.53], conditional on this split and seed. Independent cumulative generation is 15,508 tokens / 1,536.2276 seconds with 468,348 prompt tokens; feedback is 12,748 / 1,286.9510 with 537,934 prompt tokens. No feedback discovery advantage is established, and lower generated tokens should not be described as uniformly lower total token cost.

## 2026-10-10: extended fresh-sample RLOO schedule frozen

Freeze commit `b269f24` adds the 32-round development protocol and reward-independent problem-balanced scheduler. Its prepared output contains 1,024 groups / 4,096 actions across all 438 context-eligible training sources on 75 problems. Every problem receives 13 or 14 groups; each round has 32 distinct problems. Two source records remain excluded by the existing context audit. Nine targeted schedule/export tests pass.

An independent inspection of every prepared request confirms all file and request hashes, exact original user-only prompts, training-only identities, complete four-sample groups, globally distinct group identities, and 4,096 distinct sampling seeds. The schedule is archived in W&B `o7zqmjnp`: https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/o7zqmjnp. The primary Overleaf manuscript compiles and explicitly labels this as prepared work, not an executed extended optimizer. Persistent optimizer-state handling, resume equivalence and extended rollout/update execution remain required. No new RL reward or validation result is claimed.

## 2026-10-10: AdamW resume helper numerically checked

Commit `3eb3676` introduces ordered-parameter and parent-artifact checks before loading one-group AdamW state. Two local metadata tests pass. A separate CPU process on the active token-control Colab VM ran `scripts/colab/check_optimizer_resume.py` under Torch 2.11.0+cu130, with CUDA hidden and one CPU thread; the GPU training kernel continued independently.

Downloaded report hashes match both committed sources. Resumed weights and moments equal uninterrupted CPU float64 updates exactly; resetting the optimizer yields a different result. A skipped-round receipt retains the same optimizer step count. Twelve negative cases are rejected before fresh optimizer mutation: wrong branch, adapter, round, protocol or file hash; reordered names; changed learning rate; wrong step counter; nonfinite, negative, misshaped or missing moments. Report `reports/online-adamw-resume-check-v1.json`, W&B https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/zbbr20ch. This is a tiny numerical check, not a full Qwen/LoRA resume experiment; extended trainer integration and execution remain outstanding.

## 2026-10-10: first fresh online rollout inputs bound to initialization

`prepare_initial_online_rollout.py` binds round zero's 128 scheduled training requests to the original repaired SFT adapter, checks the schedule and training-export hashes, and verifies that each conversation contains only the original user prompt. A real negative check rejects a token-cap adapter before creating output. The new export and report are archived at https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/8jqmfhsd. No sampling or policy update has run; the extended trainer still requires integration. The preexisting eight-part initial-adapter archive was also rechecked locally against every part hash and its concatenated archive hash; it has not been uploaded to the current VM.

## 2026-10-10: sequence-update numerical integration verified

Commit `d39ebc3` implements one-batch sequence updates and no-signal skipping. The committed diagnostic ran in a separate one-thread CPU process with CUDA hidden on the token-control VM while validation inference continued. Downloaded report hashes match all three helpers and the check script. An independent full-logits loss gives exactly identical updated weights and AdamW moments; completion/EOS alignment, all-group RL denominator, and all successful outputs in the NLL denominator pass. Empty and no-signal batches call no optimizer step and preserve weights and moments. A save/skip/resume sequence matches uninterrupted updates exactly. Duplicate, held-out, excluded, nonfinite-weight and empty-completion inputs are rejected before stepping. Full Qwen/LoRA trainer integration remains outstanding.

Verified report and source artifacts: https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/kh21y7n2.

## 2026-10-10: fresh-round trainer and packaging implemented

Added the online trainer, content-bound execution wrapper and local preparer. The trainer connects the verified sequence-update core and ordered AdamW restoration to the pinned Qwen/LoRA load/save path, preserves each branch independently, and saves complete artifact hashes. Five production pre-model checks pass, alongside seventeen selection/optimizer tests. A real negative packaging attempt rejects old smoke rewards for the newly frozen round zero without creating output. Full Qwen/LoRA integration, successful fresh-round packaging and execution remain outstanding; no extended update result is claimed.

## 2026-10-10: first token-cap audit complete and GPU diagnostic staged

Human-target first-attempt judging completes at 16/112; all sixteen discoveries pass independent checks and twenty repeat wrong answers. Detailed source-study claims are recorded in the companion project and W&B `tu631bvh`. The local report, derived audit inputs and complete audit preserve the same judgment hashes. The paired mutation run remains active.

All eight original SFT archive parts are locally checked, uploaded, remotely reassembled and checked against the frozen archive and adapter hashes. The synthetic Qwen resume diagnostic bundle is staged and all input hashes pass. `reports/online-initial-gpu-staging-v1.json` records staging only; neither that diagnostic nor a fresh RL update has executed. CPU-only reassembly and transfers overlap the active mutation validation session. A downloaded-round verifier is implemented with artifact, selection, probability, parameter and skipped-round checks; it has only passed syntax checks so far and still requires positive/negative artifact tests before use. The manuscript also removes stale statements that described now-completed model/feedback evaluations as outstanding.

The downloaded-round verifier now passes six synthetic artifact tests: complete skipped and updated checkpoints pass; changed downloaded adapter bytes, changed skipped optimizer bytes after resealing, a misshaped parameter signature and an incorrect update denominator are rejected without a verification report. The fixtures use tiny tensors and opaque synthetic optimizer bytes; they do not constitute real Qwen or optimizer-state execution. The verifier checks signature names/shapes/dtypes against saved LoRA tensors and preserves ordered signatures across rounds, while moment deserialization remains the runtime restoration helper's responsibility.

## 2026-10-10: next-round checkpoint binding and diagnostic launcher

`prepare_next_online_rollout.py` requires the immediately preceding verified RLOO result, checks its complete artifact set and verification report, then binds the next frozen training-only request set to that checkpoint. It rejects an attempt to export round 32 before creating output; successful post-update export remains untested because fresh round zero has not executed. The original adapter staging receipt and diagnostic input bundle are archived at https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/6b6b7rqn. A prepared diagnostic launcher refuses incomplete inference or an existing diagnostic output before freeing the previous model and executing the exact staged check. No full-model diagnostic or fresh RL update has run yet.

## 2026-10-10: Qwen resume diagnostic passes; fresh online sampling starts

An extra A100 allocation was refused (session/usage/capacity precondition); no existing or unrelated session was stopped. Mutation target-cap inference completes and all 112 predictions are archived, downloaded and hash-verified before the current A100 is reused. Its local judging is active.

The isolated full-model diagnostic runs on the actual Qwen3-4B LoRA initialization under Torch 2.11.0+cu130 on A100 40 GB. Saved adapter reload, skipped-round weights/moments, restored moments, and a resumed next update all exactly match the uninterrupted path; pre-update token probabilities also match and maximum parameter difference is zero. The report completion and all helper/check-script hashes pass local verification. Synthetic short sequences do not constitute a scheduled research update. W&B https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/h47nhibo. The launcher clears its isolated model namespace afterward.

Fresh round-zero sampling begins from the unchanged original repaired-SFT adapter, never the diagnostic weights. Execution bundle SHA-256 `a873aeaf56614a521cce05cd9b7e8917e7c426e68e980d6ddd5418a7f58c9ea2`; the frozen full-softmax settings are confirmed and the first four actions complete. A read-only observer backs up monotone sample prefixes and verifies complete batches without restarting jobs. The trainer now binds and requires the passed full-model diagnostic. Eleven artifact/preflight tests pass after adding that requirement. No fresh reward or research policy update is complete. The two full-sequence-cap validation conditions remain queued with frozen settings.

## 2026-10-10: parallel training judgment replay passes

The local host exposes 32 logical CPUs and 17 GiB available memory at inspection. The training reward runner now accepts one to four independent problem workers, preserving each sandbox's one-CPU/512-MiB/2.5-second execution limits. Sorted aggregation and original sample order are deterministic. Reports record worker count and elapsed judge wall time separately from overlapping per-action sums. Existing validation jobs continue unchanged.

A replay executes the exact production worker extracted from the committed script on the fixed first sixteen historical training actions (four problems), using four workers. Every judgment field except timing matches the original serial run, including inputs, expected/candidate outputs, statuses, discovery flags and execution counts. The check completes in 27.3804 seconds; this is not a controlled speedup estimate. Report `reports/parallel-training-judge-check-v1.json`. The first fresh reward batch will use four workers after sampling completes. The downloaded checkpoint verifier also reconstructs the objective from saved token probabilities; seven artifact tests pass, including rejection of an altered reported loss.

## 2026-10-11: complete first rewards, local environment and runtime loss

The first fresh rollout is complete and secured: 128 actions on 32 training problems, 11,656 generated tokens, 182,100 prompt tokens, 1,137.9402 generation seconds and no capped actions. W&B https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/lslq0852. Four-worker judging produces 35 verified wrong answers, fourteen mixed groups, sixteen all-zero and two all-one groups. All 128 sequences are eligible; the NLL control selects exactly 35 successes / 876 completion tokens. Both round-zero update bundles are prepared, but no research update has executed.

After an overnight gap, Colab authoritatively reports no active runtimes. Original token-control and reasoning VMs are absent. Automatic backups preserve 67 complete reasoning predictions (428,060 generated tokens and 20,797.8212 measured generation seconds); unpreserved subsequent work has unknown cost. Human full-sequence-cap inference had printed completion for 112 actions (4,852 generated tokens recoverable from local history), but no response artifact was downloaded, so those outcomes cannot be judged. The saved session history and prefix are preserved; explicit recovery amendments are required before replay/resume. Report `reports/colab-runtime-loss-20261011-v1.json`. New A100 and L4 allocations are both rejected for quota or entitlement. The stale read-only reasoning observer was stopped only after server-confirmed runtime loss.

A separate local environment installs Torch 2.11.0+cu130, Transformers 4.57.1, Accelerate 1.10.1 and PEFT 0.17.1. The local RTX 4090 Laptop GPU passes a small exact BF16 multiplication check. Three CPU optimizer-payload integration tests pass; an initial pytest invocation failed through unrelated ROS plugins from inherited PYTHONPATH, and clearing that variable fixes collection. The local full-model resume check is prepared while the pinned base model downloads; no cross-hardware equivalence or local research-update result is claimed.

## 2026-10-11: local full-model check and migration freeze

The pinned model download completes. The actual Qwen/LoRA synthetic diagnostic passes all six save/reload, skip and resume checks on the RTX 4090 Laptop GPU, with zero resumed parameter difference. It does not assert A100/RTX numerical equivalence. Report and environment artifacts: https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/hsjppj33. Fifteen checkpoint, optimizer-payload and trainer-preflight tests pass.

`configs/online-local-execution-v1.json` is committed before local research updates. Both original Colab input bundles are preserved; a separate preparer changes only the bundle/parent paths, binds the successful local diagnostic and amendment, and retains every protocol, objective and reward byte. The first RLOO research update is running. Complete fresh rewards are archived at https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/965bpnbh. The 67-response reasoning prefix, metadata and lost full-token inference history are archived at https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/llo4q7si.

## 2026-10-11: first fresh paired updates complete

Both round-zero branches complete exactly one scheduled optimizer step. RLOO forwards all 128 eligible sequences / 11,656 completion tokens, with 56 nonzero-gradient sequences / 1,755 completion tokens; NLL uses 35 successes / 876 tokens. RLOO takes 104.2349 seconds and peaks at 11,435,362,304 allocated GPU bytes; NLL takes 36.0076 seconds. All 504 saved adapter tensors change and remain finite in both branches. Independent verification reconstructs each loss and checks complete checkpoint hashes, coverage and accounting. Separate CPU deserialization validates all 504 actual AdamW parameter states and exact step counters. Shared pre-update probabilities match exactly for all 876 positive tokens. This is training progress, not a validation comparison. Canonical paired report: `reports/online-round-000-paired-updates-v1.json`.

The next-round exporter passes on the actual verified RLOO endpoint (adapter `4ba00abd9b5357a91d8780e080f5904fea3fb6de3effc9befa40603c787dd69e`). A separate local sampler amendment preserves every request, seed, generation setting and model identity, changing only paths and replacing runtime installation with strict package checks. Round-one sampling starts under committed `configs/online-local-sampling-v1.json`, with each completed response flushed directly to local disk. Its input request SHA-256 is `7a5e89537074b9191b4241221cd0234e00a81faaf480e4ae262b4b5699371bc2`.

Verified first-round RLOO checkpoint/optimizer artifacts are uploaded to https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/94xm1cn5. The NLL checkpoint, optimizer and paired comparison upload also completes at https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/xoxf5609 (12 artifact files). The updated primary manuscript compiles both on Overleaf and locally with Tectonic; a fresh Overleaf diff is clean. Extracted PDF text confirms the 35-success/876-token comparison, GPU amendment and measured update times. Both GitHub repositories are confirmed private.

## 2026-10-11: second fresh batch complete and reasoning prefix reverified

Round 001 sampling completes all 128 scheduled training actions from the verified preceding RLOO adapter on RTX: 9,549 generated tokens, 150,608 prompt tokens, 334.3034 generation seconds and one capped action. Input identities, complete sample hash and archive hash pass; the full sample archive is uploaded at https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/lod7m39j. Four-worker training judging is active. No second update or new validation efficacy result is claimed.

The 67-response reasoning prefix is reconstructed with its original five-response recovery evidence and passes the full token-boundary, seed, prompt, answer and exact-prefix verifier. All original five response bytes remain unchanged. The incomplete prefix contains 428,060 generated tokens, 427,448 reasoning/boundary tokens and 612 answer tokens; 26 capped actions have no closing delimiter and correctly yield empty final answers. This is artifact integrity, not program judging or a performance estimate. Report `reports/reasoning-prefix-067-verified-v1.json`.

Round-001 judging completes: 35 wrong-answer rewards, 16 mixed groups, two all-one, thirteen all-zero and one excluded group. A reference disagreement on 260_B sample 1 excludes that complete four-action group under the existing rule; no reward substitution or selective rerun is performed. All 128 actions retain their generation costs. Eligible update exposure is 124 sequences / 9,386 completion tokens, with 35 positives / 903 completion tokens. Both second-update bundles are prepared with separate verified round-zero parent adapters and AdamW payloads; updates await the GPU after source validation.

## 2026-10-11: semantic training-data defect changes the next action

The round-001 reference disagreement on 260_B prompted a statement-level audit, independently checked against the official problem statement (https://codeforces.com/problemset/problem/260/B). Its input guarantees a unique most-frequent valid date. The supplied validator checks only alphabet and length. Scanning all date windows and independently enumerating all 1,095 valid calendar dates agree: one of six human construction witnesses (`32--020120`) contains no valid date; all six mutation witnesses pass this targeted check. The human source hash is `1ac3b0d78e82b53917812ef99fe5ed148bb207aecbff3968063a168f06331b48`. The original supervised GPU token audit confirms inclusion (1,051 full tokens). It appears once in the matched 221-example human export and three times in each human token-cap multiset. Seven historical exports contain it.

The original judge reproduces a wrong-answer label on that semantically invalid input: validator acceptance plus agreement between two references was insufficient. A tied-date action in round 001 was already excluded in its entirety; another action in that group contains a forbidden period and was correctly invalid. Four independent calendar/format/overlap tests pass, including exhaustive counting-route agreement on all valid dates. The first sample test incorrectly expected three occurrences; enumerating its windows established two, and the expectation was corrected. The audit also distinguishes lexical rejection from semantic counting (a punctuation-containing action must remain invalid even though it contains date substrings).

`configs/online-data-audit-hold-v1.json` records that no further updates under this initialization/schedule should run pending corrected data and a separately versioned protocol. Round-one updates have not executed. Both source full-cap inference runs are retained as diagnostics and independent evaluation audits continue; no existing result is silently discarded. A valid replacement input `01-01-2013` is independently unique and causes the affected program to print `1-1-2013` instead of `01-01-2013`; repeat verification is underway. The frozen source exports are unchanged. Broader semantic guarantees must also be reviewed before corrected training.

The repaired 260_B witness passes twenty normal-exit wrong-answer repeats with independent calendar constraints and expected output (`reports/prophecy-witness-repair-audited-v1.json`). A 75-problem training-only semantic review inventory is prepared; its keyword sentences are review aids, not an audit result. `docs/semantic-data-correction-v1.md` records corrected exports, symmetric source reauditing and new training protocols as required next work. The human full-cap fourteen findings all pass bounded independent semantic checks and twenty wrong-answer repeats each; mutation judging is still active.

The full-cap source diagnostic is complete: human 14/112 versus mutation 6/112, with all twenty positives independently audited and twenty normal-exit wrong-answer repeats each. The secondary paired report binds both recovery verifications, the lost-cost record and the training-defect disclosure. Mutation-minus-human equal-problem mean is -7.02 pp with descriptive interval [-13.16, -1.75]. These are historical development diagnostics, not corrected-data results. All active GPU jobs are complete; no round-one update has run after the semantic data hold.

## 2026-10-11: first broader semantic review and staged witness correction

Twenty-five further training problems receive a focused statement/validator review, with content hashes and enforcement notes in the primary repository. Three additional gaps are reproduced with actual supplied validators: 1506_F admits unreachable same-layer targets; 331_D2 admits a campus bound of 1001 despite D2 limits of 1000; 147_B admits 301 rooms despite the restored official limit of 300. All 23 stored human/mutation witnesses on these three tasks pass the specific supplements. 1311_C omits a per-letter answer bound, but the existing 8192-byte input cap proves total presses below that bound; changing the cap requires revisiting this conclusion.

Fifteen targeted tests pass, including agreement between the triangular delta criterion and exhaustive tiny paths. Twenty-five new reviews plus the existing 260_B audit leave 49 training tasks. The source-hash-bound 260_B repair overlay is materialized into separate candidate exports: 440 human / 223 mutation rows, with exactly one human target and its witness hash changed. An independent comparison confirms unchanged prompts/program identities and all mutation rows. Implemented supplements check 22 human and 13 mutation rows. Both manifests are explicitly not training-ready; matching, tokenizer exposure and broader review remain outstanding. The original online data hold is unchanged.

Focused review reports, reproduced omissions, exact first-audit helper bytes, correction overlay and both staged candidate datasets are archived at https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/z83i9yb4. This artifact retains the distinction between reviewed guarantees, implemented supplements and pending whole-dataset work.

## 2026-10-11: hack-domain distinction and four verified repairs

Eighteen further training problems receive focused statement/validator source review (`semantic-static-review-batch03-v1.json` in the primary repository), bringing coverage to 44/75, with 31 remaining. The official 1236A statement permits general contest inputs with 1..100 cases but restricts submitted hacks to one. The supplied validator admits multiple cases. Three human witnesses and one mutation witness use multiple cases; these are general-domain wrong answers, not evidence of valid single-case hacks.

The new executable audit extracts each original case separately and finds a single-case counterexample for every affected program. All four replacements pass the supplied validator, an independent enumeration of feasible counts of the two operations, both content-addressed references, and twenty normal-exit wrong-answer repeats. Seven local tests supplement the prior fifteen: the count oracle agrees with recursive state search on all 1,331 triples in [0,10]^3, and shape/domain checks distinguish general inputs from hacks. All 22 pass. No final-test execution or training occurred.

The new supplement enforces the stated single-case hack domain for future corrected protocols. Historical data are unchanged; the v1 candidate exports also contain these multi-case witnesses and require further correction. Repair evidence and progress are archived at https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/dzo77w3o. New exports, matching/tokenizer audits, the remaining reviews and retraining are still required.

## 2026-10-11: focused review complete and corrected cohort rebuilt

The final31 focused statement/validator reviews identify no additional omissions. Coverage is exactly75 training problems with no duplicates or omissions, using the previously verified formula-image repairs where needed. This is not a formal proof of all validators. The v2 repair overlay combines four human and one mutation replacement for unchanged source programs. New candidate exports contain440 human and223 mutation rows. Exact tokenization retains438/440 human and223/223 mutation rows. Deterministic matching again selects221 examples per source on59 problems; a separate identity comparison verifies all442 selected programs match the historical cohort. Corrected per-pass target tokens are27210 human and58331 mutation; total tokens332673 and365048. Equal examples remain unequal token exposure.

The first token reports (v2) mistakenly defaulted descriptive prompt metadata because candidate manifests inherit it by parent hash. Revised v3 audits verify the parent manifest and correctly record public_pass and the statement-repair hash; every per-row token count and eligibility is unchanged. The first matching attempt stopped at a report-writing Path type error after writing candidate files; its incomplete directory is preserved and the fixed script ran into a fresh canonical directory. Three resealed negative fixtures (omitted required repairs, duplicate source, mismatched witness hash) are rejected before export creation. Training remains held pending full validator replay and a corrected training protocol.

Full replay subsequently completed: all663 corrected inputs across75 training tasks pass supplied validators and applicable semantic supplements, with zero failures. Independent export comparison confirms only the five intended targets and witness hashes changed. Canonical evidence and all four candidate datasets are archived at https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/0uo95j5p. New corrected training/reward protocols and fresh runs remain required; no old online update was resumed.

## 2026-10-11: corrected data promoted and fresh SFT launched

The promotion script verifies coverage/report hashes, every candidate identity and witness against the663-row successful validator replay, supplemental checks, input byte limits and tokenizer provenance. It creates four separate supervised exports without changing historical artifacts. A new full-human recipe retains the original seed, three epochs, LoRA16/alpha32, learning rate1e-4, accumulation4, BF16 and8192-token no-truncation limit. Expected exposure is1314 examples/forwards,1880442 full tokens and177996 target tokens, with330 optimizer steps. Initialization is the pinned fresh Qwen3-4B base, not an affected checkpoint.

The local GPU was occupied by a different project, so it was left alone. Colab successfully allocated A100-SXM4-40GB with Torch2.11.0+cu130. The recipe and runtime wrapper were committed and pushed as primary6030705 before launch. `icips-corrected-sft-v2` is server-confirmed BUSY executing the frozen wrapper; local CLI handle54260 writes outputs/sft-human-semantic-v2/colab-training.log. This is launch evidence, not completion or efficacy. Frozen bundle/request and promotion evidence: https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/vk1wz73l. The old online data hold remains active; corrected RL needs a separately frozen reward/training protocol after verified corrected SFT.

## 2026-10-11: corrected reward judge and integration check

Added a separate SemanticVerifiedJudge without changing historical VerifiedJudge. The8192-byte cap precedes parsing, preserving the1311_C constraint argument. Known invalid semantic inputs produce invalid_input with zero downstream executions; passing a supplement still requires the original validator, references and output checker. Unreviewed tasks are rejected before component compilation. Eleven new tests plus the prior22 pass (33 total). A real sandbox260B integration rejects32--020120 and accepts the verified01-01-2013 replacement as a normal-exit wrong answer from the same candidate.

The versioned corrected reward runner binds its code, supplemental code, review/validator evidence and allowed promoted source manifests, and verifies the original construction parent for reference/source provenance. The old runner and held online protocol are unchanged. This new runner has syntax checks but has not yet processed a complete fresh rollout batch; that integration remains required before corrected RL updates. Evidence: https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/z5lns437. Corrected SFT is server-confirmed BUSY and has emitted training losses through at least step72/330; no completion or validation result is claimed.

## 2026-10-11: epoch-one recovery backup and final verifier prepared

Corrected SFT continues on the same A100 session, with observed losses through at least step171/330. The checkpoint at step110/epoch1 was downloaded without interrupting training. Its110 logged losses,504 adapter tensors and504 optimizer states pass finite/step checks; all252 LoRA B tensors are nonzero. Scheduler, RNG and training arguments are also retained, but resume equivalence is not yet tested. W&B recovery artifact: https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/4mlpc6ac. This is not the selected endpoint.

A separate completion verifier and remote archive script are prepared and syntax-checked. The verifier will require exact dataset/token/exposure hashes,330 finite logged steps and all504 expected adapter names/shapes before declaring training complete. The final endpoint is still running; independent validation remains outstanding. No new scientific result requires a manuscript claim at this backup milestone.

## 2026-10-11: corrected validation protocol frozen

The initial corrected SFT validation pass is frozen before training completion: the same112 validation programs across19 problems, exact existing first-attempt requests/states, generation settings, seed and inference/judge script hashes. The preparer requires the independently verified final330-step corrected checkpoint and binds its adapter hash into a new manifest. It preserves episode state for subsequent four-attempt controls. An actual negative invocation using the epoch-one backup is rejected before creating any inference export. The final model has not yet been evaluated; final test remains untouched.

The epoch-one W&B upload is now confirmed complete (10 artifact files), retaining adapter, optimizer and recovery state. The existing SFT run has emitted losses through at least step245/330. The new protocol/preparer are ready for the verified final result, rather than an intermediate checkpoint.

## 2026-10-11: corrected SFT final checkpoint verified; validation launched

The original training CLI completed successfully at330 steps/epoch3. The downloaded126216748-byte result archive matches remote SHA256 e1f3c4fcbda7a36f85c063341dafd8e86e8a6860ae0c4ef554162f5943961420. Independent verification passes exact GPU tokenization,438 included/2 excluded examples on75 tasks,1314 forwards/examples,1880442 input tokens,177996 completion tokens,330 finite logged losses,504 expected finite adapter tensors and252 nonzero B tensors. Trainable parameter accounting also matches. Training seconds911.389974; peak allocated20620501504 bytes. The final adapter is b33e4423f655f47be776e08601ed782256de5c01bd47943bff329d41d3d8d831. W&B final report/history/archive upload: https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/b7gq8s9y.

The verified result passes the pre-frozen validation preparer. Exactly the existing112 first-attempt requests are retained under outputs/episodes-sft-semantic-v2/round-000. Input archive SHA256 eb18bc667441a19cd7bd459ceee3cf947a6c8b4821d241c57792587446d555c4. The hash-checking runtime wrapper was committed as576d6a6 before launch; it runs the unchanged inference script and archives completion outputs. Existing A100 session icips-corrected-sft-v2 now executes validation, CLI handle47182, log outputs/episodes-sft-semantic-v2/round-000/colab-inference.log. No judged validation outcome or efficacy claim yet; no final-test execution. Old RL updates remain held until a separately frozen corrected protocol is ready.

Final corrected SFT W&B upload completed successfully (7 artifact files plus330-step history). Both remote PDFs compile with the verified training measurements; validation generation has started on the existing session.

## 2026-10-11: corrected inference preserved and source replication launched

Corrected SFT validation inference is complete and independently checked: 112 ordered responses across 19 validation problems, 3,430 generated tokens, 132,877 prompt tokens, 344.8 generation seconds and no token-cap truncations. The downloaded archive matches the server SHA-256. The CLI reported an observation timeout after successful server completion; no responses were regenerated. Execution judging is running, and all positive findings still require independent semantic and repeat audits. [Inference artifacts](https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/3e0kgtq0).

Corrected matched-source training is running sequentially on a second A100 (`icips-source-semantic-v2`), starting each condition from the pinned fresh base model. Frozen inputs use 221 examples on 59 common tasks per source and the same three-epoch, 168-step recipe. Planned exposure is 81,630 human versus 174,993 mutation target tokens, and 998,019 versus 1,095,144 total input tokens. Equal examples do not equalize tokens. The input bundles and root-only trainer adaptations are archived in [W&B](https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/7eycxdin); endpoint verification and common validation remain pending.

The corrected matched human-source endpoint is downloaded and independently verified: 168 steps over three epochs, 663 example forwards, 998,019 input tokens, 81,630 target tokens, 504 correctly shaped finite adapter tensors and 252 nonzero LoRA B tensors. Training took 471.9 seconds. Adapter SHA-256 is `5c0114c3dbb0e9f375afc1975e1ba30aa2728f1930f803a279d0450ffbb5302e`. The mutation condition is now training from a fresh base on the same A100. [Human endpoint artifacts](https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/m2nacadc). No source-validation comparison is yet available.

## 2026-10-11: corrected baseline first attempt independently audited

Corrected full-human SFT first-attempt validation is complete and audited: 14/112 verified wrong answers across nine of 19 problems; 82 accepted responses, 14 invalid inputs and two candidate runtime errors. All 14 positives pass independent constraint/expected-output checks and 20 normal-exit wrong-answer repeats. Generation used 3,430 tokens and 344.8 seconds. This is a single-seed development baseline, not a demonstrated gain over a control. [Audited evidence](https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/16yc85lo).

The corrected matched-source first-attempt validation protocol is frozen before inference. It preserves the same 112 requests, generation settings and seed; only independently verified final 168-step endpoints are eligible. Actual intermediate-checkpoint and wrong-condition fixtures are rejected before output creation. Human inputs are prepared; mutation preparation follows endpoint verification. [Frozen validation evidence](https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/0m1g5dup).

## 2026-10-11: corrected source endpoints verified and paired inference launched

Both corrected matched-source endpoints are now downloaded and independently verified: each completed 168 steps and 663 example forwards on the same A100 from the same pinned fresh base and seed. Human exposure is 998,019 input/81,630 target tokens; mutation exposure is 1,095,144 input/174,993 target tokens. Training took 471.9 and 491.4 seconds respectively. Both have 504 correctly shaped finite adapter tensors and 252 nonzero LoRA B tensors. [Human archive](https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/m2nacadc), [mutation archive](https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/6kh6kaj2).

A local verifier initially rejected mutation because it compared the condition alias `mutation` to the canonical dataset label `synthetic_mutation`. The separately versioned fix changes only that mapping, passes on both endpoints, and reproduces the original human verification exactly apart from the verifier hash. The frozen validation protocol has an explicit verifier-only amendment; training data, recipes, checkpoints and inference settings are unchanged.

The training kernel was restarted after endpoint downloads and verification to release retained model memory. The same VM retains both adapters and frozen inputs. The paired validation runner is launched; local inference verification, judging and independent positive-finding audits remain required.

## 2026-10-11: corrected online schedule and resume check

The corrected online RLOO protocol is frozen for 32 rounds, 32 groups per round and four actions per group (4,096 fresh actions total), with the matched-success NLL control retaining its own optimizer state. The reward-independent schedule covers all 75 eligible training problems and 438 sources. Fresh tokenization of the promoted corrected export matches all prior per-row counts. Initialization is the independently verified corrected SFT endpoint; the semantic reward protocol and learning implementations are hash-bound. An isolated full-model save/reload/optimizer-resume diagnostic is launched on a separate A100 before any research update. [Frozen schedule and diagnostic inputs](https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/y86vslum).

Corrected matched human-source inference completed and is independently verified: 112 responses, 2,576 generated tokens, 132,877 prompt tokens, 257.8 generation seconds and no truncations. Its archive is downloaded and saved in [W&B](https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/gh4spwqg); local judging is running. Mutation inference continues on the same A100. Source performance and comparison remain pending.

The new A100 rejected two full-archive uploads with TLS EOF. Checksummed 16 MiB chunks transferred successfully and reconstructed the identical 126,216,748-byte checkpoint archive before diagnostic launch. No model training was repeated during transport recovery.

The first diagnostic CLI lost its connection during its own setup before dispatching the script; server status remained idle at the completed assembly step. Retrying on the same VM retained all input hashes and overwrite guards. The retry printed the diagnostic start marker and began fetching the pinned base weights; completion remains pending.

## 2026-10-11: corrected resume verification and audited human-source endpoint

The corrected full-model resume diagnostic has completed and is independently checked: saved/reloaded weights, optimizer moments and pre-update log probabilities agree exactly, and no-signal steps preserve state. The downloaded archive matches its server hash and contains 504 finite adapter tensors and 504 finite optimizer states. These synthetic diagnostic updates are excluded from research training. The first frozen 128-action corrected-policy rollout is launched from the untouched corrected SFT endpoint; no research optimizer update has executed. [Resume evidence](https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/5q0i8q0u).

Corrected matched human-source validation is complete and audited: 14/112 discoveries, all independently checked and reproduced as 20 normal-exit wrong answers. Generation used 2,576 tokens and 257.8 seconds. [Audited human-source result](https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/m5tu9f5l). Mutation validation is still executing; its CLI disconnected, but read-only Jupyter API inspection confirms the kernel is busy and byte-identical prefix growth confirms progress. Eighty completed responses are backed up. The CLI status label derives from local process tracking and must not be treated as authoritative kernel execution state.

## 2026-10-11: corrected paired source validation and complete RL samples

Corrected equal-example source validation is complete and independently audited: human 14/112 versus mutation 12/112. All 26 positives pass independent input/output checks and 20 normal-exit wrong-answer repeats. Mutation minus human has a problem-mean difference of -1.75 percentage points, with descriptive paired-bootstrap 95% interval [-8.77, 5.26] over 19 problems. This single-seed development result does not establish a source advantage. Human/mutation generation uses 2,576/13,787 tokens and 257.8/1,362.4 seconds; five mutation responses reach the cap and remain charged. Training target exposure also differs (81,630/174,993). Corrected token-budget controls and repeated seeds remain outstanding. [Audited comparison](https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/od7p5mr9).

The first corrected RL sampling batch completes all 128 actions, using 9,186 generated tokens. Its archive and preserved prefix match exactly and are saved in [W&B](https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/75340wyy). Corrected semantic judging yields 38 wrong-answer rewards among 128 eligible actions (15 mixed, 14 all-zero, three all-one groups). These are training signals, not independently audited validation findings. No corrected research optimizer update has completed. The detached paired-update launcher preserves separate branch outputs and refuses retries over existing state; 22 targeted provenance/judge/subprocess tests pass. The source-study A100 is released after both checkpoints and inference outputs were archived; the RL A100 remains allocated for the next updates.

## 2026-10-11: first corrected paired update verified

The first corrected online round is complete and independently verified for both branches. RLOO uses 128 sequences (60 with nonzero advantages); success-NLL uses the same 38 positive sequences and 979 completion tokens. Both perform one optimizer step on the A100, taking 46.2 and 21.5 seconds. Each endpoint has 504 finite changed adapter tensors and 504 correctly mapped finite AdamW states. All 979 shared pre-update token log probabilities agree exactly. Both complete archives match their remote hashes and are saved locally; [W&B evidence](https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/dmybeykc) is fully synced, including both complete checkpoint/optimizer archives. These are training checks, not validation efficacy or the fixed 32-round endpoint.

The next fresh 128-action batch is sampling from the verified RLOO checkpoint. Wrong-round parents and the original SFT adapter are rejected before preparing outputs. The first client launch failed during DNS/bootstrap; no remote worker log existed. A guarded retry launched the sampler, and two completed actions were observed. Existing logs prevent duplicate launches. No final-test execution has occurred.

## 2026-10-20: RLOO learning-rate pilot (negative)

Frozen protocol `configs/online-rloo-lr-pilot-v1.json` (8 rounds, lr 1e-5 and 5e-5, local RTX 4090, round 0 reuses the semantic-v2 round-0 rewards from the same SFT policy and seeds). The first launch crashed at round 4 (lr 1e-5, success-NLL) because the disk filled during `torch.save`; the partial round was removed, superseded checkpoints are now pruned by the orchestrator, and the run resumed from the last complete round without resampling. Validation k=8 evaluation of init and the four endpoints finds no RLOO advantage over init or over the matched success-NLL control at either learning rate (all problem-bootstrap 95% intervals include zero); see `docs/status.md`, `reports/rloo-lr-pilot-v1.json` and [W&B](https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/gnqgwjur). Decision: do not proceed with the RL paper.
