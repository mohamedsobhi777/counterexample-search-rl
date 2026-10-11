# Current research state — 2026-10-11

Two corrected online rounds are now complete and independently verified for both branches. The second batch contains 128 fresh actions (8,848 generated tokens, 852.0 seconds), with 32 semantic execution rewards, fifteen mixed groups, fifteen all-zero groups and two all-one groups. RLOO forwards all 128 sequences with gradients from 60; success-NLL uses 32 successes and 739 completion tokens. The second updates take 43.3/17.4 seconds and bring each branch to two cumulative optimizer steps. All 504 saved adapter tensors and 504 AdamW states pass verification. Later-round pre-update probabilities differ because the parents have evolved separately. These are training checks, not validation efficacy or the fixed 32-round endpoint. [Paired evidence](https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/2elk67uk).

The original RL VM disappeared after the second sampling batch and rewards were saved. Both parent archives were restored with exact hashes on another A100, and all completed samples were restored without inference replay. A first update attempt rejected newer library versions before model loading; its inputs and logs are preserved. Installing the pinned dependencies and using fresh processes allowed both updates to complete without resetting optimizer state. The third fixed rollout has launched from the verified RLOO endpoint (128 scheduled fresh actions). [Recovery record](https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/0vrjic47).

All four corrected source token-cap models are trained, downloaded and independently verified. Target-cap human/mutation exposure is 77,303/78,232 target tokens, 990,980/442,421 full tokens and 166/67 steps. Full-cap exposure is 999,716/999,520 full tokens, 81,654/154,932 target tokens and 166/152 steps. Each condition retains all 221 programs on 59 tasks. The unchanged frozen 112-program validation is now running; eighteen human-target responses were observed, and a later 31-response prefix is saved locally. Three CPU archive/process tests and an actual rejection of historical inference artifacts pass. Every positive will require independent semantic checks and twenty repeat wrong-answer executions. No corrected cap discovery comparison is available yet. [Four-model verification](https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/4ifyrvgs).

The research goal remains active: final fixed RL endpoints, repeated seeds, model-generated source controls, broader evaluation, demo/release preparation and manuscript development remain outstanding. The separate source paper remains conditional on an independent contribution. No final-test programs have been executed.

Earlier entries below are historical progress records.

The first corrected online round is complete and independently verified for both branches. RLOO uses 128 sequences (60 with nonzero advantages); success-NLL uses the same 38 positive sequences and 979 completion tokens. Both perform one optimizer step on the A100, taking 46.2 and 21.5 seconds. Each endpoint has 504 finite changed adapter tensors and 504 correctly mapped finite AdamW states. All 979 shared pre-update token log probabilities agree exactly. Both complete archives match their remote hashes and are saved locally; [W&B evidence](https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/dmybeykc) is fully synced, including both complete checkpoint/optimizer archives. These are training checks, not validation efficacy or the fixed 32-round endpoint.

The next fresh 128-action batch is sampling from the verified RLOO checkpoint. Wrong-round parents and the original SFT adapter are rejected before preparing outputs. The first client launch failed during DNS/bootstrap; no remote worker log existed. A guarded retry launched the sampler, and two completed actions were observed. Existing logs prevent duplicate launches. No final-test execution has occurred.

Earlier entries below are historical progress records.

Corrected equal-example source validation is complete and independently audited: human 14/112 versus mutation 12/112. All 26 positives pass independent input/output checks and 20 normal-exit wrong-answer repeats. Mutation minus human has a problem-mean difference of -1.75 percentage points, with descriptive paired-bootstrap 95% interval [-8.77, 5.26] over 19 problems. This single-seed development result does not establish a source advantage. Human/mutation generation uses 2,576/13,787 tokens and 257.8/1,362.4 seconds; five mutation responses reach the cap and remain charged. Training target exposure also differs (81,630/174,993). Corrected token-budget controls and repeated seeds remain outstanding. [Audited comparison](https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/od7p5mr9).

The first corrected RL sampling batch completes all 128 actions, using 9,186 generated tokens. Its archive and preserved prefix match exactly and are saved in [W&B](https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/75340wyy). Corrected semantic judging yields 38 wrong-answer rewards among 128 eligible actions (15 mixed, 14 all-zero, three all-one groups). These are training signals, not independently audited validation findings. No corrected research optimizer update has completed. The detached paired-update launcher preserves separate branch outputs and refuses retries over existing state; 22 targeted provenance/judge/subprocess tests pass. The source-study A100 is released after both checkpoints and inference outputs were archived; the RL A100 remains allocated for the next updates.

Earlier entries below are historical progress records.

The corrected full-model resume diagnostic has completed and is independently checked: saved/reloaded weights, optimizer moments and pre-update log probabilities agree exactly, and no-signal steps preserve state. The downloaded archive matches its server hash and contains 504 finite adapter tensors and 504 finite optimizer states. These synthetic diagnostic updates are excluded from research training. The first frozen 128-action corrected-policy rollout is launched from the untouched corrected SFT endpoint; no research optimizer update has executed. [Resume evidence](https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/5q0i8q0u).

Corrected matched human-source validation is complete and audited: 14/112 discoveries, all independently checked and reproduced as 20 normal-exit wrong answers. Generation used 2,576 tokens and 257.8 seconds. [Audited human-source result](https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/m5tu9f5l). Mutation validation is still executing; its CLI disconnected, but read-only Jupyter API inspection confirms the kernel is busy and byte-identical prefix growth confirms progress. Eighty completed responses are backed up. The CLI status label derives from local process tracking and must not be treated as authoritative kernel execution state.

The corrected online RLOO protocol is frozen for 32 rounds, 32 groups per round and four actions per group (4,096 fresh actions total), with the matched-success NLL control retaining its own optimizer state. The reward-independent schedule covers all 75 eligible training problems and 438 sources. Fresh tokenization of the promoted corrected export matches all prior per-row counts. Initialization is the independently verified corrected SFT endpoint; the semantic reward protocol and learning implementations are hash-bound. An isolated full-model save/reload/optimizer-resume diagnostic is launched on a separate A100 before any research update. [Frozen schedule and diagnostic inputs](https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/y86vslum).

Corrected matched human-source inference completed and is independently verified: 112 responses, 2,576 generated tokens, 132,877 prompt tokens, 257.8 generation seconds and no truncations. Its archive is downloaded and saved in [W&B](https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/gh4spwqg); local judging is running. Mutation inference continues on the same A100. Source performance and comparison remain pending.

Corrected full-human SFT first-attempt validation is complete and audited: 14/112 verified wrong answers across nine of 19 problems; 82 accepted responses, 14 invalid inputs and two candidate runtime errors. All 14 positives pass independent constraint/expected-output checks and 20 normal-exit wrong-answer repeats. Generation used 3,430 tokens and 344.8 seconds. This is a single-seed development baseline, not a demonstrated gain over a control. [Audited evidence](https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/16yc85lo).

The corrected matched-source first-attempt validation protocol is frozen before inference. It preserves the same 112 requests, generation settings and seed; only independently verified final 168-step endpoints are eligible. Actual intermediate-checkpoint and wrong-condition fixtures are rejected before output creation. Both inputs are prepared and identical by request/state bytes; the paired validation job has been launched after preserving both training endpoints. [Frozen validation evidence](https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/0m1g5dup).

Both corrected matched-source endpoints are now downloaded and independently verified: each completed 168 steps and 663 example forwards on the same A100 from the same pinned fresh base and seed. Human exposure is 998,019 input/81,630 target tokens; mutation exposure is 1,095,144 input/174,993 target tokens. Training took 471.9 and 491.4 seconds respectively. Both have 504 correctly shaped finite adapter tensors and 252 nonzero LoRA B tensors. [Human archive](https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/m2nacadc), [mutation archive](https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/6kh6kaj2).

A local verifier initially rejected mutation because it compared the condition alias `mutation` to the canonical dataset label `synthetic_mutation`. The separately versioned fix changes only that mapping, passes on both endpoints, and reproduces the original human verification exactly apart from the verifier hash. The frozen validation protocol has an explicit verifier-only amendment; training data, recipes, checkpoints and inference settings are unchanged.

Earlier milestone records below are chronological evidence and may describe states superseded by this update.

Corrected SFT completed and independently verified:330 steps/3 epochs,438 included examples,exact177996 target-token exposure,504 finite adapter tensors. Final adapter b33e4423f655f47be776e08601ed782256de5c01bd47943bff329d41d3d8d831. Frozen112-program validation inference launched on the same A100; findings not yet judged. [Training run](https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/b7gq8s9y).

Corrected reward judge:33 targeted tests and a real sandbox invalid/valid260B integration pass. A separate hash-bound reward runner is prepared; full fresh-rollout integration is pending. Corrected SFT continues on its existing A100 session. [Judge evidence](https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/z5lns437).

Corrected SFT job launched on Colab A100 (`icips-corrected-sft-v2`), fresh pinned base/LoRA, original3-epoch recipe, frozen330-step endpoint. Four corrected exports promoted after663/663 validator passes; training completion and independent validation remain pending. Old online RL stays held. [Frozen inputs](https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/vk1wz73l).

Latest corrected-data milestone: all75 focused reviews complete; all663 candidate inputs pass supplied validators plus applicable supplements. Five verified witness repairs preserve source identities; token eligibility438 human/223 mutation and matching221 per source across59 tasks are verified. New training/reward protocols and fresh runs remain outstanding; historical conditions remain diagnostic. [Evidence](https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/0uo95j5p).

Latest semantic review: 44/75 training problems reviewed; 31 remain. Four 1236A multi-case witnesses (three human, one mutation) have verified single-case replacements matching the stated hack domain. All 22 targeted tests pass. Earlier candidate exports need these additional repairs; training remains held. Evidence: [W&B audit](https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/dzo77w3o).

Semantic correction progress: 25 additional focused statement/validator reviews complete (26 including 260B; 49 remain). Three further validator gaps are reproduced and supplemental checks pass 15 targeted tests. Separate candidate exports stage the one verified human-target repair while preserving all prompts and source identities; they are explicitly not training-ready. See the primary `docs/semantic-guard-batch01.md` and corresponding audit reports.

**Current priority — semantic training-data correction:** one 260B human witness contains no valid date, violating the official unique-date guarantee. Its inclusion in the original GPU training audit and source-study human exports is confirmed; all six mutation witnesses for this problem pass the targeted check. Further updates under the existing online protocol must not execute. Prepared round-one bundles remain preserved but unexecuted. Existing models/results are development diagnostics pending corrected exports, broader constraint audits and replication.

The research goal remains active. Both private repositories and Overleaf drafts are maintained. No final-test programs have been executed. The first one-update RL diagnostic establishes no improvement over supervised initialization; extended training and stronger controls remain required. A second paper remains conditional on an independent source-transfer contribution.

The recovered full-token source pair is now complete and independently audited: human 14/112 versus mutation 6/112, with all twenty positives passing semantic checks and twenty repeat wrong-answer executions. The secondary canonical report includes recovery costs and the known training-target defect. These are historical diagnostics, not corrected-data results. All GPU jobs have completed; the next work is the semantic-data correction plan.

## Latest execution state

Colab runtimes were lost. The completed fresh 128-action reward batch, all trained adapters, and 67 reasoning responses are preserved locally and in W&B. A full-token human-source validation run printed 112 completions but its responses were not downloaded; its 4,852 generated tokens are recorded as lost work, with unknown measured runtime and no judged outcomes. Recovery/replay requires explicit amendments. The local RTX 4090 Laptop GPU passes the full Qwen/LoRA exact-resume diagnostic. Both online update branches complete the first scheduled round under a frozen hardware/path amendment and pass actual adapter/optimizer verification. Shared pre-update probabilities match on all 876 successful completion tokens. RLOO/NLL updates take 104.2/36.0 seconds. Fresh round-one sampling completes 128 actions (9,549 tokens); training judgment completes with 35 wrong answers and one excluded reference-disagreement group (124 eligible actions). Both second-update bundles are prepared with their respective saved optimizer states. No 32-round endpoint or new validation result is available. The preserved 67-response reasoning prefix passes full token-boundary and recovery verification, but remaining inference and program judgments are outstanding. Earlier execution updates below are historical and superseded by this dated state.

## Data and training

- Pinned crosswalk: 78 training / 20 validation / 23 final-test tasks. Human construction yields 441 records on 75 tasks; stability screening retains 440. Validation construction yields 114 records on 19 tasks; screening retains 112. Repeat consistency does not prove determinism. The excluded 1291_E validator also misses a solvability constraint.
- Mutation construction yields 225 records on 60 tasks; screening retains 223 on 59. All 666 original human/mutation records and their references have zero exact matches against 37,614 held-out source hashes. Near duplicates and pretraining contamination remain unresolved.
- Nine missing statement images on eight tasks have individually reviewed, content-addressed repairs. Other illustrative placeholders remain; this is not a complete statement audit. Seven human and ten mutation targets in the full screened exports exceed the initial 2,048-token action cap. Larger-budget evaluation remains necessary.
- Repaired full-human Qwen3-4B SFT completes 330 steps / three epochs on 438 examples across 75 tasks, with two context exclusions, 900.8 training seconds, loss 0.8367. Weights and logs are downloaded and verified in `outputs/sft-human-repaired-v1`. This jointly changes filtering, repairs, and prompt alignment; it is not a single-factor ablation.
- Matched source conditions each contain 221 examples on the same 59 tasks and initialize independently from the same pinned base/seed. Both completed 168 steps / three epochs and pass complete hash, GPU-token-audit, measured-exposure, and finite-weight checks. Actual human exposure: 663 examples, 998,124 input tokens, 81,735 target tokens. Mutation: 663 examples, 1,095,249 input tokens, 175,098 target tokens. Equal examples do not imply equal tokens or difficulty. See the companion repository's reports and `configs/source-validation-v1.json`.

## Verified development evaluation

All discovery counts below use the same 112 screened candidates on 19 problems. Every positive finding in these completed prefixes has a bounded independent oracle and 20 repeat wrong-answer checks. These are targeted audits, not benchmark-wide correctness proofs. All comparisons remain conditional on this development split and one seed.

| Checkpoint / search | Completed attempts | Found / 112 | Generated tokens | Generation seconds |
|---|---:|---:|---:|---:|
| Untrained / feedback | 4 of 4 | 18 | 11,983 | 606.9 |
| Untrained / independent | 4 of 4 | 11 | 12,766 | 647.9 |
| Repaired SFT / feedback | 4 of 4 | 31 | 12,748 | 1,287.0 |
| Repaired SFT / independent | 4 of 4 | 31 | 15,508 | 1,536.2 |
| One-step RLOO | 1 | 18 | 5,709 | 550.5 |
| One-step successful NLL | 1 | 16 | 4,428 | 430.8 |
| Matched human-source SFT | 1 | 10 | 2,641 | 263.5 |
| Matched mutation-source SFT | 1 | 13 | 8,990 | 894.4 |

Repaired-SFT and untrained first attempts find 19 and five respectively (3,519 versus 3,280 generated tokens). The same-checkpoint independent and feedback first actions match exactly. A later fresh-runtime replay reproduces all 112 repaired-SFT predictions and all 112 program judgments except timing. Original outputs and audits are preserved.

Completed four-attempt untrained feedback minus independent sampling: +6.14 percentage points in equal-weight problem means, descriptive paired-bootstrap 95% interval [0.00, 13.16]. Counts are 18 versus 11. All seven newly found fourth-attempt cases pass their bounded independent checks and 20 repeats. The third-attempt prefix gave +7.02 points [1.75, 13.16]; earlier correlated prefixes are exploratory and do not supersede the finished endpoint. See `reports/base-four-attempt-feedback-comparison-v1.json`.

Two-attempt repaired-SFT feedback minus independent: +0.44 points, interval [-4.39, 5.26]. Both find 22, on different candidates; unequal candidate counts per problem explain the nonzero problem-weighted difference. Lower generated-token cost in this prefix does not establish a general feedback benefit. See `reports/sft-two-attempt-feedback-comparison-v1.json`.

One-step RLOO minus successful-NLL: +1.75 points [-1.75, 5.26]; RLOO minus initial SFT: -0.88 [-4.39, 2.63]; NLL minus initial SFT: -2.63 [-5.26, 0.00]. All intervals include zero. Equal maximum action caps do not imply equal realized costs. See the three `reports/one-step-*-v1.json` files.

The matched source comparison is complete and audited: human 10/112, mutation 13/112. Mutation minus human is +2.63 problem-mean percentage points, descriptive 95% interval [-5.26, 10.53]. Every positive passes an independent bounded check and 20 repeats. Equal examples do not equalize training or inference tokens; no general source advantage is established. The companion audited comparison binds frozen checkpoint/training/evaluation identities and complete positive-finding audits. W&B: https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/aqiik561.

Earlier initial-SFT two-by-two prompt results remain preserved: original prompt base/SFT 0/11 discoveries, public-pass prompt 6/13, after screening. That earlier public-pass comparison uses unequal realized token costs (3,309/7,071). Do not merge these runs with the repaired-prompt conditions. See the experiment log and original reports.

## Policy-update evidence

The corrected training sampler produced 128 actions on 32 training problems, four per source: 39 wrong answers, 63 accepted, 25 invalid, one runtime error. All groups are eligible: 20 mixed, ten all-zero, two all-one. The earlier 14 samples affected by inherited generation defaults are invalidated and preserved; never train on them.

RLOO completed one full-batch on-policy AdamW step at learning rate 1e-6, sequence-summed leave-one-out loss, no KL, no dropout, denominator 128 including constant groups. All 504 adapter tensors are finite and changed; old log probabilities and optimizer state are secured. The independent successful-NLL control completed one step on the same 39 successful trajectories from the original adapter. All 1,645 shared pre-update token log probabilities match exactly. The two updates share rollout cost and step count, not optimizer token exposure. See `docs/reinforcement-learning-protocol.md`; this recipe is a pipeline diagnostic, not the extended training schedule.

## Active jobs and next actions

1. The original reasoning VM was removed by Colab. Five saved rows pass exact token/config verification. Recovery is now launched on `icips-reasoning-recovery-v1` with the frozen amendment `configs/reasoning-recovery-v1.json`, preserving those bytes and skipping completed requests. The replacement runner checks identical GPU model, Torch, and effective generation configuration before continuing. The first automatic backup confirms that all original metadata fields (including GPU, Torch and effective generation configuration) match, and that all five preserved rows are byte-identical. The recovered run has now completed request six (7,317 generated tokens), and automatic backup observation six secures all six rows. Full inference remains incomplete. The original five rows cost 36,523 tokens and 1,798.163 measured seconds; unrecovered later work has unknown cost. Full verification must pass `--recovery-manifest configs/reasoning-recovery-v1.json` and check all recovery artifacts before judging.
2. SFT feedback completes all four attempts at 31/112, fully audited. Four new findings (one 1334_D, three 39_H) each pass independent checks and 20 repeats. Independent fourth inference completes 84 requests; its saved prediction SHA-256 is `55be30f753e0e94e4563d80a0906c4492a7f01eab0917784efc318161aa51bc9`, and its archived result is secured in `outputs/episodes-sft-repaired-independent-v1/inference-003`. Local judging and all three new independent findings audits are complete at 31/112. Final SFT feedback-minus-independent difference is +0.44 points [-8.33, 10.53]; no discovery advantage is established. The owned source-study VM is now stopped after verifying all three local adapter backups and exporting its history. Provision future training separately once its protocol is frozen.
3. Both untrained four-attempt conditions and the matched source first-attempt comparison are finished and audited. Preserve all original prefix reports.
4. Add explicit full-token/target-token source controls, model-generated sources, and repeated seeds. The full-human development SFT is not a matched source condition.
5. Freeze and run extended RL with fresh on-policy samples, preserved optimizer state where applicable, and a documented successful-trajectory control. Do not reuse the one-step batch as fresh on-policy data. Complete reasoning and larger-budget controls alongside training.
6. Expand the benchmark, audit remaining statement/validator semantics, freeze final evaluation decisions, execute final evaluation, and prepare the reproducibility release and supported-problem demo. Public release/submission is not part of routine private synchronization.

## Evidence links

- [Completed four-attempt untrained comparison](https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/3wrvsig1)

- [Three-attempt untrained comparison](https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/s090bnom)
- [Two-attempt SFT comparison](https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/zepsnaw9)
- [One-step policy comparison](https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/sbojx0k6)
- [Complete baseline judgment replay](https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/x4id38fj)
- [RLOO optimizer artifact](https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/homi8jyp)
- [Successful-NLL optimizer artifact](https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/3rrmm32c)
- [Repaired full-human SFT](https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/mq1l9hm2)
- [Matched human-source training](https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/1b7tja7g)
- [Matched mutation-source training](https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/jh0grsaz)
- [Audited matched human-source validation](https://wandb.ai/mohamedsobhi777/human-bug-transfer/runs/tda5xcot)

Use `env -u PYTHONPATH uv run pytest` for relevant tests and `uv run --extra tokenization` for tokenizer-only work. Follow `docs/workflow.md` for Overleaf drift checks. Raw data, checkpoints, and outputs remain ignored. Preserve unrelated local/Colab jobs. A Colab observation timeout is not job failure: inspect the same session's completion files and hashes before any retry. The exact intermediate auditor for SFT independent attempt two is archived by its matching SHA-256 in `outputs/audit-script-snapshots`; see `reports/sft-independent-audit-script-provenance-v1.json`.

Exact intermediate-auditor snapshot: https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/h2fr1cw1

## Conventional generator baseline and statement audit

`configs/published-generator-validation-v1.json` freezes 32 fresh-seed proposal slots per problem (four-slot prefix included) before execution. All 19 instrumented generators compiled. Of 608 proposals, 400 are normal-exit outputs within 8,192 bytes and 208 hit the output cap. This is not a validity or discovery result. Generated inputs, full execution records, hashes and source copies are secured in `outputs/published-generator-validation-v1`; summary `reports/published-generator-input-bank-v1.json`. Generation took 30.3261 process seconds, shared across candidates. Same-seed reproducibility, different-seed variation, and validator acceptance pass the sandbox smoke; three scheduling tests pass. Input bank evidence: https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/dszkyy3l.

Conventional judging completes in `outputs/published-generator-judged-v1`: 50/112 at four slots, 87/112 at 32. The unchanged `VerifiedJudge` stops each candidate on success or infrastructure/reference failure. The completed-trace summarizer passes real positive-path coverage, stop-rule, input, event, and cost checks. All 87 positive findings now pass independent expected-output/constraint checks and 20 repeat normal-exit wrong answers. Three audit reports cover 62, 19 and six findings. `scripts/bind_generator_audits.py` checks their exact coverage against hashed original judgment traces, input identities, expected tokens and all repeat events; a real incomplete-19-repeat negative check is rejected. The canonical report is `reports/published-generator-validation-audited-v1.json`. The baseline gets published generator source/settings, and cohort construction partly used those generators. Do not present it as equal-information random testing or hide invalid/oversized slots. No final-test execution occurs.

The new 167_C finding exposed a lost exponent in the dataset statement (`ak` means `a^k`, verified at https://codeforces.com/problemset/problem/167/C). The bounded independent oracle explicitly enumerates legal power-subtraction and modulo moves and passes the public sample, zero states, symmetric inputs, and invalid-input checks. All 15 finding-oracle tests pass. Existing prompt/config hashes remain frozen; record this ambiguity as a limitation and plan a separately versioned statement repair before subsequent studies.

[Audited three-attempt SFT feedback result](https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/np1ynsdo)

The fourth SFT feedback inference completed all 85 requests; prediction SHA-256 `a2091d40da769e6517ba499a6a1fc02c11bbbab25ed27d8331d49ffdf07016c2` matches its completion record. Its result archive is secured and hash-checked in `outputs/episodes-sft-repaired-feedback-v1/inference-003`; local judging is complete at 31/112, with all four new findings audited.

Expanded conventional-finding oracles pass 18 tests: exact reachable-XOR-weight DP agrees with explicit tiny bit arrangements; a lexicographic Hierholzer traversal agrees with exhaustive tiny Euler-walk search; literal train simulation now allows larger graphs within a three-million-operation bound, and direct digit-pair enumeration permits up to one million pairs. Large wizard-game findings now use the proved quotient-game characterization in `docs/wizard-game-audit-proof.md`, cross-checked against exhaustive minimax on 3,721 small ordered pairs. `scripts/summarize_generator_baseline.py` is prepared to verify completed trace coverage and separately account shared generator versus actual judge costs; full positive-path verification now passes on the completed judge traces.

[Verified reasoning-prefix backup and recovery record](https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/0y2hb4wd)

Recovery artifacts passed an end-to-end prefix integrity check, explicitly marked incomplete; modified saved bytes, runner, amendment, and GPU metadata were rejected. Report `reports/reasoning-recovery-artifact-check-v1.json` is an artifact test, not evidence of completed replacement-GPU inference. The full-run verifier now requires the exact frozen amendment for any resumed result.

[Audited three-attempt paired SFT comparison](https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/o3q99ce1)

A read-only periodic backup observer runs locally with output `outputs/episodes-base-thinking-v1/automatic-backup-v1`; it saves monotone prediction snapshots by SHA-256 and preserves completed inference artifacts when available. Observer failures never restart or stop the remote job. The first snapshot is secured; see `reports/reasoning-recovery-runtime-v1.json`.

The latest audit suite passes 20 tests, including exact one-column and identical-string certificates and one-dimensional bit-table certificates. These certify only their stated cases; they are not full replacement problem oracles.

[Audited four-attempt SFT feedback](https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/0gnl29od)

[Provisional conventional-baseline counts and complete raw artifacts](https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/x2hb04j2). The earlier run `ykcyq3j2` failed artifact creation because report/config basenames collided; its logged metrics are retained, but it has no research artifact. The logger now assigns distinct names only to colliding basenames and records original paths.

## Completed conventional positive audit

All 87 generator findings pass. New large-input checks enumerate every relevant tree cut per candidate centroid, scan all nondominated two-runner prize assignments, certify the no-blocked-position lamp lower bound, enumerate vision-matching graph walks with an explicit state cap, and use a proved periodic subtraction-game characterization for large wizard inputs. The graph oracle matches the official E2 sample's edge-length convention. Exhaustive small-instance cross-checks and constraint tests pass: 24 finding-oracle tests total. Auditor hashes are captured before executing a batch, protecting attribution from later edits; all earlier audit hashes remain verified against their committed versions.

[Audited conventional baseline and all three audit batches](https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/shqi8ah2)

Both SFT four-attempt endpoints are complete and audited. Independent uses 15,508 generated / 468,348 prompt tokens and 1,536.2276 generation seconds; feedback uses 12,748 / 537,934 and 1,286.9510 seconds. Report `reports/sft-four-attempt-feedback-comparison-v1.json` preserves the final paired bootstrap and cost curves. All earlier prefixes remain immutable. The primary paper now includes a compact table of completed four-attempt model and four-/32-slot conventional results, with privileged generator access explicitly labeled.

[Completed four-attempt paired SFT comparison](https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/d489yob7)

## Prepared extended RLOO development schedule

`configs/online-rloo-development-v1.json` freezes 32 fresh rounds, 32 distinct problems per round, four actions per source, and two independently evolving optimizer branches initialized at the original repaired SFT checkpoint. The generated schedule covers all 438 context-eligible sources on 75 training problems, with 13 or 14 groups per problem (1,024 groups / 4,096 actions). It contains only user prompts and training identities; no assistant targets or reward-based selection. Two targeted schedule tests pass. The extended optimizer and resume equivalence checks remain to implement before execution; these artifacts are not a new RL training result. See `docs/online-rloo-development-v1.md` for the no-signal skip rule, successful-trajectory control, limitations and remaining scope.

The ordered AdamW restoration helper now passes two metadata tests and an actual CPU numerical check on Torch 2.11.0+cu130, including exact resumed/uninterrupted weights and moments and twelve rejected invalid cases. The full extended trainer and Qwen/LoRA integration remain unfinished. Report: `reports/online-adamw-resume-check-v1.json`.

The actual sequence-update core now passes a tiny CPU causal-language-model integration check: independent full-logits gradients produce identical weights and moments, EOS/prompt alignment and both objective denominators pass, skipped and empty batches call no optimizer step, and resumed updates match uninterrupted updates exactly. Five invalid input cases are rejected. Source hashes are verified in `reports/online-sequence-update-resume-check-v1.json`. This is not a full Qwen/LoRA GPU integration result.

The full scheduled-round trainer and local reward/parent-state packaging are implemented (`73c25fa`). Five production pre-model provenance/selection tests and seventeen existing selection/optimizer tests pass. A real attempt to package the old smoke batch into the new round zero is rejected. `scripts/colab/check_qwen_online_resume.py` is prepared to test actual Qwen/LoRA save-reload, skipped-round state and resumed updates on synthetic short sequences, but has not run. Fresh rollout/update execution and full integration verification remain outstanding.

Original SFT adapter and Qwen diagnostic inputs are now staged on the active token-control VM, with remote archive, adapter and per-file input hashes checked. The diagnostic has not run. Six synthetic artifact tests pass for the new downloaded-round verifier, including both update and skip outcomes and four rejection cases.

The actual Qwen/LoRA A100 resume diagnostic now passes: saved adapter reload, skip-state preservation, restored moments, next-step weights/moments and pre-update probabilities are all exact; maximum parameter difference is zero. Report `reports/qwen-online-resume-check-v1.json`, [W&B](https://wandb.ai/mohamedsobhi777/counterexample-search-rl/runs/h47nhibo). It uses synthetic short sequences, not a research reward batch. The trainer now requires this bound diagnostic report. Fresh round-zero sampling has started at the unchanged original SFT adapter, with a read-only incremental backup observer. No fresh reward batch or online research update is complete.
