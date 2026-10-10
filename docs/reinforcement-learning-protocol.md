# Training-only policy optimization: implementation plan

## Purpose and boundaries

Train the repaired supervised checkpoint using the fixed execution judge, then compare against both the unchanged checkpoint and supervised learning on the same sampled successful outputs. This is an implementation of existing group-relative policy optimization ideas, not a claimed new RL algorithm. The first rollout batch is a plumbing and reward-variance check, not the full study.

Alternatives considered: directly reuse stored construction witnesses (not RL); put candidate programs and the judge on the GPU VM (unnecessary coupling and a different execution environment); or alternate GPU sampling, the established local sandbox judge, and GPU updates. Use the third. Keep policy requests, judge data, and optimizer inputs separately hashed. Never send construction witnesses or reference code in policy requests.

## Initial rollout export

Start from the pinned repaired human training export and its exact tokenizer audit, cross-checking the training partition manifest. Select one eligible source from each of 32 training problems using a fixed hash ordering before seeing rollout rewards. Four independent completions per source give 128 actions. Every action receives the same public-pass-aware prompt; this first batch is single-turn. Full training must extend beyond this initial batch and include the planned execution-feedback trajectory controls.

Use the saved repaired SFT adapter (SHA-256 `655b2e074e6ccb8b60c623ee39a42a64f821f2e474e827e54c53b069ee720f0e`) and pinned Qwen3-4B revision. Sample at temperature 1 with no top-k or nucleus filtering, no thinking, at most 2,048 completion tokens and 8,192 context tokens. Exclude over-context prompts explicitly rather than truncating. This rollout sampling distribution differs from the frozen development evaluation distribution; keep both recorded. Preserve exact prompt/completion token IDs, the EOS termination, sampling seeds, checkpoint hash, and raw responses for later log-probability checks.

## Rewards and updates

Judge only training programs with the existing fixed validator, two references, and checker. Binary reward one requires a normally exiting wrong answer; malformed output, invalid input, acceptance, and candidate execution failures get zero. An infrastructure/reference failure excludes the entire affected group from optimization; record it rather than invent a policy reward. Report groups with all-zero, all-one, and mixed rewards. Do not resample only unsuccessful groups until reward appears.

Before any optimizer run, freeze the objective, clipping, normalization, KL/reference choice, learning rate, and update count in a versioned configuration, and test token masks, advantage signs, unchanged-policy ratios, and checkpoint identity. Preserve the rollout-policy log probabilities; do not silently treat samples from an older checkpoint as newly on-policy. A batch with no reward variance cannot demonstrate a useful group-relative policy update and must be reported as such.

The same sampled successful outputs form the matched supervised control. Retain all generated actions and costs, including failures; distinguish equal-update, equal-target-token, and equal-rollout-compute comparisons. No validation or final-test examples may enter either optimizer. Reasoning-enabled and larger-action-budget controls remain required for the broader study.

## Sources consulted

- DeepSeekMath (GRPO): https://arxiv.org/abs/2402.03300
- TRL's GRPO documentation (implementation options and objective variants): https://huggingface.co/docs/trl/grpo_trainer

These sources motivate a known baseline. The local/cloud execution separation is an engineering choice, not evidence of research novelty. Exporting prompts is not an RL training result.

## Frozen first-update objective

For the first optimizer check, use REINFORCE Leave-One-Out (RLOO), following the multi-sample estimator in Ahmadian et al., section 2.3: https://arxiv.org/html/2402.14740v2. This selects a known policy-gradient baseline rather than implementing clipped multi-epoch GRPO before the on-policy pipeline is verified.

For each four-sample group, advantage is its binary reward minus the mean reward of the other three samples. The loss is minus the advantage times the sum of completion-token log probabilities (including EOS), averaged over all eligible sequences. Do not divide each sequence by its length or standardize group rewards. Constant-reward groups contribute zero policy gradient but remain in the denominator. Exclude complete groups affected by judge or context failures.

`configs/rloo-smoke-update-v1.json` freezes one full-batch AdamW step, learning rate 1e-6, zero weight decay, gradient-norm cap 1, no dropout, and KL coefficient zero. All log probabilities and gradients must be computed at the sampled checkpoint before the single optimizer step. Save those pre-update token log probabilities and verify the initial adapter hash. This avoids stale-trajectory ratios; subsequent updates require newly sampled trajectories and a separately frozen training schedule. The zero-KL one-step check is not evidence that extended KL-free optimization is stable. If rewards have no variation, report that result without manufacturing an update.

Before running the optimizer, verify the token alignment and gradients on the GPU stack. Completion losses must exclude prompt prediction positions and include actual EOS tokens. Preserve the same successful sampled completions for the matched supervised control. The optimizer is implemented and its first one-step run completed. The prepared bundle records exact trainer, helper, reward, and starting-adapter hashes. Result collection verifies weights, optimizer state, and pre-update token log probabilities. This pipeline check does not establish improved validation behavior. The matched successful-trajectory control is now completed and independently verified; fresh evaluation remains required.

## Frozen matched-success one-step control

Before fresh validation, `configs/success-control-smoke-v1.json` fixes a success-only sequence negative-log-likelihood update. Start at the same repaired SFT adapter, never at the RL-updated adapter. Reuse exactly the 39 successful trajectories selected from the completed 128-action reward batch, including successes in all-one groups. No resampling or construction targets. Verify the success file equals the full eligible batch filtered by reward one.

Use the same optimizer, learning rate 1e-6, one full-batch step, no dropout, and gradient-norm cap 1. Sum completion-token log probabilities including EOS and average over the 39 successful sequences. This retains the RL objective's within-sequence length weighting. A token-mean NLL and per-sequence length-normalized NLL are alternatives; neither is silently substituted. Equal steps and shared rollout compute do not equal optimizer token exposure: 1,645 successful completion tokens versus 7,895 eligible RL completion tokens. Record actual costs. Preserve separate reports and checkpoints. Both updated adapters need fresh validation before any efficacy comparison; this one-step diagnostic cannot substitute for extended training.

The matched-success check completed one step in 34.2 seconds. Its downloaded result passes hash, tensor, loss-reconstruction, and trajectory-coverage checks in `scripts/verify_update_result.py`. All 1,645 shared pre-update completion log probabilities equal the RLOO run exactly. See `reports/success-control-smoke-v1.json`. This confirms execution of the control, not validation efficacy.

## Completed one-step development comparison

All three first-attempt conditions are now judged: initialization 19/112, RLOO 18/112, successful-NLL 16/112. Positive findings have bounded independent oracles and 20 repeat checks. The problem-cluster intervals for all three paired differences include zero; no RL improvement is established. Actual generated tokens are 3,519 / 5,709 / 4,428, respectively. See `reports/one-step-rloo-vs-success-control-v1.json` and the two initialization comparisons. A same-runtime unchanged-SFT replay reproduces all 112 prediction fields except timing exactly.

The next training schedule must be frozen separately, preserve optimizer state if continuing AdamW, collect fresh on-policy samples for each RL update, and retain a documented successful-trajectory control. Reusing this batch for repeated uncorrected policy-gradient steps is not authorized by the one-step protocol. Complete the existing multi-attempt evaluation controls alongside that work.

## Baseline controls before extended training

The repaired-SFT two-attempt feedback and independent conditions each find 22/112, on different candidate subsets. Feedback uses 6,509 generated tokens versus 8,370 for independent sampling. Equal problem weighting gives feedback minus independent +0.44 percentage points, descriptive 95% interval [-4.39, 5.26]. This does not establish a general feedback advantage. All three new independent findings pass bounded oracles and 20 repeat checks. Complete four-attempt trajectories remain required.

The separate reasoning baseline is frozen in `configs/reasoning-baseline-v1.json` and `docs/reasoning-baseline-design.md`. It uses the untrained checkpoint, one 8,192-token action, documented thinking sampling settings, and strict token-level final-answer extraction. This is a stronger strategy control with changed sampling/budgets, not an isolated thinking ablation. Raw reasoning and final-answer tokens are fully charged.

## Extended schedule prepared

The four-attempt SFT comparison is complete: both conditions find 31/112, with problem-level uncertainty including zero. The next separately frozen schedule is [online-rloo-development-v1.md](online-rloo-development-v1.md), with `configs/online-rloo-development-v1.json` and `reports/online-rloo-schedule-preparation-v1.json`. It prepares 32 fresh rounds / 4,096 actions over all 438 eligible sources on 75 training problems. The extended trainer, persistent optimizer-state resume checks and rollout execution remain outstanding. This supersedes only earlier statements that the four-attempt controls are incomplete; it does not amend the completed one-step artifacts.
