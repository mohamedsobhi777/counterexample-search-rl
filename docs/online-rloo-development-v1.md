# Extended fresh-sample RLOO development experiment

The one-step diagnostic establishes execution, not efficacy: initialization, RLOO and successful-NLL found 19, 18 and 16 of 112 validation candidates. Complete four-attempt SFT feedback and independent sampling each found 31. The next experiment must extend training without relabeling old samples as on-policy or selecting checkpoints from new validation results.

## Decision and alternatives

Use 32 fresh rollout rounds, each with 32 training programs from distinct problems and four independent actions per program: 4,096 planned actions. Start both optimization branches anew from the repaired SFT checkpoint, not either one-step diagnostic checkpoint. Continue each branch's own AdamW moments across rounds. This is an extended single-turn development baseline; multi-turn execution-feedback training, repeated seeds and final testing remain separate required work.

Alternatives are repeated gradient steps on the old batch, which would need an explicitly different off-policy estimator, or adding clipped updates and a reference-policy KL penalty immediately, which changes several mechanisms at once. Extend the already numerically checked single-step RLOO estimator first. A KL-free 32-round run is not a claim of general stability or a reproduction of KL-regularized RLHF. Record learning dynamics and costs, and retain regularization controls in the broader study. RLOO is an existing method; see [Ahmadian et al., section 2.3](https://arxiv.org/html/2402.14740v2).

## Frozen sampling and selection

Use the same pinned base revision, repaired training export, tokenizer audit and partition manifest as the repaired SFT initialization. Context eligibility requires inclusion in the SFT audit and prompt length plus 2,048 at most 8,192. All source identities and prompt hashes must match their audited training records. Never export assistant targets, reference programs or construction witnesses to the sampling VM.

Hash-order eligible problems using seed 20261012, then take consecutive cyclic blocks of 32 from that fixed order. Each round contains distinct problems; across 1,024 scheduled groups, problem counts differ by at most one. Independently hash-order candidate sources within each problem and cycle through them on successive visits. This balances problem exposure without inspecting rewards. Freeze all 32 rounds before collecting new samples. Each group and sample seed includes its round identity, so repeated source visits are fresh requests.

Sample four actions from the current RLOO branch, temperature one, full softmax (top-p one, top-k zero, min-p zero, repetition penalty one), thinking disabled, at most 2,048 generated tokens and 8,192 total context tokens. Record effective generation settings, exact prompt and sampled token IDs, EOS/length termination, seed and sampled adapter hash. Explicitly charge all generated tokens and invalid actions. The existing local execution sandbox judges only training programs. Normal-exit wrong answers receive one; ordinary policy failures receive zero. Infrastructure or reference failure excludes the entire four-action group. No reward-dependent replacement or extra sampling is allowed.

## Two optimization branches

For RLOO, perform at most one full-batch step per fresh round at the exact sampled adapter. Use reward minus the other three samples' mean; sum completion-token log probabilities including actual EOS, and divide by all eligible sequences, including zero-advantage groups. Keep learning rate 1e-6, AdamW betas (0.9, 0.999), epsilon 1e-8, zero weight decay, gradient-norm cap one, no dropout, no reward standardization, no sequence-length normalization and KL coefficient zero. Save pre-update token log probabilities. Never update twice from one round.

For the matched successful-NLL branch, take exactly the successful eligible actions from the same RLOO-generated round, including all-one groups. Start from that branch's own current checkpoint and moments. Minimize completion sequence NLL averaged over successful sequences, with the same optimizer settings. After the first round, these are intentionally supervised off-policy examples for this branch; its weights must not be required to equal the RLOO sampler. This compares two learning rules on a shared RL-selected data stream, not two independently on-policy algorithms or an independently sampled rejection-SFT pipeline.

If every RLOO advantage is zero, preserve its weights and optimizer state without calling AdamW.step; momentum alone must not move a no-signal policy. Independently skip NLL when no eligible successes exist. Count scheduled rounds, actual optimizer steps and tokens separately: equal round count does not imply equal optimizer steps or token exposure. Abort on nonfinite weights/gradients or broken provenance; preserve evidence and record any corrective amendment before resuming. Do not extend training because reward or validation is disappointing.

## Resume and verification

Every round must bind the schedule, parent branch checkpoint, parent optimizer state, ordered trainable parameter names/shapes, reward artifacts and exact trainer bytes. Reload moments with the same parameter mapping; do not silently reset AdamW. Save both adapter and optimizer after each successful update, and an explicit unchanged-parent receipt for skipped branches. Sampling for round r+1 uses the verified RLOO output of r, regardless of the NLL branch. Preserve interrupted outputs; only resume from verified complete boundaries. Client observation timeouts do not justify restarting a live computation.

Required implementation checks include causal token alignment, advantage signs, unchanged-policy probabilities, resume versus uninterrupted AdamW updates, incorrect-parent rejection, skipped-step moment preservation, exact positive-subset coverage and training-only selection. These checks and the extended optimizer are not yet completed; freezing a schedule is not training completion.

## Evaluation and remaining scope

Select each branch's endpoint after the 32 scheduled rounds, including any documented no-update rounds; do not pick the best intermediate validation checkpoint. Evaluate the unchanged initialization and both endpoints on the same frozen 112-program development cohort under first-attempt and four-attempt feedback/independent protocols. Audit all positive findings, report realized inference/training/judge costs and paired whole-problem intervals. Training reward curves alone do not establish transfer. Final-test execution, broader benchmarks, regularization and multi-turn training controls, repeated seeds, reproducibility and demo/release work remain outstanding.

## State-restoration implementation check

`src/cexsearch/optimizer_resume.py` now binds the ordered trainable parameter signature, optimizer file and adapter hashes, branch, protocol, parent round and actual AdamW step count before loading. It rejects differing hyperparameters, incomplete/malformed/nonfinite moments and parameter-order changes. This is necessary because PyTorch's optimizer loader does not use parameter names to determine the mapping; see [the 2.11 API documentation](https://docs.pytorch.org/docs/2.11/generated/torch.optim.Optimizer.load_state_dict.html).

`reports/online-adamw-resume-check-v1.json` records an actual Torch 2.11.0+cu130 CPU float64 test: resumed weights and moments exactly equal uninterrupted updates, a reset-optimizer negative control differs, a skipped-round receipt preserves the step count, and twelve invalid cases fail before mutating a fresh optimizer. Two local metadata tests pass. This check uses tiny parameters and does not establish end-to-end Qwen/LoRA or GPU resume equivalence. The helper is now wired into `scripts/colab/train_online_round.py`; no fresh online RL update has run. Full Qwen/LoRA integration verification remains required.

## Online trainer implementation

`prepare_online_update.py` packages the exact scheduled request set, completed fresh rewards, branch-specific adapter and (after round zero) a complete parent optimizer result. The remote wrapper checks the trainer bytes before execution. The trainer rechecks artifact identities, derives objective weights from complete reward groups, validates tokenized prompts and completions, and applies the numerically checked sequence-update core. Later NLL rounds accept their own weights; RLOO requires the sampler's exact weights. Saved outputs include adapter, optimizer, ordered-parameter receipt, pre-update probabilities, update counters/costs and a completion manifest hashing every output file. Skipped rounds preserve adapter files and existing optimizer bytes.

Five tests execute the production pre-model checks: constant groups remain in the RLOO denominator; the NLL branch accepts its own weights and all-one successes; incorrect RLOO sampling weights, modified bound inputs and rewards from another rollout are rejected. Seventeen existing selection, success-control and optimizer-receipt tests also pass. A real attempt to package the old smoke rewards with the new round-zero rollout is rejected before creating output. These are artifact/selection checks, not full trainer or GPU resume verification. No positive fresh-round packaging run is yet possible because that round has not been sampled or judged.

## Actual model integration and launch

The original repaired Qwen3-4B LoRA adapter now passes the isolated A100 save/reload diagnostic in `reports/qwen-online-resume-check-v1.json`. A skipped round preserves weights and moments; the next update after adapter and AdamW reload exactly matches uninterrupted weights, moments and pre-update probabilities (maximum parameter difference zero). This uses synthetic short sequences and does not establish full scheduled reward packaging or training efficacy. Both the tiny numerical check and this full-model report are bound into new optimizer bundles and checked against helper bytes by the trainer. Fresh round-zero sampling is underway at the unchanged original SFT adapter; no fresh online research update is complete yet.
