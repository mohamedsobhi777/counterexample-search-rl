# Research protocol — initial version, 2026-10-10

## Question and status

Can execution-guided training improve counterexample discovery on unseen human programs under matched inference and execution budgets?

The user approved starting this research direction and creating its private code and Overleaf projects. Method details remain hypotheses to test. No novelty or performance claim has been established.

## Method

Each episode receives a problem statement and a candidate program. The policy proposes a test input and observes structured feedback from an independent execution service. A fixed input validator checks the problem constraints. A trusted reference implementation and an appropriate output checker determine whether the candidate fails. The policy cannot modify these components. Initially, we restrict the task to deterministic, non-interactive problems with straightforward output checking.

We will first establish a supervised baseline from verified trajectories, then investigate reinforcement learning. The primary reward is a valid, verified counterexample. Alternative rewards for additional failures across a training-only submission pool are experimental variants, not established contributions. Concrete inputs are the initial action representation; executable generators are a later option if the pilot demonstrates a need.

We will compare sequential feedback with independent sampling and compare reinforcement learning with supervised training on matched successful trajectories. Search budgets, model checkpoints, context limits, and feedback access will be recorded. A failure to discover a counterexample does not establish program correctness.

## Evaluation

The evaluation unit is a problem with one or more candidate submissions. Training, validation, and test sets will be separated by problem, with checks for duplicated statements and code. Public data may have appeared in model pretraining; this limitation will be documented rather than described as eliminated.

Primary outcomes are verified bug discovery as a function of token and execution budgets, aggregated by problem. Secondary outcomes include input validity, wall-clock cost, and counterexample size. Wrong answers, crashes, and timeouts will be reported separately. Reference disagreements and infrastructure failures will be excluded from success counts and audited.

Baselines include random and boundary-value stress testing, mutation-based search where suitable, an untrained model with the same tools, supervised fine-tuning, and reinforcement learning. Relevant published methods will be assessed for reproducibility. Ablations isolate feedback, reward terms, and exposure to successful trajectories. Confidence intervals will resample problems rather than treating submissions from one problem as independent. Repeated training seeds will be planned after throughput measurements.

## Milestones

1. Read the closest related work in full and build a contribution/overlap matrix.
2. Audit data availability, licenses, problem overlap, and trustworthy validators/oracles.
3. Freeze a small development pilot and run conventional and untrained-model baselines.
4. Measure token, execution, memory, and wall-clock costs before choosing final model size and run counts.
5. Freeze the main split manifests, metrics, and experiment configurations before training comparisons.
6. Run the controlled study, audit failures, and preserve immutable artifacts.
7. Write results and limitations from logged evidence; release reproducible artifacts and a supported-problem demo when ready.

## Separation from companion paper

This paper studies the learning method and search efficiency. The companion project studies training-data provenance and transfer. Data-source comparisons become a separate paper only if they provide a substantial independent result.

## Resources

RTX 4090 Laptop GPU, approximately USD 700 Nebius credits, and Colab Pro are available. The user is open to expanding compute. Initial Qwen3-4B rank-16 LoRA training and the first two-by-two prompt/model validation are complete. Measured training and inference costs, pinned recipes, and active jobs are recorded in `docs/status.md`; this initial protocol is not the authoritative execution log.

## Initial related work

- CodeHacker: https://arxiv.org/abs/2602.20213
- Test Cases Scaling: https://arxiv.org/abs/2609.03955
- UOJ-Bench: https://proceedings.mlr.press/v306/xu26co.html
- CodeContests data: https://github.com/google-deepmind/code_contests

These are starting points verified during the initial discussion, not a complete literature review.
