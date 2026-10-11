# Learning Efficient Counterexample Search with Execution Feedback

**Status:** corrected supervised fine-tuning and its independently audited development baseline are complete (14/112 first-attempt discoveries). A fresh 32-round RL protocol and matched-success control are frozen; full-model optimizer-resume checks pass, and three paired update rounds are independently verified with preserved optimizer states. Runtime recovery reused saved samples and exact parent checkpoints. The fourth batch is judged and preserved; its paired updates need replay after another confirmed runtime loss. Corrected RL efficacy and final-test evaluation remain unfinished. See [current status](docs/status.md).

**Data correction (2026-10-11):** focused review of all 75 training problems led to four human-witness repairs and one mutation-witness repair on 260B and 1236A, preserving program identities. All 663 corrected candidate inputs pass the supplied validators plus applicable semantic supplements. New runs use separately versioned corrected exports; earlier runs remain development diagnostics. Further updates under the historical online protocol remain held.

## Research question

Can execution-guided training improve counterexample discovery on unseen human programs under matched inference and execution budgets?

## Projects

- Private code repository: https://github.com/mohamedsobhi777/counterexample-search-rl
- Overleaf manuscript: https://www.overleaf.com/project/6aca30780b4162209c53c749
- Research protocol: [docs/research-plan.md](docs/research-plan.md)
- Experiment record: [docs/experiment-log.md](docs/experiment-log.md)
- Update workflow: [docs/workflow.md](docs/workflow.md)

## Layout

`paper/` contains the LaTeX manuscript and bibliography. `docs/` contains the protocol, decisions, and experiment history. `src/` implements the isolated judge and pilot specifications; `scripts/` contains data auditing, conventional testing, GPU inference, judging, and W&B reporting. Supervised LoRA training, grouped reward collection, one-step RLOO, and inference scripts are implemented.

## Scope

This paper studies the learning method and search efficiency. The companion project studies training-data provenance and transfer. Data-source comparisons become a separate paper only if they provide a substantial independent result.

## Publication status

The manuscript uses a standard article layout for drafting. It is not yet formatted for conference submission. Author names and affiliations have not been supplied. The abstract is prospective and must be revised from verified results before submission.

No public license has been selected yet. Dataset and model licenses will be checked before redistribution. A public demo and open-source release are planned for later.

## Running the development pilot

See [pilot protocol](docs/pilot-protocol.md) for reproducible setup and commands, [data audit](docs/data-audit.md) for measured data availability, and [related-work matrix](docs/related-work-matrix.md) for known overlap.

The Python package provides a Docker-isolated C++ compiler/runner and independent validators/oracles for three development tasks. It is not yet the full research benchmark. Pinned Qwen3-4B supervised training and development inference have run on Colab; results and limitations are recorded in `docs/status.md`.

Experiment tracking: https://wandb.ai/mohamedsobhi777/counterexample-search-rl
