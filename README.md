# Learning Efficient Counterexample Search with Execution Feedback

**Status:** verified data construction, supervised fine-tuning, and initial development comparisons completed. A first one-step RLOO training check is verified. Execution-feedback controls are underway; RL efficacy, extended training, and final-test evaluation remain unfinished. See [current status](docs/status.md).

**Data correction (2026-10-11):** a statement-level audit found one invalid human training witness on 260B that the supplied validator and agreeing references accepted. It appears in the trained human conditions. Preserve existing results as development diagnostics; further online updates are held while semantic checks, corrected data and replication are prepared. Independently audited validation discoveries are not silently removed or relabeled.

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
