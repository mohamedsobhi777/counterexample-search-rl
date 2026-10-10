# Current state and next work

Updated 2026-10-10. The overall research goal remains active; neither paper is complete.

## Completed evidence

- Both private repositories and Overleaf projects exist.
- First CodeContests training shard pinned, downloaded, hashed, and audited: 342 problems.
- Docker-only C++17 execution harness and three explicit development validators/oracles; 12 tests passed.
- Conventional pilot: 29 verified wrong-answer candidates plus one compilation exclusion. Random@24: 25/29; boundary-then-random@24: 28/29.
- Qwen3-4B single-attempt inference pilot on Colab A100: 15/29; random@1: 13/29; boundary@1: 11/29. No training or generalization claim.
- All 53 invalid supplied inputs in the three-task audit occur in generated tests. Independent validation must precede reward computation.
- Transfer-source audit: 272 problems have paired C++ source pools; four exact within-problem label conflicts across three problems require quarantine.
- Private W&B projects under `mohamedsobhi777` contain audit and pilot artifacts.
- Colab session `icips-cex-pilot` was stopped after downloading all outputs. No training job is running.

## Next execution steps

1. Complete the closest-prior-work method/configuration review, especially Agentic Verifier and ATGen. Multi-turn RL itself is already prior art.
2. Inspect CodeContests+ as a scalable source of generators/validators: https://aclanthology.org/2025.findings-emnlp.299/ and https://huggingface.co/datasets/HexQuant/Code-Contests-Plus. Validate provenance and overlap before using it. No CodeContests+ data has been downloaded yet.
3. Expand beyond the three trivial development tasks and require passing valid public examples: the post-hoc pilot model result on sample-passing programs was 0/11. Freeze problem-level train/development/test manifests with overlap checks and quarantine conflicting labels.
4. Generalize validator/checker execution and preserve independent oracles. Build authentic, mutation, and model-generated bug pools with verified witnesses.
5. Run untrained iterative and independent-sampling baselines under token/execution budgets. Implement supervised fine-tuning, then execution-guided RL with matched-data controls and ablations.
6. Run the separate controlled source-transfer study. Keep it a distinct paper only if it yields a standalone contribution.
7. Complete comprehensive evaluation, uncertainty estimates, reproducibility artifacts, and the demo. Update GitHub and Overleaf from evidence at each milestone.

## Operational notes

Use `env -u PYTHONPATH uv run pytest -q` because the workstation exports unrelated ROS plugins. Use the Colab operator skill for GPU jobs. W&B credentials are already in the user's credential store; never copy them into repositories or logs. Use `docs/workflow.md` to reconcile Overleaf before edits. Raw data, downloaded models, and experiment outputs remain gitignored.
