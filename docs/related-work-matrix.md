# Related-work overlap matrix — 2026-10-10

This is an initial evidence-based positioning map, not a completed systematic review. Detailed experiment/configuration extraction remains open. No novelty claim is established.

| Work | Verified overlap | Consequence for this project |
|---|---|---|
| [ATGen](https://arxiv.org/abs/2510.14635), [official code](https://github.com/SIMONLQY/ATGen) | RL test generation with an adversarial code generator creating harder bugs; GRPO-based training is described in the official implementation. | Adversarial test-generator training and adaptive bug curricula are prior art. Assess reproducible baseline configurations. |
| [Test Cases Scaling](https://arxiv.org/abs/2609.03955) | Shared solver/verifier training with a rolling policy-aligned buffer and staged soundness/counterexample objectives. | Staged RL and candidate-conditioned tests are prior art. Our human-submission setting requires an explicit comparison rather than a broad novelty assertion. |
| [Scaling Agentic Verifier](https://arxiv.org/abs/2602.04254) | Multi-turn discriminative input-generator refinement; rejection fine-tuning and agentic RL; solution reranking evaluation. | **Closest method overlap.** Multi-turn execution feedback plus RL is not new. Investigate fixed-budget human-code testing and learnable budget allocation, with a faithful agentic baseline. |
| [CodeHacker](https://arxiv.org/abs/2602.20213) | Targeted testing of contest submissions with several attack strategies and validator/checker calibration. | Compare to targeted search, and keep validators independent from the optimized policy. |
| [UOJ-Bench](https://proceedings.mlr.press/v306/xu26co.html), [code](https://github.com/hehezhou/UOJ-Bench) | Human code hacking/repair tasks; repository contains both one-shot and iterative hack scripts. | Human hacking and iterative feedback evaluation are established tasks. Dataset access and judge API need resolution for faithful external evaluation. |
| [MuTAP](https://arxiv.org/abs/2308.16557) | Test generation with mutation testing, evaluated on synthetic and human faulty Python programs. | Synthetic-versus-human testing is prior art. The second paper needs controlled training-source transfer, not merely two evaluation subsets. |

## Current working hypotheses

1. Under matched token and execution budgets, training an adaptive policy may improve the success/cost frontier on held-out human submissions. Budget conditioning and allocation across attempts are potential experimental variables, not claimed inventions.
2. Training-source provenance may affect transfer after controlling problem coverage and training tokens. Authentic, mutated, and model-generated bug pools must all be witness-verified.
3. If the method cannot demonstrate a distinct contribution beyond a faithful existing method, report a replication/empirical study or combine the papers. Do not rename an existing method and claim novelty.

## Still to extract

Full training/inference configurations, released checkpoint licenses, exact dataset overlap, compute budgets, available validators, and whether prior work already runs the same training-source controls. These determine the final main-study protocol before expensive training.

## Configuration extraction from the primary papers

Agentic Verifier, sections 3.1–3.4 and 4.1: generates an executable input generator for a pair of programs; uses approximately 60K retained teacher trajectories to tune a continued-pretrained Qwen3-30B-A3B model, then GRPO with invalid/nondistinguishing/distinguishing rewards. Evaluation uses 512 tests per problem and solution-selection Best@8/64. Its teacher is Qwen3-235B-A22B-Thinking-2507. Our candidate-versus-reference setup and small-model budget curves differ, but this does not establish novelty. [Primary paper](https://arxiv.org/abs/2602.04254)

ATGen, section 5.1 and appendix A.2: uses Qwen2.5-3B/7B-Instruct, veRL/GRPO, and GPT-4o-mini for adversarial code construction. **Appendix A.2 already compares sampled adversarial bugs against explicitly instructed synthetic bugs.** Therefore the second paper must cite this training-source ablation and go beyond it with matched problem/token controls and direct authentic-human evaluation. A simple synthetic-versus-realistic claim would be insufficient. [Primary paper](https://arxiv.org/abs/2510.14635)


## Additional ATGen extraction — 2026-10-11

The locally archived paper, sections 5.1/5.3 and appendix A.2/B, supports several concrete comparison constraints:

- Its reported dataset draws from 3,000 APPS/Codeforces problems and contains 16,822 training and 911 test problem/buggy-code pairs generated with GPT-4o-mini. Those sampled-model errors must not be described as authentic contestant submissions.
- Its generator predicts both input and output. IO accuracy measures agreement with a retained gold solution, and attack rate admits both crashes and wrong outputs. Our policy predicts inputs only and the primary discovery outcome requires a normal-exit wrong answer. Direct score comparisons would mix action spaces and failure definitions.
- The reported GRPO comparisons include batch/group settings (128, 6), (64, 6) and (64, 8); accuracy, attack and format reward components are equally weighted in the stated setup. These are concrete prior configurations, not the frozen recipe of our RLOO experiment.
- Appendix B's sampled-code condition asks the model to solve the problem normally. The instructed-error condition deliberately requests subtle failures while passing a specified test. These are different source-construction mechanisms. A third training source made from normally sampled, independently witnessed wrong solutions would complement our AST mutations; intentionally injected model bugs would be an additional condition.

A faithful baseline still requires extracting released implementation details and matching the local input-only, candidate/reference interface explicitly. Label any changed-interface implementation an adaptation. The controlled authentic-human comparison and separate token-budget axes are research questions; this extraction does not prove novelty.

Archived primary-paper PDF SHA-256: `495fd9d436a111a40af03ad8e041513fca350926544de8144b0d2fee3e15e8f3`. [ATGen paper](https://arxiv.org/abs/2510.14635).
