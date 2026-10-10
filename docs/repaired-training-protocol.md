# Repaired development baseline

The initial SFT and two-by-two model/prompt diagnostics remain immutable. The next baseline uses 440 stability-screened human training examples on the same 75 training tasks, before token-length exclusions. It uses the public-pass-aware prompt in both training and validation. Nine missing formulas/pseudocode images on eight tasks are repaired with individually inspected original publisher images and content-addressed replacements. Illustrative diagrams remain placeholders; this is not a full statement-quality guarantee.

The model initialization, rank-16 LoRA, learning rate, three epochs, seed, completion-only loss, and context cap remain those of the first SFT run. `configs/sft-human-repaired-v1.json` pins the exact training export and manifest. Select the final checkpoint. Do not choose a checkpoint using final-test outcomes.

This is a development revision combining stability filtering, statement repair, and prompt alignment. It cannot isolate the contribution of any one change. Compare the new checkpoint against the untrained model on the same repaired prompts. Preserve the previous two-by-two comparison as a separate diagnostic. Further controls must include reasoning, independent sampling, and iterative execution feedback under recorded token/execution budgets. Source-transfer runs must use the same repaired protocol, symmetric source screening, and explicit example-count/token-budget controls.

No final-test execution is authorized by this protocol change; that partition remains reserved until the method and evaluation decisions are frozen.
