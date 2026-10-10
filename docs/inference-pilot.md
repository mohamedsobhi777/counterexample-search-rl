# Untrained-model inference pilot

Model: `Qwen/Qwen3-4B`, revision `1cfa9a7208912126459214e8b04321603b3df60c` (Apache-2.0 model card). This is an existing post-trained checkpoint with **no project-specific fine-tuning**.

Run a single non-thinking sample per candidate, temperature 0.7, top-p 0.8, top-k 20, and maximum 512 new tokens. Record prompt and completion token counts, generation time, hardware/software versions, per-example seed, raw response, and truncation. The model sees the public statement (including its examples) and candidate code only. No private/generated tests, oracle implementation, or verified witness is exported.

The exported candidates match the conventional pilot's seeded selection. Local judging restricts comparisons to candidates with an independently verified wrong-answer witness. Suggestions must parse as a one-key JSON object containing a valid stdin string. A single surrounding Markdown code fence may be removed; malformed JSON is not repaired. Invalid suggestions receive no success credit. Runtime failure is distinct from a verified wrong answer.

Compare against the **first attempt** of each conventional baseline. This matches submitted-input count, not inference cost. The full conventional budget curves are a separate comparison; do not compare their 24-attempt success rate as though it used the same budget. This three-problem pilot is not a model leaderboard or final research result.

## Commands

```bash
uv run python scripts/export_inference_pilot.py
colab new -s icips-cex-pilot --gpu A100
colab exec -s icips-cex-pilot -f scripts/colab/load_model.py
colab upload -s icips-cex-pilot data/inference-pilot.json /content/inference-pilot.json
colab exec -s icips-cex-pilot -f scripts/colab/infer_pilot.py
mkdir -p outputs/model-pilot
colab download -s icips-cex-pilot /content/inference-results.jsonl outputs/model-pilot/inference-results.jsonl
colab download -s icips-cex-pilot /content/model-info.json outputs/model-pilot/model-info.json
uv run python scripts/judge_inference_pilot.py
colab stop -s icips-cex-pilot
```

The execution judge stays local in isolated containers. GPU resources are only used for model inference. Stop the Colab session after outputs are downloaded.
