# Local GPU environment

The host exposes an idle RTX 4090 Laptop GPU with 16,376 MiB reported memory and driver 580.178.04. This is an additional research resource; existing frozen A100 comparisons and the running rollout remain unchanged.

Use the separate ignored environment `outputs/local-gpu-env-v1`, keeping the default analysis environment lightweight. The pinned runtime is Torch 2.11.0 with CUDA 13.0, Transformers 4.57.1, Accelerate 1.10.1 and PEFT 0.17.1. PyTorch lists the official CUDA-13 wheel command in its [previous-version installation instructions](https://pytorch.org/get-started/previous-versions/); NVIDIA documents R580 compatibility in the [CUDA 13 release notes](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/).

```bash
uv venv --python 3.12 outputs/local-gpu-env-v1
uv pip install --python outputs/local-gpu-env-v1/bin/python torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
uv pip install --python outputs/local-gpu-env-v1/bin/python transformers==4.57.1 accelerate==1.10.1 peft==0.17.1 pytest
uv pip install --python outputs/local-gpu-env-v1/bin/python --no-deps -e .
outputs/local-gpu-env-v1/bin/python scripts/check_local_cuda.py
```

Installation completed and the CUDA runtime probe passed on the RTX 4090 Laptop GPU; `reports/local-cuda-runtime-check-v1.json` records exact small BF16 matrix multiplication and installed versions. Successful installation alone does not establish model memory fit, cross-hardware equivalence or research performance. Any subsequent model experiment must retain its own protocol and measured runtime evidence. The local environment will also allow CPU inspection of complete optimizer tensors without occupying a Colab kernel.

Run tests with `env -u PYTHONPATH` to avoid importing unrelated system ROS pytest plugins. Three synthetic optimizer-payload integration tests pass for empty state, one-step state, and rejection of a resealed incorrect step counter. The actual Qwen/LoRA synthetic full-model resume diagnostic now passes all six exactness checks on this device (`reports/local-qwen-online-resume-check-v1.json`). Its short sequences do not establish research-batch memory fit or cross-hardware numerical equivalence. Fifteen optimizer, checkpoint and trainer-preflight tests pass. Both first-round research updates complete under `configs/online-local-execution-v1.json`. RLOO peaks at 11,435,362,304 allocated GPU bytes; both checkpoints and actual optimizer moments pass independent verification. This measured batch fits, while longer future batches still require observed memory accounting.
