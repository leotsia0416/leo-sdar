# Reproducible SDAR training environment

This environment follows the official JetAstra/SDAR training stack while
pinning the versions used by this repository:

- Python 3.11.15
- PyTorch 2.8.0 with the CUDA 12.8 runtime
- Transformers 4.52.4
- FlashAttention 2.8.3
- the repository's modified LLaMA-Factory installed in editable mode

From a fresh server, create or synchronize everything in one command:

```bash
python3 setup.py
```

No preinstalled Conda or uv is required. `setup.py` uses the server's system
Python and pip to install a project-local, pinned uv bootstrap; uv then installs
Python 3.11.15 and the complete locked training environment. The script also
downloads missing official SDAR weights/tokenizer assets, reconstructs the
tensor-only final DRPO checkpoint, reconstructs the 7,500-row MATH training
dataset, prepares GSM8K and MATH-500 evaluation data,
and validates the training and Hugging Face evaluation routes before running
the core tests. Model and dataset revisions are pinned in `prepare_assets.py`;
repository model `.py` files are never downloaded or overwritten.

The final checkpoint is hosted at
[`NYCU-MLLab/Diffusion-Learning-via-Strategic-Denoising-and-Remasking`](https://huggingface.co/NYCU-MLLab/Diffusion-Learning-via-Strategic-Denoising-and-Remasking).

It creates `.venv-sdar` without modifying the older `.venv`. Activate it with:

```bash
source .venv-sdar/bin/activate
```

The files have separate purposes:

- `requirements.txt` is the short, human-maintained list of direct dependencies.
- `requirements.lock` records the exact resolved dependency graph.
- `setup.sh` creates/synchronizes the environment from the lock.
- the repository-root `setup.py` bootstraps uv, installs everything, and runs validation.
- `verify.py` checks Python, PyTorch, CUDA, Transformers and FlashAttention.
- `prepare_assets.py` supplies model tensors/tokenizer files and prepared training/evaluation data omitted from Git.

The lock targets Linux x86-64 and Python 3.11 because FlashAttention contains a
platform-specific CUDA extension. `nvidia-smi` may report CUDA 13.0: that is the
driver's maximum supported CUDA version. PyTorch and FlashAttention intentionally
use their mutually compatible CUDA 12.8 runtime.

To regenerate the lock after intentionally editing `requirements.txt`:

```bash
uv pip compile environment/requirements.txt \
  --python-version 3.11 \
  --python-platform x86_64-unknown-linux-gnu \
  --torch-backend cu128 \
  --output-file environment/requirements.lock \
  --emit-index-url
```
