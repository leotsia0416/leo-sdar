# DRPO: SDAR-1.7B Training

[![Hugging Face checkpoint](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-DRPO%201.7B-FFD21E)](https://huggingface.co/NYCU-MLLab/Diffusion-Learning-via-Strategic-Denoising-and-Remasking)

This repository contains the code and configuration needed to reproduce our
SDAR-1.7B training experiments. It intentionally focuses on training the
1.7B model; upstream model-zoo, serving, and general inference documentation
is outside the scope of this README.

## Training routes

All routes use one canonical Python implementation. Route-specific behavior is
selected by a small YAML file; model code is not copied for each experiment.

| Route | Advantage behavior | Configuration |
| --- | --- | --- |
| `shared_advantage` | Denoising and remasking share one group-normalized advantage. The KEEP baseline branch is disabled. | [`script/config/shared_advantage.yaml`](script/config/shared_advantage.yaml) |
| `separate_advantage` | Denoising and remasking receive separately computed advantages. The remasking signal is measured relative to a KEEP baseline branch. | [`script/config/separate_advantage.yaml`](script/config/separate_advantage.yaml) |
| `legacy` | Preserves the historical fixed-threshold training recipe. | [`script/config/legacy.yaml`](script/config/legacy.yaml) |

The shared and separate routes inherit the same base configuration, making
their route-level difference explicit. The legacy route inherits its original
recipe and is therefore not a hyperparameter-matched comparison.

## 1. Install everything from a fresh server

Requirements:

- Linux x86-64
- a system Python 3.9 or newer
- internet access to PyPI and Hugging Face
- an NVIDIA driver compatible with the CUDA 12.8 PyTorch runtime
- a Slurm cluster for the checked-in multi-node launch script
- enough storage for the environment, the base model, the approximately 8 GB
  DRPO reproduction checkpoint, training data, and generated checkpoints

Clone the repository and run the one-command setup from its root:

```bash
git clone https://github.com/leotsia0416/DRPO.git
cd DRPO
python3 setup.py
```

No preinstalled Conda or uv environment is required. `setup.py`:

1. installs a project-local, pinned uv bootstrap;
2. creates `.venv-sdar` with Python 3.11.15;
3. installs the complete locked dependency set;
4. downloads the pinned `JetLM/SDAR-1.7B-Chat` assets and tensor-only DRPO
   checkpoint 450;
5. builds the pinned MATH training data and GSM8K/MATH-500 evaluation data;
6. validates all training and evaluation routes and runs the core tests.

Setup may be run on a login node without a visible GPU; GPUs are required only
when the training job starts.

The main pinned versions are:

| Component | Version |
| --- | --- |
| Python | 3.11.15 |
| uv | 0.11.18 |
| PyTorch | 2.8.0 + CUDA 12.8 |
| Transformers | 4.52.4 |
| FlashAttention | 2.8.3 |
| DeepSpeed | 0.16.9 |

The full dependency graph is recorded in
[`environment/requirements.lock`](environment/requirements.lock). See
[`environment/README.md`](environment/README.md) for environment maintenance
details.

## 2. Configure Slurm resources

[`script/training.sh`](script/training.sh) is the primary training shell entry
point. Its checked-in defaults request two nodes with eight H200 GPUs per node.
Before using another cluster, edit the `#SBATCH` account, partition, node/GPU,
time, log, and email fields at the top of that file.

The shell entry points locate the repository from the submitted script, change
into its root, and invoke its `.venv-sdar/bin/python` directly. They therefore
do not depend on Conda activation or on the caller's current directory.

When submitting from another directory, also pass `--chdir` so Slurm resolves
the relative `logs/...` paths in the `#SBATCH` header inside the repository:

```bash
REPO_ROOT=/path/to/DRPO
sbatch --chdir="${REPO_ROOT}" "${REPO_ROOT}/script/training.sh" shared_advantage
```

The shorter commands below assume the current directory is the repository
root.

You can validate a route without starting distributed workers:

```bash
.venv-sdar/bin/python script/train_launcher.py shared_advantage --validate-only
.venv-sdar/bin/python script/train_launcher.py separate_advantage --validate-only
.venv-sdar/bin/python script/train_launcher.py legacy --validate-only
```

## 3. Start training

Submit exactly one route name:

```bash
sbatch script/training.sh shared_advantage
sbatch script/training.sh separate_advantage
sbatch script/training.sh legacy
```

For the shared and separate routes, the common default training setup is:

| Setting | Default |
| --- | --- |
| Base model | `SDAR-1.7B-Chat` |
| Fine-tuning | Full parameters |
| Dataset | 7,500-example MATH train set |
| Sequence cutoff | 2,048 tokens |
| Block length | 4 |
| Rollout steps | 3 |
| Rollout confidence threshold | 0.95 |
| Reveal ratio | 0.25 |
| Remask threshold | 0.50 |
| GRPO samples | 8 |
| GRPO loss weight | 0.35 |
| Denoising policy weight | 0.05 |
| KL coefficient | 0.02 |
| Rollout sampling | temperature 0.7, top-p 0.95 |
| Per-device batch size | 1 |
| Gradient accumulation | 4 |
| Learning rate | 1.5e-6 |
| Epochs | 2 |
| Precision | BF16 |
| Checkpoint interval | 25 steps |
| Retained checkpoints | 2 |

These defaults live in
[`script/config/training_advantage.yaml`](script/config/training_advantage.yaml).
For a lasting experiment definition, edit or add a YAML recipe. For a one-off
change, pass one or more `--set key=value` arguments:

```bash
sbatch script/training.sh separate_advantage \
  --set learning_rate=1.0e-6 \
  --set gap_grpo_num_samples=4
```

Route invariants are enforced by the launcher, so an accidental command-line
override cannot silently turn the shared route into the separate route or vice
versa.

To initialize model weights from an earlier checkpoint while starting a fresh
optimizer and scheduler:

```bash
sbatch script/training.sh separate_advantage \
  --weights checkpoint/previous-run/checkpoint-100
```

Full optimizer/scheduler/RNG resume is intentionally unsupported.

## 4. Evaluate with Hugging Face

Evaluation has three explicit routes, and all use the same Hugging Face model
implementation:

| Route | Behavior | Configuration |
| --- | --- | --- |
| `remask` | GAP decoding with remasking enabled | [`script/config/eval_remask.yaml`](script/config/eval_remask.yaml) |
| `base` | Block-diffusion decoding without remasking | [`script/config/eval_base.yaml`](script/config/eval_base.yaml) |
| `math500` | Exact checkpoint-450 recipe used for the reported 322/500 (64.4%) | [`script/config/eval_math500.yaml`](script/config/eval_math500.yaml) |

```bash
sbatch script/test_gap.sh remask \
  --weights checkpoint/my-run/checkpoint-100

sbatch script/test_gap.sh base \
  --weights checkpoint/my-run/checkpoint-100

sbatch script/test_gap.sh          # defaults to math500
sbatch script/test_gap.sh math500  # equivalent explicit form
```

The tensor-only checkpoint used by `math500` is published at
[`NYCU-MLLab/Diffusion-Learning-via-Strategic-Denoising-and-Remasking`](https://huggingface.co/NYCU-MLLab/Diffusion-Learning-via-Strategic-Denoising-and-Remasking).
`setup.py` downloads its pinned safetensors revision automatically.
The no-argument `test_gap.sh` command therefore runs directly after setup;
the generic `remask` route still requires `--weights` from a trained run.

The `math500` route pins the original prompt, generation parameters, and MATH
answer-extraction behavior. Common evaluation parameters are in
[`script/config/eval_hf.yaml`](script/config/eval_hf.yaml). One-off settings use
the same `--set key=value` form as training, for example
`--set dataset=math500 --set max_new_tokens=1024`.

LMDeploy is not used by the supported evaluation launcher. See
[`evaluation/README.md`](evaluation/README.md) for route validation, outputs,
and configuration details.

## Execution path

```text
script/training.sh
  -> .venv-sdar/bin/python
  -> script/train_launcher.py
  -> selected route YAML and its base YAML
  -> training/llama_factory_sdar
  -> training/model/SDAR-1.7B-Chat/modeling_sdar.py
```

There are not three copies of the training implementation. YAML selects the
behavior, while every route executes the canonical model code under
`training/model/SDAR-1.7B-Chat`.

## Outputs and reproducibility

- Model snapshots are written under `checkpoint/` as tensor-only
  `checkpoint-N` directories.
- Only the newest two checkpoints are retained by the default recipes.
- Checkpoints never supply executable `.py` files to a later run. `--weights`
  selects tensors only; the repository always supplies the current model code.
- The output root keeps metrics, plots, and lightweight scalar history instead
  of another duplicate copy of the final model.
- Every launched run records its resolved configuration, Git commit, tracked
  source diff, manifest, and code hashes under `runs/train/`.

This separation prevents an older checkpoint's copied source tree from
silently changing the implementation used by a new experiment.

## Verified setup

The bootstrap has been exercised end-to-end in a newly created uv environment.
It successfully installed the locked CUDA stack, prepared the model and data,
validated the routes, and passed the core launcher/training/evaluation tests.
The shared route also completed an eight-GPU, one-optimizer-step Slurm smoke
run, including a tensor-only checkpoint reload check.

## Repository layout

```text
setup.py                              one-command bootstrap and validation
environment/                          dependency lock and asset preparation
script/training.sh                    Slurm entry point
script/train_launcher.py              YAML resolution and safe launch logic
script/test_gap.sh                    Hugging Face evaluation Slurm entry point
script/eval_launcher.py               evaluation YAML resolution and launch logic
script/config/                        training and evaluation recipes
evaluation/hf_evaluate.py             distributed GSM8K/MATH-500 evaluator
evaluation/scoring.py                 pinned dataset answer verification
evaluation/sdar/                      project-owned BD3/GAP decoders
training/llama_factory_sdar/          modified LLaMA-Factory trainer
training/model/SDAR-1.7B-Chat/        canonical SDAR model implementation
training/local_data/                  prepared 7,500-example training set
checkpoint/                           generated model snapshots
runs/train/                           per-run reproducibility records
runs/eval/                            evaluation records and predictions
```

More launcher details and safety guarantees are documented in
[`script/TRAINING.md`](script/TRAINING.md).

## Acknowledgements

This work builds on
[Diffusion-Learning-via-Strategic-Denoising-and-Remasking](https://github.com/JetAstra/SDAR)
and a repository-local modification of
[LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory). The base 1.7B model
assets are obtained from
[`JetLM/SDAR-1.7B-Chat`](https://huggingface.co/JetLM/SDAR-1.7B-Chat), and the
training examples are reconstructed from the pinned
[`EleutherAI/hendrycks_math`](https://huggingface.co/datasets/EleutherAI/hendrycks_math)
revision.

## License

See [`LICENSE`](LICENSE).
