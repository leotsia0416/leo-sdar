# SDAR-1.7B evaluation

The supported evaluation path uses Hugging Face for both decoding modes. It
does not switch to LMDeploy when remasking is disabled.

| Route | Hugging Face decoder | Remasking | YAML |
| --- | --- | --- | --- |
| `remask` | GAP | enabled | `script/config/eval_remask.yaml` |
| `base` | block diffusion (BD3) | disabled | `script/config/eval_base.yaml` |
| `math500` | GAP | enabled | `script/config/eval_math500.yaml` |

All routes execute the same canonical model implementation from
`training/model/SDAR-1.7B-Chat`. A checkpoint passed with `--weights` supplies
tensor values only; Python files and tokenizer files are never loaded from the
checkpoint directory.

## Setup

From a fresh clone, run:

```bash
python3 setup.py
```

This creates `.venv-sdar`, installs the locked training and evaluation
dependencies, downloads the pinned SDAR-1.7B assets, and prepares pinned local
copies of the DRPO checkpoint, GSM8K, and MATH-500. No Conda environment or
separate evaluation environment is needed.

## Run

Submit from the repository root:

```bash
sbatch script/test_gap.sh base
sbatch script/test_gap.sh remask \
  --weights checkpoint/my-run/checkpoint-100
sbatch script/test_gap.sh          # defaults to math500
sbatch script/test_gap.sh math500  # equivalent explicit form
```

Evaluate the same tensor-only training checkpoint without remasking:

```bash
sbatch script/test_gap.sh base \
  --weights checkpoint/my-run/checkpoint-100
```

The `remask` route's default `gap_head` policy requires trained
`gap_remask_head` tensors. The launcher rejects an actual remask run against
the untouched base model instead of silently evaluating a randomly initialized
head. The no-argument route is therefore `math500`, whose trained checkpoint
is downloaded by setup.

The checked-in Slurm defaults request eight H200 GPUs. Adjust only the
`#SBATCH` account, partition, resource, time, and log fields at the top of
`script/test_gap.sh` for another cluster or user. There are no absolute
user-specific paths in the launch chain.

## Configuration

Common settings live in `script/config/eval_hf.yaml`; route YAML files
contain only their behavioral differences. Edit YAML for a repeatable recipe,
or use `--set` for a one-off run:

```bash
sbatch script/test_gap.sh remask \
  --set dataset=math500 \
  --set confidence_threshold=0.90 \
  --set max_new_tokens=1024
```

Useful settings include `dataset`, `num_gpus`, `batch_size`, `max_samples`,
`block_length`, `max_new_tokens`, `confidence_threshold`, and the `remask_*`
fields. Route invariants are enforced: `base` cannot silently enable remasking,
and neither route can select LMDeploy.

Validate configuration and paths without allocating GPUs:

```bash
.venv-sdar/bin/python script/eval_launcher.py remask --validate-only
.venv-sdar/bin/python script/eval_launcher.py base --validate-only
.venv-sdar/bin/python script/eval_launcher.py math500 --validate-only
```

## Execution and outputs

```text
script/test_gap.sh
  -> script/eval_launcher.py
  -> selected evaluation YAML
  -> torchrun
  -> evaluation/hf_evaluate.py
  -> evaluation/sdar/{decoding_bd3,decoding_gap}.py
  -> canonical SDAR model code + selected checkpoint tensors
```

Each run is written below `runs/eval/` and includes the effective YAML,
manifest, source hashes, per-rank predictions, merged `predictions.jsonl`, and
`results.json`. Optional remask/forward/decode traces are stored under the
run's `traces/` directory.

The project-owned decoders in `evaluation/sdar/` preserve the former adapter's
BD3/GAP algorithms without depending on OpenCompass, its model registry, or
its general benchmark framework. MATH-500 scoring in `evaluation/scoring.py`
pins the extraction rule used for the reported 322/500 result. The `math500`
recipe also selects the historical FP32 remask-head decision path without
changing the current training implementation.

The archived 500 predictions from the reported run re-score as 322/500 with
the local scorer, with all 500 per-example decisions matching the former
OpenCompass result. Generation itself uses BF16 GPU kernels and FlashAttention;
its decoded text is not guaranteed to be bit-identical across jobs, nodes, or
driver stacks even when `temperature: 0.0`. Keep the archived result as the
reference artifact and record the hardware/software manifest for new runs.
