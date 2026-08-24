# SDAR training entry point

Use `script/training.sh` for all new jobs. The launcher always executes model
code from `training/model/SDAR-1.7B-Chat`; a checkpoint supplied with
`--weights` contributes tensors only.

Create the pinned training environment once with `python3 setup.py`.
`training.sh` activates `.venv-sdar` before starting the Python launcher.

`training.sh` contains only the Slurm resource request, environment activation,
and one Python command. Submit it from the repository root. Its `#SBATCH`
account, partition, GPU, time, and email values are cluster-specific and should
be reviewed before use on another system.
The three main routes are declared by small YAML files:

- `config/shared_advantage.yaml`: one shared advantage for both actions.
- `config/separate_advantage.yaml`: separate denoising/remasking advantages.
- `config/legacy.yaml`: unchanged fixed-threshold behavior.

They use `extends` to inherit common settings, so route files only show the
parameters that differ.

```bash
sbatch script/training.sh legacy
sbatch script/training.sh shared_advantage
sbatch script/training.sh separate_advantage
```

The launcher also retains the existing research recipes below. They use the
same canonical model implementation but are not part of the three-route
advantage comparison:

```bash
sbatch script/training.sh joint_vgr
sbatch script/training.sh value_only
```

Initialize from an existing model checkpoint with a fresh optimizer:

```bash
sbatch script/training.sh separate_advantage \
  --weights checkpoint/old-run/checkpoint-100
```

Override a config value explicitly:

```bash
sbatch script/training.sh shared_advantage \
  --set learning_rate=1.0e-6 \
  --set gap_grpo_num_samples=4
```

Validate without launching distributed workers:

```bash
.venv-sdar/bin/python script/train_launcher.py separate_advantage --validate-only
```

The Python entry point can also consume a route YAML directly:

```bash
.venv-sdar/bin/python script/train_launcher.py \
  script/config/separate_advantage.yaml --validate-only
```

## Safety rules

- `model_code_path` is fixed to the canonical repository model directory.
- `model_name_or_path`, `TRAIN_MODEL_PATH`, `TRAIN_WEIGHTS_PATH`, and
  `--weights` select weights, never executable Python.
- `TRAIN_CHECKPOINT_PATH` is rejected because it historically coupled code and
  weights.
- Full optimizer/scheduler/RNG resume is disabled. Checkpoints are model-only
  tensor directories: copied Python, tokenizer and Trainer state files are
  removed after each save, and at most two checkpoints are retained per run.
- Final weights live in the last `checkpoint-N` directory; the output root
  stores metrics, plots and lightweight scalar history instead of a duplicate
  full model. It contains no optimizer/scheduler/RNG resume state.
- Each launched run records its effective config, code hashes, Git commit, and
  tracked source diff under `runs/train`.

Old experiment scripts may continue through `script/helpers/training_impl.sh`,
which is now only a compatibility shim. Non-`hard_math` legacy
`TRAIN_PROFILE` branches must be converted to an explicit YAML recipe.
