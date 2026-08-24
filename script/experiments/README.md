These scripts are manual experiment drivers.

They are usually submitted directly with `sbatch` or run manually to launch
specific sweeps, comparisons, or one-off evaluations. They are not core helper
utilities consumed by the main training and evaluation entrypoints.

They are preserved as research history and are not part of the supported,
fresh-clone workflow. In particular, older scripts may depend on LMDeploy,
absolute cluster paths, or the previous environment-variable interface of
`test_gap.sh`. Use `script/test_gap.sh` with an evaluation YAML for new runs.
