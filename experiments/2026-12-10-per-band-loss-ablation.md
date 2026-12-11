# Per-band loss ablation and normalization follow-up

## Objective

Compare training with and without a per-band loss term while keeping the data
splits, model, and random seed fixed. The working hypothesis is that adding
per-band supervision may improve individual-band prediction accuracy compared
with optimizing the aggregate across bands alone.

The original objective is MSE of the mean predicted and target log10 PEX across bands,
plus `per_band_loss_weight` times the mean per-band MSE. The completed runs'
W&B configurations use the same settings except for this weight and their
run-specific checkpoint directories.

## Runs

### Aggregate-only baseline

```bash
sbatch scripts/train_model.sbatch training.per_band_loss_weight=0 'logger.logger.name="pbl_weight=0"'
```

- Slurm job: `12176438`, completed.
- W&B run: [pbl_weight=0](https://forge.coreweave.com/wandb/walexi/ams_gfn/runs/509mca21).
- Hydra output: `/network/scratch/o/onabolao/ams_gfn/runs/hydra/train_model/2026-12-10_14-13-04`.
- Local W&B files: `/network/scratch/o/onabolao/ams_gfn/runs/wandb/run-20261210_141304-509mca21`.
- Checkpoints: `best_model.ckpt` and `epoch-0020.ckpt` under the Hydra output's `checkpoints/` directory. W&B model artifact: `ams-gfn-model:v2`.
- Slurm logs: `slurm-12176438.out` and `slurm-12176438.err` in the project directory.

### Per-band weight 0.2

```bash
sbatch --gres=gpu:rtx8000:1 scripts/train_model.sbatch training.per_band_loss_weight=0.2 'logger.logger.name="pbl_weight=0.2"'
```

- Slurm job: `12177963`, completed.
- W&B run: [pbl_weight=0.2](https://forge.coreweave.com/wandb/walexi/ams_gfn/runs/ngyihvje).
- Hydra output: `/network/scratch/o/onabolao/ams_gfn/runs/hydra/train_model/2026-12-10_15-04-10`.
- Local W&B files: `/network/scratch/o/onabolao/ams_gfn/runs/wandb/run-20261210_150411-ngyihvje`.
- Checkpoints: `best_model.ckpt` and `epoch-0051.ckpt` under the Hydra output's `checkpoints/` directory. W&B model artifact: `ams-gfn-model:v3`.
- Slurm logs: `slurm-12177963.out` and `slurm-12177963.err` in the project directory.

## Shared configuration

- Git commit recorded by W&B: `06522d48104bb075c071617a33450d8a53ba8c85`. W&B metadata does not establish whether the worktree was clean at launch.
- Hydra configuration groups: `data=osiris_dataset`, `logger=online`, `training=proxy_config`, `model=pex_gnn`. Each W&B run records the data, model, training, and seed configuration.
- Model: PEXGNN, hidden dimension 128, four layers, three outputs, dropout 0.1; model seed `12345`.
- Training: batch size 256, up to 150 epochs, AdamW learning rate 0.001 and weight decay 0.0001; `ReduceLROnPlateau` and early stopping monitor `val/mae`, with early stopping patience 15. Test evaluation is enabled. Both start without checkpoint resumption (`resume_from_checkpoint=false`, `ckpt_path=null`).
- Dataset: OSIRIS under `/home/mila/o/onabolao/scratch/amsgfn/osiris/dataset`; all circuit families, no row limit, proximity radius 15 micrometers. The logs show 47,570 training rows.
- Splits: `test_fraction=0.2`, `validation_fraction=0.1`, `split_seed=42`, `validation_seed=43`.
- Preprocessing: `missing_value_policy=mask`, `include_masks=true`, `force_reload=true`.
- Dataset release/version was not recorded. SHA-256 fingerprints measured after the jobs started: `osiris.parquet` = `be761c3cfdeb40ee216745d80d8f7f41ca7b11fb90f4bd9cc7a8945f64cde532`; `components_model_vocab.yaml` = `89905607635d7752e4b81a7688a0cf3b66e8c260f9313d3aaf71714ea199769b`. These do not identify the complete source dataset.
- Python 3.13.12; PyTorch 2.15.0, PyTorch Geometric 2.8.1, Lightning 2.6.6, Hydra 1.3.8, W&B 0.31.3. Complete package snapshots are in each local W&B run's `files/requirements.txt`.
- Hardware: one Quadro RTX 8000 GPU per run. W&B entity/project/group: `walexi/ams_gfn/experiment_01`; `log_model=true`.

## Status and results

Both runs completed on 2026-12-10 after early stopping, followed by evaluation
of the restored best model on the test split. Values below are from W&B. MAE and
RMSE are in log10 target units; overall metrics are averages of per-band metrics,
not pooled RMSE. The validation value is the lowest logged `val/mae` in the run;
the test values are from its final W&B summary.

| Metric | Weight 0 | Weight 0.2 |
| --- | ---: | ---: |
| Epochs completed | 20 | 51 |
| Lowest validation MAE | 1.2920 | 0.2971 |
| Test MAE, overall | 1.3225 | 0.3149 |
| Test MAE, low / mid / high | 1.9726 / 0.3655 / 1.6295 | 0.6211 / 0.2216 / 0.1021 |
| Test RMSE, overall | 1.6669 | 0.4697 |
| Test RMSE, low / mid / high | 2.4986 / 0.5072 / 1.9950 | 0.8914 / 0.3675 / 0.1502 |

In this single-seed comparison, weight 0.2 produced lower test MAE and RMSE in
all three bands. More seeds are needed to assess the robustness of the result.

The baseline's `.hydra/config.yaml` and `.hydra/overrides.yaml` were overwritten
by the failed job `12176433`, which started in the same second and used the
same Hydra output directory. The baseline's W&B config and recorded launch
arguments confirm its weight was 0; use those records instead of its `.hydra/`
snapshot. The failed job used a V100 unsupported by the installed CUDA build.

Earlier jobs `12174434` and `12174482` reached early stopping but failed while
uploading checkpoint artifacts, before test evaluation; they are not the
completed runs reported above.

The baseline and the failed V100 job rebuilt the same processed-data directories
concurrently because `force_reload=true`. Graph files are written using atomic
replacement, but concurrent preprocessing duplicates work and shared inputs
must remain unchanged for the comparison to be reproducible.

## Normalization follow-up

This follow-up repeats the per-band loss ablation after changing the target
transform and enabling feature normalization. The previous experiment above
used `log10` targets without target standardization or feature normalization.
These runs use `log1p` targets, a per-band `TargetScaler` fitted on the training
split, and PyG `NormalizeFeatures()` as `pre_transform` for all three splits.
Only `training.per_band_loss_weight` varies between the three follow-up runs.

### Runs

#### Per-band weight 0

```bash
sbatch --gres=gpu:rtx8000:1 scripts/train_model.sbatch training.per_band_loss_weight=0 'logger.logger.name="norm_pbl_weight=0"'
```

- Slurm job: `12184079`, completed after early stopping at epoch 19.
- W&B run: [norm_pbl_weight=0](https://forge.coreweave.com/wandb/walexi/ams_gfn/runs/nh504x63).
- Local W&B files: `/network/scratch/o/onabolao/ams_gfn/runs/wandb/run-20261210_215116-nh504x63`.
- Hydra output: `/network/scratch/o/onabolao/ams_gfn/runs/hydra/train_model/2026-12-10_21-51-16`.
- Epoch checkpoint: `checkpoints/epoch-0019.ckpt`. W&B artifacts: model `ams-gfn-model:v8` and test table `run-nh504x63-testpredictions-rH-pHw:v0`.
- Slurm logs: `slurm-12184079.out` and `slurm-12184079.err`.

#### Per-band weight 0.2

```bash
sbatch --gres=gpu:rtx8000:1 scripts/train_model.sbatch training.per_band_loss_weight=0.2 'logger.logger.name="norm_pbl_weight=0.2"'
```

- Slurm job: `12184078`, completed after early stopping at epoch 38.
- W&B run: [norm_pbl_weight=0.2](https://forge.coreweave.com/wandb/walexi/ams_gfn/runs/gv01db3m).
- Local W&B files: `/network/scratch/o/onabolao/ams_gfn/runs/wandb/run-20261210_215104-gv01db3m`.
- Hydra output: `/network/scratch/o/onabolao/ams_gfn/runs/hydra/train_model/2026-12-10_21-50-59` (shared with job `12184080`).
- Epoch checkpoint: `checkpoints/epoch-0038.ckpt`. W&B artifacts: model `ams-gfn-model:v9` and test table `run-gv01db3m-testpredictions-D_xzvw:v0`.
- Slurm logs: `slurm-12184078.out` and `slurm-12184078.err`.

#### Per-band weight 0.5

```bash
sbatch --gres=gpu:rtx8000:1 scripts/train_model.sbatch training.per_band_loss_weight=0.5 'logger.logger.name="norm_pbl_weight=0.5"'
```

- Slurm job: `12184080`, completed after early stopping at epoch 40.
- W&B run: [norm_pbl_weight=0.5](https://forge.coreweave.com/wandb/walexi/ams_gfn/runs/3n7cpupa).
- Local W&B files: `/network/scratch/o/onabolao/ams_gfn/runs/wandb/run-20261210_215104-3n7cpupa`.
- Hydra output: `/network/scratch/o/onabolao/ams_gfn/runs/hydra/train_model/2026-12-10_21-50-59` (shared with job `12184078`).
- Epoch checkpoint: `checkpoints/epoch-0040.ckpt`. W&B artifacts: model `ams-gfn-model:v10` and test table `run-3n7cpupa-testpredictions-K3X2kg:v0`.
- Slurm logs: `slurm-12184080.out` and `slurm-12184080.err`.

### Shared configuration and scaler

- Git commit recorded by W&B: `859372e9ef1cb00e8e92705e6b39e7e2e0669340`.
- Model seed: `12345`; split seeds: `split_seed=42`, `validation_seed=43`.
- Data: OSIRIS dataset, 47,570 training rows, 5,295 validation rows, and 13,344 test rows; same dataset files and split definitions as the previous experiment.
- Target transform: `log1p` of each per-band RMSE target in volts, then standardized independently per band. The scaler was fitted once on training targets and shared by validation and test.
- Feature preprocessing: PyG `NormalizeFeatures()` used as the pre-transform for train, validation, and test datasets.
- The scaler mean in `log1p` target space (low, mid, high) is `[0.0036431740, 0.0213882420, 0.2480466217]`; the corresponding standard deviation is `[0.0066431859, 0.0346179307, 0.0853727013]`. These values were read from each run's epoch checkpoint and match across all three runs.
- Hardware: one Quadro RTX 8000 per run. W&B project/group: `walexi/ams_gfn/experiment_01`; Python 3.13.12 and W&B 0.31.3. See each W&B run's `requirements.txt` for its complete environment.

### Results and comparison

The minimum logged validation MAE values were `0.01866`, `0.01453`, and
`0.01389` for weights `0`, `0.2`, and `0.5`, respectively. These values are
computed in unstandardized `log1p` space.

The reruns report two test metric domains. The first table uses predictions and
targets after reversing target standardization, but before applying `expm1`.
The second table uses original PEX RMSE values in volts after `expm1`.

| Weight | Test MAE, `log1p` overall | Low / mid / high | Test RMSE, `log1p` overall | Low / mid / high |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.02520 | 0.00388 / 0.01060 / 0.06112 | 0.03491 | 0.00909 / 0.01451 / 0.08114 |
| 0.2 | 0.01817 | 0.00240 / 0.00416 / 0.04794 | 0.02795 | 0.00797 / 0.00837 / 0.06752 |
| 0.5 | 0.01717 | 0.00240 / 0.00409 / 0.04504 | 0.02747 | 0.00838 / 0.00893 / 0.06512 |

| Weight | Test MAE, volts overall | Low / mid / high | Test RMSE, volts overall | Low / mid / high |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.03153 | 0.00393 / 0.01095 / 0.07971 | 0.04400 | 0.00940 / 0.01513 / 0.10746 |
| 0.2 | 0.02323 | 0.00245 / 0.00438 / 0.06288 | 0.03559 | 0.00828 / 0.00890 / 0.08958 |
| 0.5 | 0.02196 | 0.00244 / 0.00430 / 0.05912 | 0.03490 | 0.00870 / 0.00948 / 0.08651 |

Weight `0.5` has the lowest overall test MAE and RMSE in both metric domains;
weight `0.2` has a slightly lower low-band RMSE in both domains. These are
single-seed results.

The original experiment above used `log10` targets, no target standardization,
and no feature normalization. Its test metrics were measured directly in
`log10` space. They are not directly comparable to either the `log1p` metrics or
the raw-voltage metrics above. The earlier normalization runs `12182560`,
`12182559`, and `12182619` logged only raw-voltage test metrics and are
superseded by the reruns documented here, which log both domains.

### Artifact and cache caveats

Jobs `12184078` and `12184080` started within the same second and resolved to
the same timestamped Hydra directory. Their W&B configs, histories, model
artifacts, and test prediction tables are separate and identify each run's
actual settings. However, the shared `.hydra/` files and `best_model.ckpt` path
may have been overwritten; use the per-run W&B artifacts as the authoritative
best-model records. Their epoch checkpoint filenames differ, and both contain
the same scaler statistics. The weight-0 run `12184079` used a separate Hydra
directory.

All three jobs used `force_reload=true` and rebuilt the same split cache
concurrently. This duplicates preprocessing and writes identical graph IDs to
shared locations; it should not change results while inputs and preprocessing
remain identical. Avoid concurrent runs with different dataset or preprocessing
settings against this shared cache.