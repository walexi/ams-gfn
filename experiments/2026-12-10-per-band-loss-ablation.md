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

- Slurm job: `12182560`, completed after early stopping at epoch 19.
- W&B run: [norm_pbl_weight=0](https://forge.coreweave.com/wandb/walexi/ams_gfn/runs/7nmz8v1k).
- Local W&B files: `/network/scratch/o/onabolao/ams_gfn/runs/wandb/run-20261210_200059-7nmz8v1k`.
- Hydra output: `/network/scratch/o/onabolao/ams_gfn/runs/hydra/train_model/2026-12-10_20-00-58`.
- Epoch checkpoint: `checkpoints/epoch-0019.ckpt`. W&B artifacts: model `ams-gfn-model:v5` and test table `run-7nmz8v1k-testpredictions-yBYb6Q:v0`.
- Slurm logs: `slurm-12182560.out` and `slurm-12182560.err`.

#### Per-band weight 0.2

```bash
sbatch --gres=gpu:rtx8000:1 scripts/train_model.sbatch training.per_band_loss_weight=0.2 'logger.logger.name="norm_pbl_weight=0.2"'
```

- Slurm job: `12182559`, completed after early stopping at epoch 28.
- W&B run: [norm_pbl_weight=0.2](https://forge.coreweave.com/wandb/walexi/ams_gfn/runs/q4btj341).
- Local W&B files: `/network/scratch/o/onabolao/ams_gfn/runs/wandb/run-20261210_200059-q4btj341`.
- Hydra output: `/network/scratch/o/onabolao/ams_gfn/runs/hydra/train_model/2026-12-10_20-00-58` (shared with job `12182560`).
- Epoch checkpoint: `checkpoints/epoch-0028.ckpt`. W&B artifacts: model `ams-gfn-model:v6` and test table `run-q4btj341-testpredictions-CkF0ow:v0`.
- Slurm logs: `slurm-12182559.out` and `slurm-12182559.err`.

#### Per-band weight 0.5

```bash
sbatch --gres=gpu:rtx8000:1 scripts/train_model.sbatch training.per_band_loss_weight=0.5 'logger.logger.name="norm_pbl_weight=0.5"'
```

- Slurm job: `12182619`, completed after early stopping at epoch 43.
- W&B run: [norm_pbl_weight=0.5](https://forge.coreweave.com/wandb/walexi/ams_gfn/runs/xa1t805e).
- Local W&B files: `/network/scratch/o/onabolao/ams_gfn/runs/wandb/run-20261210_200657-xa1t805e`.
- Hydra output: `/network/scratch/o/onabolao/ams_gfn/runs/hydra/train_model/2026-12-10_20-06-56`.
- Checkpoints: `best_model.ckpt` and `epoch-0043.ckpt`. W&B artifacts: model `ams-gfn-model:v7` and test table `run-xa1t805e-testpredictions-_ATHJw:v0`.
- Slurm logs: `slurm-12182619.out` and `slurm-12182619.err`.

### Shared configuration and scaler

- Git commit recorded by W&B: `ca573c19393087617064f2cfe2875da036ebe7e0`.
- Model seed: `12345`; split seeds: `split_seed=42`, `validation_seed=43`.
- Data: OSIRIS dataset, 47,570 training rows, 5,295 validation rows, and 13,344 test rows; same dataset files and split definitions as the previous experiment.
- Target transform: `log1p` of each per-band RMSE target in volts, then standardized independently per band. The scaler was fitted once on training targets and shared by validation and test.
- Feature preprocessing: PyG `NormalizeFeatures()` used as the pre-transform for train, validation, and test datasets.
- The scaler mean in `log1p` target space (low, mid, high) is `[0.0036431740, 0.0213882420, 0.2480466217]`; the corresponding standard deviation is `[0.0066431859, 0.0346179307, 0.0853727013]`. These values were read from each run's epoch checkpoint and match across all three runs.
- Hardware: one Quadro RTX 8000 per run. W&B project/group: `walexi/ams_gfn/experiment_01`; Python 3.13.12 and W&B 0.31.3. See each W&B run's `requirements.txt` for its complete environment.

### Results and comparison

The lowest logged validation MAE values were `0.01883`, `0.01445`, and
`0.01402` for weights `0`, `0.2`, and `0.5`, respectively. These validation
metrics are in unstandardized `log1p` target space.

The table gives final test metrics reported by W&B. In the follow-up, test
predictions and targets have target standardization reversed and then use
`expm1`, so the metrics are in original PEX RMSE units (volts). The previous
experiment had no target standardization, but its test metrics were computed
directly on `log10`-transformed values. The metrics therefore use different
target domains and their absolute values are not directly comparable.
Here, “unscaled” in the previous-run labels means no mean/std target scaler was
applied; it does not mean the metrics were measured in volts.

| Setup | Weight | Test MAE, overall | Low / mid / high | Test RMSE, overall | Low / mid / high |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous: log10, unscaled, no feature normalization | 0 | 1.3225 | 1.9726 / 0.3655 / 1.6295 | 1.6669 | 2.4986 / 0.5072 / 1.9950 |
| Previous: log10, unscaled, no feature normalization | 0.2 | 0.3149 | 0.6211 / 0.2216 / 0.1021 | 0.4697 | 0.8914 / 0.3675 / 0.1502 |
| Follow-up: log1p, target-scaled, feature-normalized | 0 | 0.0300 | 0.0036 / 0.0109 / 0.0756 | 0.0423 | 0.0092 / 0.0154 / 0.1023 |
| Follow-up: log1p, target-scaled, feature-normalized | 0.2 | 0.0239 | 0.0025 / 0.0047 / 0.0643 | 0.0364 | 0.0084 / 0.0097 / 0.0912 |
| Follow-up: log1p, target-scaled, feature-normalized | 0.5 | 0.0232 | 0.0025 / 0.0042 / 0.0629 | 0.0361 | 0.0087 / 0.0090 / 0.0906 |

Within the follow-up, weight `0.5` has the lowest overall test MAE and RMSE;
weight `0.2` has a slightly lower low-band test RMSE. These are single-seed
results. The previous and follow-up groups differ in target scaling and feature
normalization, so the table does not isolate those preprocessing changes from
run-to-run variation.

### Artifact and cache caveats

Jobs `12182560` and `12182559` started within the same second and resolved to
the same timestamped Hydra directory. Their W&B configs, histories, model
artifacts, and test prediction tables are separate and identify each run's
actual settings. However, the shared `.hydra/` files and `best_model.ckpt` path
may have been overwritten; use the per-run W&B artifacts as the authoritative
best-model records. Their epoch checkpoint filenames differ, and both contain
the same scaler statistics.

All three jobs used `force_reload=true` and rebuilt the same split cache
concurrently. This duplicates preprocessing and writes identical graph IDs to
shared locations; it should not change results while inputs and preprocessing
remain identical. Avoid concurrent runs with different dataset or preprocessing
settings against this shared cache.