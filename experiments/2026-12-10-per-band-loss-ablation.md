# Per-band loss weight ablation

## Objective

Compare training with and without a per-band loss term while keeping the data
splits, model, and random seed fixed. The working hypothesis is that adding
per-band supervision may improve individual-band prediction accuracy compared
with optimizing the aggregate across bands alone.

The objective is MSE of the mean predicted and target log10 PEX across bands,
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