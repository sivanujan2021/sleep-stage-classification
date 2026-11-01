# Sleep-Stage Research Pipeline — Robust V3

This version fixes the failures reported after the 78-subject CNN run and hardens the pipeline for interrupted long experiments.

## Main fixes

1. **Confusion-matrix count formatting**
   - Count matrices remain integer arrays.
   - Normalized matrices use floating-point formatting.
   - Fixes: `ValueError: Unknown format code 'd' for object of type 'float'`.

2. **Checkpoint resume actually works**
   - Adds the missing `SimpleNamespace` import.
   - Loads checkpoints with `compile=False`.
   - Validates input and output shapes before reuse.
   - Reuses the completed CNN model/history instead of training it again.

3. **Cross-version prediction stability**
   - Uses direct, explicit batched inference instead of Keras' internal prediction dataset graph.
   - Avoids the `ParallelMapDatasetV2/use_unbounded_threadpool` compatibility warning path.
   - Validates probability shape, finite values and row sums.

4. **Cache safety**
   - The cache key now includes the EDF/Hypnogram inventory.
   - Prevents a stale 5-subject cache from being silently reused after downloading 78 subjects.
   - Safely recognizes and reuses the existing legacy 153-recording cache after validation.

5. **Additional robustness**
   - Validates all important command-line settings before training.
   - Handles missing classes in ROC and precision–recall calculations.
   - Handles empty/failed tuner trial exports.
   - Stops clearly if no tuner trial succeeds.
   - Removes the ignored `shuffle=True` warning for `tf.data.Dataset` input.
   - Makes label-smoothed cross-entropy return per-sample losses so class weighting works correctly.

## Run with the existing output directory

Keep the same output directory so the trained CNN checkpoint can be reused:

```powershell
python sleep_stage_research_pipeline_ROBUST_V3.py `
  --data_dir "./sleep_edf" `
  --out_dir "./results_sleep_stage_20_subjects" `
  --epochs 40 `
  --tuner_epochs 20 `
  --tune_trials 15 `
  --batch_size 64 `
  --patience 10 `
  --bootstrap_iterations 500 `
  --context_epochs 1 `
  --normalization robust_zscore `
  --run_baselines `
  --run_ablations `
  --overwrite_tuner
```

Expected messages near the beginning:

```text
Checking legacy cache for safe reuse: ...sleep_edf_b9c22ad69ec3.npz
Legacy cache passed recording and shape validation; reusing it.
Found completed checkpoint for cnn; reusing ...models\cnn.keras
Prediction batch 1/...
```

## Important options

- `--force_retrain`: ignore compatible model/history checkpoints and train again.
- `--rebuild_cache`: ignore all caches and preprocess every EDF file again.
- `--skip_tuning`: use the default proposed-model hyperparameters.
- Omit `--overwrite_tuner` when you want Keras Tuner to resume an existing tuning project.

Do **not** use `--force_retrain` or `--rebuild_cache` for the current recovery run.

## Syntax check

```powershell
python -m py_compile sleep_stage_research_pipeline_ROBUST_V3.py
```

## Dependencies

```powershell
pip install -r requirements_sleep_stage_ROBUST_V3.txt
```
