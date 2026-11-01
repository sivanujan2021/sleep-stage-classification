#!/usr/bin/env bash
set -euo pipefail

VENV="/home/iheart/intelligent system design/sleep_stage_detection"
PROJECT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DATASET="$PROJECT/dataset"
OUTPUT="$PROJECT/results_sleep_stage_advanced_v4"

source "$VENV/bin/activate"
cd "$PROJECT"

python sleep_stage_research_pipeline_ADVANCED_V4.py \
  --data_dir "$DATASET" \
  --out_dir "$OUTPUT" \
  --channels "EEG Fpz-Cz,EEG Pz-Oz,EOG horizontal" \
  --context_epochs 15 \
  --normalization robust_zscore \
  --cache_dtype float16 \
  --use_stft \
  --epochs 50 \
  --tuner_epochs 20 \
  --tune_trials 15 \
  --batch_size 16 \
  --patience 10 \
  --balanced_batches \
  --run_baselines \
  --run_ablations \
  --ensemble_seeds "42" \
  --bootstrap_iterations 500
