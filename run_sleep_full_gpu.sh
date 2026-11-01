#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="$PROJECT_DIR/dataset"
RESULTS_DIR="$PROJECT_DIR/results_sleep_stage_full_gpu"
VENV_DIR="/home/iheart/intelligent system design/sleep_stage_detection"

source "$VENV_DIR/bin/activate"

cd "$PROJECT_DIR"

mkdir -p "$DATA_DIR"
mkdir -p "$RESULTS_DIR"

echo "============================================================"
echo "Checking TensorFlow GPU"
echo "============================================================"

python - <<'PY'
import tensorflow as tf

print("TensorFlow:", tf.__version__)
print("Built with CUDA:", tf.test.is_built_with_cuda())

gpus = tf.config.list_physical_devices("GPU")
print("Visible GPUs:", gpus)

if not gpus:
    raise SystemExit(
        "ERROR: TensorFlow cannot detect the GPU. Training cancelled."
    )

for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)
    print(
        "GPU details:",
        tf.config.experimental.get_device_details(gpu),
    )

print("GPU preflight check passed.")
PY

echo
echo "============================================================"
echo "Downloading and validating complete Sleep-EDF dataset"
echo "============================================================"

python -u download_sleep_edf_retry.py \
    2>&1 | tee download_sleep_edf.log

echo
echo "============================================================"
echo "Dataset complete — starting GPU training"
echo "============================================================"

python -u sleep_stage_research_pipeline_ROBUST_V3.py \
  --data_dir "$DATA_DIR" \
  --out_dir "$RESULTS_DIR" \
  --epochs 40 \
  --tuner_epochs 20 \
  --tune_trials 15 \
  --batch_size 128 \
  --patience 10 \
  --bootstrap_iterations 500 \
  --context_epochs 1 \
  --normalization robust_zscore \
  --run_baselines \
  --run_ablations \
  --overwrite_tuner \
  2>&1 | tee training_sleep_stage_full_gpu.log
