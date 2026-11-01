#!/usr/bin/env python
"""
Research-grade Sleep-EDF sleep-stage classification pipeline (Robust V3).

Task:
    Five-class sleep staging from a single EEG channel:
    Wake, N1, N2, N3 (N3+N4), REM

Models:
    CNN, LSTM, GRU, CNN-LSTM, CNN-GRU,
    CNN-BiLSTM, CNN-Attention, CNN-BiLSTM-Attention (proposed)

Main research safeguards:
    - Strict subject-wise train/validation/test separation
    - No test-set use during tuning or early stopping
    - Deterministic seeds where TensorFlow permits
    - Class-imbalance handling
    - Bayesian hyperparameter optimization
    - Ablation experiments
    - Complete metrics, plots, confidence intervals, calibration,
      model-complexity and statistical-comparison exports
    - Cache/checkpoint compatibility validation and interruption-safe reuse
    - Version-robust model loading and evaluation plotting

Example smoke test:
    python sleep_stage_research_pipeline.py ^
      --data_dir ./sleep_edf ^
      --out_dir ./results_smoke ^
      --max_records 10 ^
      --epochs 5 ^
      --tune_trials 3 ^
      --run_baselines ^
      --run_ablations

Recommended development run:
    python sleep_stage_research_pipeline.py ^
      --data_dir ./sleep_edf ^
      --out_dir ./results_development ^
      --epochs 40 ^
      --tune_trials 20 ^
      --run_baselines ^
      --run_ablations

Full research run:
    python sleep_stage_research_pipeline.py ^
      --data_dir ./sleep_edf ^
      --download ^
      --max_subjects 83 ^
      --out_dir ./results_full ^
      --epochs 80 ^
      --tune_trials 50 ^
      --batch_size 64 ^
      --run_baselines ^
      --run_ablations ^
      --bootstrap_iterations 2000

Install:
    pip install numpy pandas scipy scikit-learn matplotlib tensorflow
    pip install keras-tuner tensorboard mne openpyxl

Notes:
    1. Native Windows TensorFlow >=2.11 does not use NVIDIA CUDA GPUs.
       Use WSL2 for modern TensorFlow GPU training.
    2. TensorBoard is required by some keras-tuner installations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import time
import traceback
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, resample_poly, sosfiltfilt
from scipy.stats import chi2
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    auc,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    matthews_corrcoef,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import label_binarize
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow.keras import callbacks, layers, models, optimizers, regularizers

try:
    import keras_tuner as kt
except ImportError as exc:
    raise ImportError(
        "keras-tuner is required. Install it with: pip install keras-tuner tensorboard"
    ) from exc

try:
    import mne
except ImportError as exc:
    raise ImportError("MNE is required. Install it with: pip install mne") from exc


CLASS_NAMES = ["Wake", "N1", "N2", "N3", "REM"]
NUM_CLASSES = len(CLASS_NAMES)
PIPELINE_VERSION = "3.0.0-robust"

LABEL_MAP = {
    "Sleep stage W": 0,
    "Sleep stage 1": 1,
    "Sleep stage 2": 2,
    "Sleep stage 3": 3,
    "Sleep stage 4": 3,
    "Sleep stage R": 4,
}

INVALID_STAGE_NAMES = {
    "Sleep stage ?",
    "Movement time",
}

warnings.filterwarnings("ignore", category=RuntimeWarning)


# ---------------------------------------------------------------------------
# Configuration and reproducibility
# ---------------------------------------------------------------------------

@dataclass
class PreprocessingConfig:
    channel: str = "EEG Fpz-Cz"
    target_fs: int = 100
    epoch_seconds: int = 30
    low_hz: float = 0.3
    high_hz: float = 35.0
    filter_order: int = 4
    trim_wake_minutes: int = 30
    amplitude_rejection_uv: float = 500.0
    flat_std_uv: float = 0.1
    normalize: str = "zscore"
    context_epochs: int = 1


@dataclass
class SplitConfig:
    train_fraction: float = 0.70
    validation_fraction: float = 0.15
    test_fraction: float = 0.15
    max_attempts: int = 500


@dataclass
class TrainingConfig:
    epochs: int = 60
    batch_size: int = 64
    patience: int = 12
    reduce_lr_patience: int = 4
    min_learning_rate: float = 1e-6
    seed: int = 42
    class_balance: str = "balanced"
    label_smoothing: float = 0.0
    force_retrain: bool = False


def validate_configuration(
    cfg: PreprocessingConfig,
    train_cfg: TrainingConfig,
    args: argparse.Namespace,
) -> None:
    """Fail early on invalid or unsafe experiment settings."""
    if cfg.target_fs <= 0:
        raise ValueError("--target_fs must be positive.")
    if cfg.epoch_seconds <= 0:
        raise ValueError("--epoch_seconds must be positive.")
    nyquist = cfg.target_fs / 2.0
    if not (0.0 < cfg.low_hz < cfg.high_hz < nyquist):
        raise ValueError(
            f"Require 0 < low_hz < high_hz < Nyquist ({nyquist:g} Hz); "
            f"received {cfg.low_hz:g} and {cfg.high_hz:g}."
        )
    if cfg.filter_order < 1:
        raise ValueError("--filter_order must be at least 1.")
    if cfg.context_epochs < 1 or cfg.context_epochs % 2 == 0:
        raise ValueError("--context_epochs must be a positive odd integer.")
    if cfg.amplitude_rejection_uv <= 0:
        raise ValueError("--amplitude_rejection_uv must be positive.")
    if cfg.flat_std_uv < 0:
        raise ValueError("--flat_std_uv cannot be negative.")
    if train_cfg.epochs < 1 or args.tuner_epochs < 1:
        raise ValueError("Training and tuner epochs must be at least 1.")
    if train_cfg.batch_size < 1:
        raise ValueError("--batch_size must be at least 1.")
    if train_cfg.patience < 1 or train_cfg.reduce_lr_patience < 1:
        raise ValueError("Patience values must be at least 1.")
    if not 0.0 <= train_cfg.label_smoothing < 1.0:
        raise ValueError("--label_smoothing must be in [0, 1).")
    if args.tune_trials < 1 and not args.skip_tuning:
        raise ValueError("--tune_trials must be at least 1 unless --skip_tuning is used.")
    if args.bootstrap_iterations < 0:
        raise ValueError("--bootstrap_iterations cannot be negative.")


def set_global_determinism(seed: int) -> None:
    """Set Python, NumPy and TensorFlow seeds."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


def configure_gpu(memory_growth: bool = True) -> Dict[str, Any]:
    gpus = tf.config.list_physical_devices("GPU")
    if memory_growth:
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except Exception:
                pass
    return {
        "tensorflow_version": tf.__version__,
        "python_version": sys.version,
        "gpu_count": len(gpus),
        "gpus": [str(g) for g in gpus],
    }


def ensure_dirs(root: Path) -> Dict[str, Path]:
    paths = {
        "root": root,
        "cache": root / "cache",
        "splits": root / "splits",
        "models": root / "models",
        "figures": root / "figures",
        "metrics": root / "metrics",
        "predictions": root / "predictions",
        "histories": root / "histories",
        "logs": root / "logs",
        "tuner": root / "keras_tuner",
        "statistics": root / "statistics",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def stable_hash(data: Any) -> str:
    blob = json.dumps(data, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Dataset discovery, download and preprocessing
# ---------------------------------------------------------------------------

def maybe_download_sleep_edf(data_dir: Path, max_subjects: Optional[int]) -> None:
    from mne.datasets.sleep_physionet.age import fetch_data

    data_dir.mkdir(parents=True, exist_ok=True)
    subjects = list(range(83))
    if max_subjects is not None:
        subjects = subjects[: max(1, max_subjects)]

    print(f"Downloading/fetching Sleep-EDF cassette data for {len(subjects)} subject IDs...")
    fetch_data(
        subjects=subjects,
        recording=[1, 2],
        path=str(data_dir),
        on_missing="ignore",
    )


def find_psg_hypnogram_pairs(data_dir: Path) -> List[Tuple[Path, Path]]:
    psg_files = sorted(data_dir.rglob("*PSG.edf"))
    hyp_files = sorted(data_dir.rglob("*Hypnogram.edf"))

    hyp_map: Dict[str, Path] = {}
    for hyp in hyp_files:
        hyp_map[hyp.name[:6]] = hyp

    pairs: List[Tuple[Path, Path]] = []
    for psg in psg_files:
        key = psg.name[:6]
        hyp = hyp_map.get(key)
        if hyp is not None:
            pairs.append((psg, hyp))

    print(f"Found {len(pairs)} PSG/Hypnogram pairs under {data_dir.resolve()}")
    return pairs


def subject_id_from_filename(path: Path) -> str:
    # SC4001E0 -> subject SC400; SC4001 and SC4002 are two nights.
    match = re.match(r"([A-Za-z]+\d{3})", path.name)
    return match.group(1) if match else path.stem[:5]


def recording_id_from_filename(path: Path) -> str:
    return path.name[:6]


def design_bandpass_sos(
    fs: float,
    low_hz: float,
    high_hz: float,
    order: int,
) -> np.ndarray:
    nyquist = fs / 2.0
    if not 0 < low_hz < high_hz < nyquist:
        raise ValueError(
            f"Invalid band-pass limits low={low_hz}, high={high_hz}, fs={fs}"
        )
    return butter(
        order,
        [low_hz / nyquist, high_hz / nyquist],
        btype="bandpass",
        output="sos",
    )


def robust_zscore(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    median = np.median(x)
    mad = np.median(np.abs(x - median))
    scale = 1.4826 * mad
    if scale < eps:
        scale = np.std(x)
    return ((x - median) / (scale + eps)).astype(np.float32)


def standard_zscore(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return ((x - np.mean(x)) / (np.std(x) + eps)).astype(np.float32)


def normalize_epoch(x: np.ndarray, mode: str) -> np.ndarray:
    if mode == "zscore":
        return standard_zscore(x)
    if mode == "robust_zscore":
        return robust_zscore(x)
    if mode == "none":
        return x.astype(np.float32)
    raise ValueError(f"Unknown normalization mode: {mode}")


def artifact_is_acceptable(
    epoch_volts: np.ndarray,
    amplitude_rejection_uv: float,
    flat_std_uv: float,
) -> bool:
    epoch_uv = epoch_volts * 1e6
    if not np.all(np.isfinite(epoch_uv)):
        return False
    if np.max(np.abs(epoch_uv)) > amplitude_rejection_uv:
        return False
    if np.std(epoch_uv) < flat_std_uv:
        return False
    return True


def load_recording_epochs(
    psg_path: Path,
    hyp_path: Path,
    cfg: PreprocessingConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    raw = mne.io.read_raw_edf(str(psg_path), preload=True, verbose=False)
    annotations = mne.read_annotations(str(hyp_path))
    raw.set_annotations(annotations, emit_warning=False)

    selected_channel = cfg.channel
    if selected_channel not in raw.ch_names:
        eeg_channels = [ch for ch in raw.ch_names if "EEG" in ch.upper()]
        if not eeg_channels:
            raise ValueError(f"No EEG channel found. Available channels: {raw.ch_names}")
        selected_channel = eeg_channels[0]

    raw.pick([selected_channel])
    fs = float(raw.info["sfreq"])
    signal = raw.get_data()[0].astype(np.float64)

    sos = design_bandpass_sos(fs, cfg.low_hz, cfg.high_hz, cfg.filter_order)
    signal = sosfiltfilt(sos, signal).astype(np.float32)

    samples_per_epoch = int(round(cfg.epoch_seconds * fs))
    target_samples = int(cfg.epoch_seconds * cfg.target_fs)

    epochs: List[np.ndarray] = []
    labels: List[int] = []
    original_epoch_positions: List[int] = []
    rejected_artifact = 0
    rejected_bounds = 0

    global_epoch_counter = 0
    for onset, duration, description in zip(
        raw.annotations.onset,
        raw.annotations.duration,
        raw.annotations.description,
    ):
        if description not in LABEL_MAP:
            continue

        label = LABEL_MAP[description]
        number_of_epochs = int(math.floor(duration / cfg.epoch_seconds))

        for local_idx in range(number_of_epochs):
            start_sec = float(onset) + local_idx * cfg.epoch_seconds
            start = int(round(start_sec * fs))
            stop = start + samples_per_epoch

            if start < 0 or stop > signal.shape[0]:
                rejected_bounds += 1
                global_epoch_counter += 1
                continue

            epoch = signal[start:stop]
            if epoch.shape[0] != samples_per_epoch:
                rejected_bounds += 1
                global_epoch_counter += 1
                continue

            if not artifact_is_acceptable(
                epoch,
                amplitude_rejection_uv=cfg.amplitude_rejection_uv,
                flat_std_uv=cfg.flat_std_uv,
            ):
                rejected_artifact += 1
                global_epoch_counter += 1
                continue

            if int(round(fs)) != cfg.target_fs:
                # Polyphase resampling is generally better behaved than FFT resampling.
                epoch = resample_poly(
                    epoch,
                    up=cfg.target_fs,
                    down=int(round(fs)),
                )
                if epoch.shape[0] < target_samples:
                    epoch = np.pad(epoch, (0, target_samples - epoch.shape[0]))
                epoch = epoch[:target_samples]

            epoch = normalize_epoch(epoch, cfg.normalize)
            epochs.append(epoch.astype(np.float32))
            labels.append(label)
            original_epoch_positions.append(global_epoch_counter)
            global_epoch_counter += 1

    if not epochs:
        return (
            np.empty((0, target_samples, 1), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
            {
                "selected_channel": selected_channel,
                "original_fs": fs,
                "accepted": 0,
                "rejected_artifact": rejected_artifact,
                "rejected_bounds": rejected_bounds,
            },
        )

    X = np.asarray(epochs, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int64)
    positions = np.asarray(original_epoch_positions, dtype=np.int64)

    # Keep only a bounded wake interval before sleep onset and after final sleep.
    if cfg.trim_wake_minutes > 0 and np.any(y != 0):
        keep_wake = int(cfg.trim_wake_minutes * 60 / cfg.epoch_seconds)
        non_wake_indices = np.flatnonzero(y != 0)
        left = max(0, int(non_wake_indices[0]) - keep_wake)
        right = min(len(y), int(non_wake_indices[-1]) + keep_wake + 1)
        X = X[left:right]
        y = y[left:right]
        positions = positions[left:right]

    metadata = {
        "selected_channel": selected_channel,
        "original_fs": fs,
        "accepted": int(len(y)),
        "rejected_artifact": int(rejected_artifact),
        "rejected_bounds": int(rejected_bounds),
    }
    return X[..., np.newaxis], y, positions, metadata


def _dataset_inventory(
    pairs: Sequence[Tuple[Path, Path]],
    data_dir: Path,
) -> List[Dict[str, Any]]:
    """Create a stable file inventory used to invalidate stale caches."""
    inventory: List[Dict[str, Any]] = []
    root = data_dir.resolve()
    for psg_path, hyp_path in pairs:
        psg_stat = psg_path.stat()
        hyp_stat = hyp_path.stat()
        try:
            psg_name = str(psg_path.resolve().relative_to(root))
        except ValueError:
            psg_name = str(psg_path.resolve())
        try:
            hyp_name = str(hyp_path.resolve().relative_to(root))
        except ValueError:
            hyp_name = str(hyp_path.resolve())
        inventory.append(
            {
                "psg": psg_name,
                "psg_size": int(psg_stat.st_size),
                "psg_mtime_ns": int(psg_stat.st_mtime_ns),
                "hypnogram": hyp_name,
                "hypnogram_size": int(hyp_stat.st_size),
                "hypnogram_mtime_ns": int(hyp_stat.st_mtime_ns),
            }
        )
    return inventory


def _validate_cached_dataset(
    loaded: Dict[str, np.ndarray],
    expected_recordings: Sequence[str],
) -> Tuple[bool, str]:
    required = {"X", "y", "subjects", "recordings", "positions"}
    missing = required.difference(loaded)
    if missing:
        return False, f"missing arrays: {sorted(missing)}"
    lengths = {key: len(loaded[key]) for key in required}
    if len(set(lengths.values())) != 1:
        return False, f"inconsistent array lengths: {lengths}"
    X = loaded["X"]
    y = loaded["y"]
    if X.ndim != 3 or X.shape[-1] != 1:
        return False, f"unexpected X shape {X.shape}"
    if y.ndim != 1 or not np.issubdtype(y.dtype, np.integer):
        return False, f"unexpected y shape/dtype {y.shape}/{y.dtype}"
    if len(y) == 0:
        return False, "cache contains zero epochs"
    if int(np.min(y)) < 0 or int(np.max(y)) >= NUM_CLASSES:
        return False, "cache contains labels outside the five-stage range"
    actual_recordings = set(map(str, np.unique(loaded["recordings"])))
    expected_set = set(map(str, expected_recordings))
    if actual_recordings != expected_set:
        missing_records = sorted(expected_set - actual_recordings)[:10]
        extra_records = sorted(actual_recordings - expected_set)[:10]
        return (
            False,
            "recording inventory mismatch; "
            f"missing={missing_records}, extra={extra_records}",
        )
    return True, "ok"


def _load_npz_dataset(cache_path: Path) -> Dict[str, np.ndarray]:
    with np.load(cache_path, allow_pickle=True) as loaded:
        return {key: loaded[key] for key in loaded.files}


def _read_json_if_present(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except Exception:
        return {}


def build_or_load_dataset(
    data_dir: Path,
    cache_dir: Path,
    cfg: PreprocessingConfig,
    max_records: Optional[int],
    rebuild_cache: bool,
) -> Dict[str, np.ndarray]:
    pairs = find_psg_hypnogram_pairs(data_dir)
    if max_records is not None:
        pairs = pairs[:max_records]
    if not pairs:
        raise FileNotFoundError(
            "No PSG/Hypnogram pairs were found. Check --data_dir or use --download."
        )

    expected_recordings = [recording_id_from_filename(psg) for psg, _ in pairs]
    inventory = _dataset_inventory(pairs, data_dir)
    inventory_hash = stable_hash(inventory)

    cache_spec = {
        "pipeline_version": PIPELINE_VERSION,
        **asdict(cfg),
        "max_records": max_records,
        "dataset_root": str(data_dir.resolve()),
        "pair_count": len(pairs),
        "inventory_hash": inventory_hash,
    }
    cache_key = stable_hash(cache_spec)
    cache_path = cache_dir / f"sleep_edf_{cache_key}.npz"
    metadata_path = cache_dir / f"sleep_edf_{cache_key}_metadata.json"

    if cache_path.exists() and not rebuild_cache:
        print(f"Loading inventory-matched cached dataset: {cache_path}")
        loaded = _load_npz_dataset(cache_path)
        cache_metadata = _read_json_if_present(metadata_path)
        cached_successful = cache_metadata.get("successful_recordings")
        expected_for_cache = (
            list(map(str, cached_successful))
            if isinstance(cached_successful, list) and cached_successful
            else expected_recordings
        )
        valid, reason = _validate_cached_dataset(loaded, expected_for_cache)
        if valid:
            return loaded
        print(f"Cached dataset rejected: {reason}. Rebuilding it.")

    # Backward-compatible reuse of caches created by earlier pipeline versions.
    # It is accepted only when every expected recording is present and array
    # dimensions/labels are valid. This lets interrupted long experiments resume.
    if not rebuild_cache:
        legacy_spec = {
            **asdict(cfg),
            "max_records": max_records,
            "dataset_root": str(data_dir.resolve()),
        }
        legacy_key = stable_hash(legacy_spec)
        legacy_path = cache_dir / f"sleep_edf_{legacy_key}.npz"
        if legacy_path.exists() and legacy_path != cache_path:
            print(f"Checking legacy cache for safe reuse: {legacy_path}")
            try:
                loaded = _load_npz_dataset(legacy_path)
                valid, reason = _validate_cached_dataset(loaded, expected_recordings)
                if valid:
                    print("Legacy cache passed recording and shape validation; reusing it.")
                    write_json(
                        metadata_path,
                        {**cache_spec, "upgraded_from_legacy_cache": str(legacy_path)},
                    )
                    return loaded
                print(f"Legacy cache rejected: {reason}")
            except Exception as exc:
                print(f"Legacy cache could not be read ({exc}); rebuilding it.")

    X_parts: List[np.ndarray] = []
    y_parts: List[np.ndarray] = []
    subjects: List[str] = []
    recordings: List[str] = []
    positions_all: List[int] = []
    processing_rows: List[Dict[str, Any]] = []

    for index, (psg_path, hyp_path) in enumerate(pairs, start=1):
        subject = subject_id_from_filename(psg_path)
        recording = recording_id_from_filename(psg_path)
        print(
            f"[{index:03d}/{len(pairs):03d}] {psg_path.name} "
            f"subject={subject} recording={recording}"
        )
        try:
            X_rec, y_rec, positions, meta = load_recording_epochs(
                psg_path, hyp_path, cfg
            )
        except Exception as exc:
            print(f"  Skipped: {exc}")
            processing_rows.append(
                {
                    "psg": str(psg_path),
                    "hypnogram": str(hyp_path),
                    "subject": subject,
                    "recording": recording,
                    "status": "failed",
                    "error": str(exc),
                }
            )
            continue

        if len(y_rec) == 0:
            processing_rows.append(
                {
                    "psg": str(psg_path),
                    "hypnogram": str(hyp_path),
                    "subject": subject,
                    "recording": recording,
                    "status": "empty",
                }
            )
            continue

        X_parts.append(X_rec)
        y_parts.append(y_rec)
        subjects.extend([subject] * len(y_rec))
        recordings.extend([recording] * len(y_rec))
        positions_all.extend(positions.tolist())
        processing_rows.append(
            {
                "psg": str(psg_path),
                "hypnogram": str(hyp_path),
                "subject": subject,
                "recording": recording,
                "status": "success",
                **meta,
            }
        )

    if not X_parts:
        raise RuntimeError("Every recording failed preprocessing; no epochs are available.")

    dataset = {
        "X": np.concatenate(X_parts, axis=0).astype(np.float32),
        "y": np.concatenate(y_parts, axis=0).astype(np.int64),
        "subjects": np.asarray(subjects, dtype=str),
        "recordings": np.asarray(recordings, dtype=str),
        "positions": np.asarray(positions_all, dtype=np.int64),
    }

    successful_recordings = sorted(
        str(row["recording"])
        for row in processing_rows
        if row.get("status") == "success"
    )
    failed_recordings = sorted(
        str(row["recording"])
        for row in processing_rows
        if row.get("status") == "failed"
    )
    empty_recordings = sorted(
        str(row["recording"])
        for row in processing_rows
        if row.get("status") == "empty"
    )
    valid, reason = _validate_cached_dataset(dataset, successful_recordings)
    if not valid:
        raise RuntimeError(f"Preprocessed dataset failed validation: {reason}")

    np.savez_compressed(cache_path, **dataset)
    pd.DataFrame(processing_rows).to_csv(
        cache_dir / f"sleep_edf_{cache_key}_processing_log.csv", index=False
    )
    write_json(
        metadata_path,
        {
            **cache_spec,
            "successful_recordings": successful_recordings,
            "failed_recordings": failed_recordings,
            "empty_recordings": empty_recordings,
        },
    )
    print(f"Saved cache: {cache_path}")
    return dataset


def create_context_windows(

    X: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    recordings: np.ndarray,
    positions: np.ndarray,
    context_epochs: int,
) -> Dict[str, np.ndarray]:
    """
    Concatenate neighbouring 30-second epochs within the same recording.

    context_epochs must be odd. The centre epoch supplies the target label.
    Missing/rejected epochs break continuity, preventing invalid neighbours.
    """
    if context_epochs == 1:
        return {
            "X": X,
            "y": y,
            "subjects": subjects,
            "recordings": recordings,
            "positions": positions,
        }
    if context_epochs < 1 or context_epochs % 2 == 0:
        raise ValueError("--context_epochs must be a positive odd integer.")

    radius = context_epochs // 2
    context_X: List[np.ndarray] = []
    context_y: List[int] = []
    context_subjects: List[str] = []
    context_recordings: List[str] = []
    context_positions: List[int] = []

    for recording in np.unique(recordings):
        idx = np.flatnonzero(recordings == recording)
        idx = idx[np.argsort(positions[idx])]
        rec_positions = positions[idx]

        for centre_local in range(radius, len(idx) - radius):
            window_local = np.arange(
                centre_local - radius,
                centre_local + radius + 1,
            )
            chosen = idx[window_local]
            chosen_positions = rec_positions[window_local]
            if not np.all(np.diff(chosen_positions) == 1):
                continue

            concatenated = np.concatenate([X[j, :, 0] for j in chosen], axis=0)
            centre_idx = idx[centre_local]
            context_X.append(concatenated[..., np.newaxis])
            context_y.append(int(y[centre_idx]))
            context_subjects.append(str(subjects[centre_idx]))
            context_recordings.append(str(recordings[centre_idx]))
            context_positions.append(int(positions[centre_idx]))

    return {
        "X": np.asarray(context_X, dtype=np.float32),
        "y": np.asarray(context_y, dtype=np.int64),
        "subjects": np.asarray(context_subjects),
        "recordings": np.asarray(context_recordings),
        "positions": np.asarray(context_positions, dtype=np.int64),
    }


# ---------------------------------------------------------------------------
# Subject-wise splitting
# ---------------------------------------------------------------------------

def class_distribution(y: np.ndarray) -> Dict[str, int]:
    counts = np.bincount(y, minlength=NUM_CLASSES)
    return {name: int(count) for name, count in zip(CLASS_NAMES, counts)}


def has_all_classes(y: np.ndarray) -> bool:
    return set(np.unique(y).tolist()) == set(range(NUM_CLASSES))


def find_valid_subject_split(
    y: np.ndarray,
    subjects: np.ndarray,
    cfg: SplitConfig,
    seed: int,
) -> Dict[str, np.ndarray]:
    total_holdout = cfg.validation_fraction + cfg.test_fraction
    if not np.isclose(cfg.train_fraction + total_holdout, 1.0):
        raise ValueError("Train, validation and test fractions must sum to 1.")

    unique_subjects = np.unique(subjects)
    if len(unique_subjects) < 5:
        raise ValueError(
            "At least five unique subjects are required for a meaningful "
            "subject-wise train/validation/test split."
        )

    best: Optional[Dict[str, np.ndarray]] = None
    best_score = float("inf")

    global_ratio = np.bincount(y, minlength=NUM_CLASSES) / len(y)

    for attempt in range(cfg.max_attempts):
        random_state = seed + attempt

        outer = GroupShuffleSplit(
            n_splits=1,
            test_size=total_holdout,
            random_state=random_state,
        )
        train_idx, holdout_idx = next(outer.split(np.zeros(len(y)), y, subjects))

        relative_test = cfg.test_fraction / total_holdout
        inner = GroupShuffleSplit(
            n_splits=1,
            test_size=relative_test,
            random_state=random_state + 10_000,
        )
        val_rel, test_rel = next(
            inner.split(
                np.zeros(len(holdout_idx)),
                y[holdout_idx],
                subjects[holdout_idx],
            )
        )
        val_idx = holdout_idx[val_rel]
        test_idx = holdout_idx[test_rel]

        if not all(
            has_all_classes(y[idx])
            for idx in (train_idx, val_idx, test_idx)
        ):
            continue

        train_subjects = set(subjects[train_idx])
        val_subjects = set(subjects[val_idx])
        test_subjects = set(subjects[test_idx])
        if train_subjects & val_subjects:
            continue
        if train_subjects & test_subjects:
            continue
        if val_subjects & test_subjects:
            continue

        score = 0.0
        for idx in (train_idx, val_idx, test_idx):
            ratio = np.bincount(y[idx], minlength=NUM_CLASSES) / len(idx)
            score += float(np.abs(ratio - global_ratio).mean())

        if score < best_score:
            best_score = score
            best = {
                "train": train_idx,
                "val": val_idx,
                "test": test_idx,
            }

    if best is None:
        raise RuntimeError(
            "Could not find a subject-wise split containing all five classes "
            f"after {cfg.max_attempts} attempts. Use more subjects."
        )
    return best


def save_split_manifest(
    paths: Dict[str, Path],
    split: Dict[str, np.ndarray],
    dataset: Dict[str, np.ndarray],
) -> None:
    rows: List[Dict[str, Any]] = []
    for split_name, indices in split.items():
        for idx in indices:
            rows.append(
                {
                    "global_index": int(idx),
                    "split": split_name,
                    "subject": str(dataset["subjects"][idx]),
                    "recording": str(dataset["recordings"][idx]),
                    "epoch_position": int(dataset["positions"][idx]),
                    "label_id": int(dataset["y"][idx]),
                    "label": CLASS_NAMES[int(dataset["y"][idx])],
                }
            )
    pd.DataFrame(rows).to_csv(paths["splits"] / "split_manifest.csv", index=False)

    summary: Dict[str, Any] = {}
    for split_name, indices in split.items():
        summary[split_name] = {
            "samples": int(len(indices)),
            "subjects": sorted(np.unique(dataset["subjects"][indices]).tolist()),
            "subject_count": int(len(np.unique(dataset["subjects"][indices]))),
            "class_distribution": class_distribution(dataset["y"][indices]),
        }
    write_json(paths["splits"] / "split_summary.json", summary)


# ---------------------------------------------------------------------------
# Custom model components and losses
# ---------------------------------------------------------------------------

@tf.keras.utils.register_keras_serializable(package="SleepStage")
class TemporalAttention(layers.Layer):
    def __init__(self, attention_units: int = 64, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.attention_units = int(attention_units)
        self.projection = layers.Dense(self.attention_units, activation="tanh")
        self.score = layers.Dense(1, use_bias=False)

    def call(
        self,
        inputs: tf.Tensor,
        return_attention: bool = False,
    ) -> tf.Tensor | Tuple[tf.Tensor, tf.Tensor]:
        logits = self.score(self.projection(inputs))
        weights = tf.nn.softmax(logits, axis=1)
        context = tf.reduce_sum(inputs * weights, axis=1)
        if return_attention:
            return context, tf.squeeze(weights, axis=-1)
        return context

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"attention_units": self.attention_units})
        return config


@tf.keras.utils.register_keras_serializable(package="SleepStage")
class SparseMacroF1(tf.keras.metrics.Metric):
    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        name: str = "macro_f1",
        **kwargs: Any,
    ) -> None:
        super().__init__(name=name, **kwargs)
        self.num_classes = int(num_classes)
        self.cm = self.add_weight(
            name="confusion_matrix",
            shape=(self.num_classes, self.num_classes),
            initializer="zeros",
            dtype=tf.float32,
        )

    def update_state(
        self,
        y_true: tf.Tensor,
        y_pred: tf.Tensor,
        sample_weight: Optional[tf.Tensor] = None,
    ) -> None:
        y_true = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        y_pred = tf.argmax(y_pred, axis=-1, output_type=tf.int32)
        batch_cm = tf.math.confusion_matrix(
            y_true,
            y_pred,
            num_classes=self.num_classes,
            dtype=tf.float32,
        )
        self.cm.assign_add(batch_cm)

    def result(self) -> tf.Tensor:
        tp = tf.linalg.diag_part(self.cm)
        fp = tf.reduce_sum(self.cm, axis=0) - tp
        fn = tf.reduce_sum(self.cm, axis=1) - tp
        precision = tf.math.divide_no_nan(tp, tp + fp)
        recall = tf.math.divide_no_nan(tp, tp + fn)
        f1 = tf.math.divide_no_nan(2.0 * precision * recall, precision + recall)
        return tf.reduce_mean(f1)

    def reset_state(self) -> None:
        self.cm.assign(tf.zeros_like(self.cm))

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"num_classes": self.num_classes})
        return config


@tf.keras.utils.register_keras_serializable(package="SleepStage")
class SparseCategoricalCrossentropyWithLabelSmoothing(tf.keras.losses.Loss):
    """Sparse categorical cross-entropy with version-independent label smoothing.

    Some TensorFlow/Keras releases do not expose ``label_smoothing`` on
    ``SparseCategoricalCrossentropy``. This loss converts sparse integer labels
    to one-hot targets and applies ``CategoricalCrossentropy``, which preserves
    the intended behaviour across supported versions.
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        label_smoothing: float = 0.0,
        reduction: str = "sum_over_batch_size",
        name: str = "sparse_categorical_crossentropy_with_label_smoothing",
        **kwargs: Any,
    ) -> None:
        super().__init__(name=name, reduction=reduction, **kwargs)
        self.num_classes = int(num_classes)
        self.label_smoothing = float(label_smoothing)
        self._categorical_ce = tf.keras.losses.CategoricalCrossentropy(
            label_smoothing=self.label_smoothing,
            reduction="none",
        )

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        y_true = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        y_true_one_hot = tf.one_hot(
            y_true, depth=self.num_classes, dtype=y_pred.dtype
        )
        return self._categorical_ce(y_true_one_hot, y_pred)

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update(
            {
                "num_classes": self.num_classes,
                "label_smoothing": self.label_smoothing,
            }
        )
        return config


@tf.keras.utils.register_keras_serializable(package="SleepStage")
class SparseCategoricalFocalLoss(tf.keras.losses.Loss):
    def __init__(
        self,
        gamma: float = 2.0,
        alpha: Optional[Sequence[float]] = None,
        reduction: str = "sum_over_batch_size",
        name: str = "sparse_categorical_focal_loss",
        **kwargs: Any,
    ) -> None:
        super().__init__(name=name, reduction=reduction, **kwargs)
        self.gamma = float(gamma)
        self.alpha = None if alpha is None else list(map(float, alpha))

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        y_true = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        indices = tf.stack([tf.range(tf.shape(y_true)[0]), y_true], axis=1)
        p_t = tf.gather_nd(y_pred, indices)
        loss = -tf.pow(1.0 - p_t, self.gamma) * tf.math.log(p_t)
        if self.alpha is not None:
            alpha_tensor = tf.constant(self.alpha, dtype=tf.float32)
            loss *= tf.gather(alpha_tensor, y_true)
        return loss

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"gamma": self.gamma, "alpha": self.alpha})
        return config


def residual_conv_block(
    x: tf.Tensor,
    filters: int,
    kernel_size: int,
    dropout: float,
    l2_value: float,
    name: str,
) -> tf.Tensor:
    shortcut = x
    x = layers.Conv1D(
        filters,
        kernel_size,
        padding="same",
        use_bias=False,
        kernel_regularizer=regularizers.l2(l2_value),
        name=f"{name}_conv1",
    )(x)
    x = layers.BatchNormalization(name=f"{name}_bn1")(x)
    x = layers.Activation("relu", name=f"{name}_relu1")(x)
    x = layers.Conv1D(
        filters,
        kernel_size,
        padding="same",
        use_bias=False,
        kernel_regularizer=regularizers.l2(l2_value),
        name=f"{name}_conv2",
    )(x)
    x = layers.BatchNormalization(name=f"{name}_bn2")(x)

    if int(shortcut.shape[-1]) != filters:
        shortcut = layers.Conv1D(
            filters,
            1,
            padding="same",
            use_bias=False,
            name=f"{name}_shortcut",
        )(shortcut)
        shortcut = layers.BatchNormalization(name=f"{name}_shortcut_bn")(shortcut)

    x = layers.Add(name=f"{name}_add")([x, shortcut])
    x = layers.Activation("relu", name=f"{name}_relu2")(x)
    x = layers.MaxPooling1D(pool_size=2, name=f"{name}_pool")(x)
    x = layers.SpatialDropout1D(dropout, name=f"{name}_dropout")(x)
    return x


def compile_model(
    model: tf.keras.Model,
    learning_rate: float,
    label_smoothing: float,
    focal_loss: bool,
    focal_gamma: float,
    focal_alpha: Optional[Sequence[float]],
) -> tf.keras.Model:
    if focal_loss:
        loss: tf.keras.losses.Loss = SparseCategoricalFocalLoss(
            gamma=focal_gamma,
            alpha=focal_alpha,
        )
    else:
        loss = SparseCategoricalCrossentropyWithLabelSmoothing(
            num_classes=NUM_CLASSES,
            label_smoothing=label_smoothing,
        )

    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate, clipnorm=1.0),
        loss=loss,
        metrics=[
            tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy"),
            SparseMacroF1(NUM_CLASSES, name="macro_f1"),
        ],
    )
    return model


def build_model(
    architecture: str,
    input_shape: Tuple[int, int],
    *,
    conv_filters: Sequence[int] = (32, 64, 128),
    kernel_size: int = 7,
    conv_dropout: float = 0.2,
    rnn_units: int = 96,
    rnn_dropout: float = 0.3,
    attention_units: int = 64,
    dense_units: int = 64,
    dense_dropout: float = 0.3,
    learning_rate: float = 5e-4,
    l2_value: float = 1e-5,
    label_smoothing: float = 0.0,
    focal_loss: bool = False,
    focal_gamma: float = 2.0,
    focal_alpha: Optional[Sequence[float]] = None,
) -> tf.keras.Model:
    inp = layers.Input(shape=input_shape, name="eeg_input")
    x = inp

    use_cnn = architecture not in {"lstm", "gru"}
    if use_cnn:
        for block_idx, filters in enumerate(conv_filters):
            x = residual_conv_block(
                x,
                filters=int(filters),
                kernel_size=kernel_size,
                dropout=conv_dropout,
                l2_value=l2_value,
                name=f"resblock_{block_idx + 1}",
            )

    if architecture == "cnn":
        x = layers.GlobalAveragePooling1D(name="global_average_pool")(x)

    elif architecture == "lstm":
        x = layers.LSTM(
            rnn_units,
            dropout=rnn_dropout,
            name="lstm",
        )(x)

    elif architecture == "gru":
        x = layers.GRU(
            rnn_units,
            dropout=rnn_dropout,
            name="gru",
        )(x)

    elif architecture == "cnn_lstm":
        x = layers.LSTM(
            rnn_units,
            dropout=rnn_dropout,
            name="lstm",
        )(x)

    elif architecture == "cnn_gru":
        x = layers.GRU(
            rnn_units,
            dropout=rnn_dropout,
            name="gru",
        )(x)

    elif architecture == "cnn_bilstm":
        x = layers.Bidirectional(
            layers.LSTM(
                rnn_units,
                return_sequences=False,
                dropout=rnn_dropout,
            ),
            name="bilstm",
        )(x)

    elif architecture == "cnn_attention":
        x = TemporalAttention(
            attention_units=attention_units,
            name="temporal_attention",
        )(x)

    elif architecture == "proposed":
        x = layers.Bidirectional(
            layers.LSTM(
                rnn_units,
                return_sequences=True,
                dropout=rnn_dropout,
            ),
            name="bilstm",
        )(x)
        x = TemporalAttention(
            attention_units=attention_units,
            name="temporal_attention",
        )(x)

    else:
        raise ValueError(f"Unknown architecture: {architecture}")

    x = layers.Dense(
        dense_units,
        activation="relu",
        kernel_regularizer=regularizers.l2(l2_value),
        name="dense",
    )(x)
    x = layers.Dropout(dense_dropout, name="dense_dropout")(x)
    out = layers.Dense(NUM_CLASSES, activation="softmax", name="sleep_stage")(x)

    model = models.Model(inp, out, name=architecture)
    return compile_model(
        model,
        learning_rate=learning_rate,
        label_smoothing=label_smoothing,
        focal_loss=focal_loss,
        focal_gamma=focal_gamma,
        focal_alpha=focal_alpha,
    )


class SleepStageHyperModel(kt.HyperModel):
    def __init__(
        self,
        input_shape: Tuple[int, int],
        label_smoothing: float,
        focal_loss: bool,
        focal_gamma: float,
        focal_alpha: Optional[Sequence[float]],
    ) -> None:
        self.input_shape = input_shape
        self.label_smoothing = label_smoothing
        self.focal_loss = focal_loss
        self.focal_gamma = focal_gamma
        self.focal_alpha = focal_alpha

    def build(self, hp: kt.HyperParameters) -> tf.keras.Model:
        block_count = hp.Int("conv_blocks", min_value=2, max_value=4, default=3)
        base_filters = hp.Choice("base_filters", [16, 32, 48, 64], default=32)
        filter_multiplier = hp.Choice("filter_multiplier", [1, 2], default=2)
        conv_filters = [
            min(base_filters * (filter_multiplier ** i), 256)
            for i in range(block_count)
        ]

        return build_model(
            "proposed",
            self.input_shape,
            conv_filters=conv_filters,
            kernel_size=hp.Choice("kernel_size", [5, 7, 11, 15], default=7),
            conv_dropout=hp.Float(
                "conv_dropout", 0.1, 0.5, step=0.1, default=0.2
            ),
            rnn_units=hp.Choice(
                "rnn_units", [32, 64, 96, 128, 160], default=96
            ),
            rnn_dropout=hp.Float(
                "rnn_dropout", 0.1, 0.5, step=0.1, default=0.3
            ),
            attention_units=hp.Choice(
                "attention_units", [32, 64, 96, 128], default=64
            ),
            dense_units=hp.Choice(
                "dense_units", [32, 64, 128, 192], default=64
            ),
            dense_dropout=hp.Float(
                "dense_dropout", 0.1, 0.5, step=0.1, default=0.3
            ),
            learning_rate=hp.Choice(
                "learning_rate", [1e-3, 5e-4, 3e-4, 1e-4], default=5e-4
            ),
            l2_value=hp.Choice(
                "l2_value", [0.0, 1e-6, 1e-5, 1e-4], default=1e-5
            ),
            label_smoothing=self.label_smoothing,
            focal_loss=self.focal_loss,
            focal_gamma=self.focal_gamma,
            focal_alpha=self.focal_alpha,
        )


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def make_callbacks(
    model_path: Path,
    history_csv: Path,
    tensorboard_dir: Path,
    patience: int,
    reduce_lr_patience: int,
    min_learning_rate: float,
) -> List[tf.keras.callbacks.Callback]:
    return [
        callbacks.ModelCheckpoint(
            filepath=model_path,
            monitor="val_macro_f1",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        callbacks.EarlyStopping(
            monitor="val_macro_f1",
            mode="max",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            mode="min",
            factor=0.5,
            patience=reduce_lr_patience,
            min_lr=min_learning_rate,
            verbose=1,
        ),
        callbacks.CSVLogger(history_csv),
        callbacks.TensorBoard(
            log_dir=str(tensorboard_dir),
            histogram_freq=0,
            write_graph=True,
        ),
        callbacks.TerminateOnNaN(),
    ]


def compute_class_weights(
    y_train: np.ndarray,
    mode: str,
) -> Tuple[Optional[Dict[int, float]], Optional[List[float]]]:
    if mode == "none":
        return None, None
    if mode != "balanced":
        raise ValueError("--class_balance must be 'balanced' or 'none'.")

    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(NUM_CLASSES),
        y=y_train,
    )
    class_weight_dict = {i: float(weight) for i, weight in enumerate(weights)}
    alpha = (weights / weights.sum() * NUM_CLASSES).astype(float).tolist()
    return class_weight_dict, alpha


def make_tf_dataset(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    training: bool,
    seed: int,
) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if training:
        ds = ds.shuffle(
            buffer_size=min(len(y), 20_000),
            seed=seed,
            reshuffle_each_iteration=True,
        )
    ds = ds.batch(batch_size, drop_remainder=False)
    # A fixed one-batch prefetch is more predictable on Windows CPU and avoids
    # version-specific AUTOTUNE graph attributes seen in some TensorFlow builds.
    ds = ds.prefetch(1)
    options = tf.data.Options()
    options.experimental_deterministic = not training
    ds = ds.with_options(options)
    return ds


def _model_shapes_are_compatible(
    model: tf.keras.Model,
    input_shape: Tuple[int, int],
) -> Tuple[bool, str]:
    try:
        actual_input = tuple(int(v) for v in model.input_shape[1:])
        actual_output = int(model.output_shape[-1])
    except Exception as exc:
        return False, f"could not inspect model shapes: {exc}"
    if actual_input != tuple(map(int, input_shape)):
        return False, f"input shape {actual_input} != expected {input_shape}"
    if actual_output != NUM_CLASSES:
        return False, f"output classes {actual_output} != expected {NUM_CLASSES}"
    return True, "ok"


def train_single_model(

    architecture: str,
    input_shape: Tuple[int, int],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    paths: Dict[str, Path],
    train_cfg: TrainingConfig,
    class_weights: Optional[Dict[int, float]],
    focal_alpha: Optional[Sequence[float]],
    focal_loss: bool,
    focal_gamma: float,
    model_kwargs: Optional[Dict[str, Any]] = None,
) -> Tuple[tf.keras.Model, tf.keras.callbacks.History, Dict[str, Any]]:
    model_kwargs = model_kwargs or {}
    run_name = architecture
    model_path = paths["models"] / f"{run_name}.keras"
    history_path = paths["histories"] / f"{run_name}.csv"
    tensorboard_dir = paths["logs"] / run_name

    # Reuse a completed checkpoint after an interrupted long experiment.
    # compile=False avoids version-sensitive optimizer/loss deserialization.
    if (not train_cfg.force_retrain) and model_path.exists() and history_path.exists():
        try:
            print(f"Found completed checkpoint for {architecture}; reusing {model_path}")
            best_model = tf.keras.models.load_model(model_path, compile=False)
            compatible, reason = _model_shapes_are_compatible(best_model, input_shape)
            if not compatible:
                raise ValueError(f"checkpoint is incompatible: {reason}")
            history_df = pd.read_csv(history_path)
            if history_df.empty or "loss" not in history_df.columns:
                raise ValueError("history CSV is empty or incomplete")
            history_dict = {
                c: history_df[c].dropna().tolist()
                for c in history_df.columns if c != "epoch"
            }
            resumed_history = SimpleNamespace(history=history_dict)
            information = {
                "architecture": architecture,
                "parameters": int(best_model.count_params()),
                "training_seconds": 0.0,
                "epochs_completed": int(len(history_df)),
                "best_val_macro_f1": float(history_df["val_macro_f1"].max()) if "val_macro_f1" in history_df else float("nan"),
                "best_val_accuracy": float(history_df["val_accuracy"].max()) if "val_accuracy" in history_df else float("nan"),
                "minimum_val_loss": float(history_df["val_loss"].min()) if "val_loss" in history_df else float("nan"),
                "resumed_from_checkpoint": True,
            }
            return best_model, resumed_history, information
        except Exception as resume_error:
            print(f"Checkpoint resume failed ({resume_error}); training from scratch.")

    model = build_model(
        architecture,
        input_shape,
        label_smoothing=train_cfg.label_smoothing,
        focal_loss=focal_loss,
        focal_gamma=focal_gamma,
        focal_alpha=focal_alpha,
        **model_kwargs,
    )

    start = time.perf_counter()
    history = model.fit(
        make_tf_dataset(
            X_train, y_train, train_cfg.batch_size, True, train_cfg.seed
        ),
        validation_data=make_tf_dataset(
            X_val, y_val, train_cfg.batch_size, False, train_cfg.seed
        ),
        epochs=train_cfg.epochs,
        callbacks=make_callbacks(
            model_path=model_path,
            history_csv=history_path,
            tensorboard_dir=tensorboard_dir,
            patience=train_cfg.patience,
            reduce_lr_patience=train_cfg.reduce_lr_patience,
            min_learning_rate=train_cfg.min_learning_rate,
        ),
        class_weight=class_weights,
        shuffle=False,
        verbose=1,
    )
    training_seconds = time.perf_counter() - start

    best_model = tf.keras.models.load_model(model_path, compile=False)
    information = {
        "architecture": architecture,
        "parameters": int(best_model.count_params()),
        "training_seconds": float(training_seconds),
        "epochs_completed": int(len(history.history["loss"])),
        "best_val_macro_f1": float(max(history.history.get("val_macro_f1", [np.nan]))),
        "best_val_accuracy": float(max(history.history.get("val_accuracy", [np.nan]))),
        "minimum_val_loss": float(min(history.history.get("val_loss", [np.nan]))),
    }
    return best_model, history, information


def export_tuner_trials(
    tuner: kt.Tuner,
    output_csv: Path,
) -> None:
    rows: List[Dict[str, Any]] = []
    for trial_id, trial in tuner.oracle.trials.items():
        row: Dict[str, Any] = {
            "trial_id": trial_id,
            "status": trial.status,
            "score": trial.score,
            "best_step": trial.best_step,
        }
        row.update(trial.hyperparameters.values)
        rows.append(row)
    frame = pd.DataFrame(rows)
    if frame.empty:
        frame = pd.DataFrame(
            columns=["trial_id", "status", "score", "best_step"]
        )
    elif "score" in frame.columns:
        frame = frame.sort_values(
            by="score", ascending=False, na_position="last"
        )
    frame.to_csv(output_csv, index=False)


# ---------------------------------------------------------------------------
# Evaluation, plots, calibration and uncertainty
# ---------------------------------------------------------------------------

def expected_calibration_error(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    bins: int = 15,
) -> float:
    confidences = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    correctness = (predictions == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for left, right in zip(edges[:-1], edges[1:]):
        mask = (confidences > left) & (confidences <= right)
        if np.any(mask):
            ece += np.mean(mask) * abs(
                float(correctness[mask].mean()) - float(confidences[mask].mean())
            )
    return float(ece)


def multiclass_brier_score(
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> float:
    one_hot = tf.keras.utils.to_categorical(y_true, NUM_CLASSES)
    return float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric: Callable[[np.ndarray, np.ndarray], float],
    iterations: int,
    seed: int,
    alpha: float = 0.05,
) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    values: List[float] = []
    n = len(y_true)
    for _ in range(iterations):
        indices = rng.integers(0, n, n)
        try:
            values.append(float(metric(y_true[indices], y_pred[indices])))
        except Exception:
            continue
    point = float(metric(y_true, y_pred))
    if not values:
        return point, float("nan"), float("nan")
    lower = float(np.quantile(values, alpha / 2))
    upper = float(np.quantile(values, 1 - alpha / 2))
    return point, lower, upper


def macro_f1_sklearn(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(
        precision_recall_fscore_support(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        )[2]
    )


def save_training_curves(
    history: tf.keras.callbacks.History,
    architecture: str,
    paths: Dict[str, Path],
) -> None:
    hist = pd.DataFrame(history.history)
    hist.to_csv(paths["histories"] / f"{architecture}_history.csv", index=False)

    for train_key, val_key, ylabel, filename in [
        ("loss", "val_loss", "Loss", "loss"),
        ("accuracy", "val_accuracy", "Accuracy", "accuracy"),
        ("macro_f1", "val_macro_f1", "Macro F1", "macro_f1"),
    ]:
        if train_key not in hist:
            continue
        plt.figure(figsize=(8, 5))
        plt.plot(hist[train_key], label=f"Training {ylabel}")
        if val_key in hist:
            plt.plot(hist[val_key], label=f"Validation {ylabel}")
        plt.xlabel("Epoch")
        plt.ylabel(ylabel)
        plt.title(f"{architecture}: {ylabel}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(
            paths["figures"] / f"{architecture}_{filename}_curve.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

    learning_rate_key = next(
        (key for key in ["learning_rate", "lr"] if key in hist), None
    )
    if learning_rate_key:
        plt.figure(figsize=(8, 5))
        plt.plot(hist[learning_rate_key])
        plt.xlabel("Epoch")
        plt.ylabel("Learning rate")
        plt.yscale("log")
        plt.title(f"{architecture}: Learning-rate schedule")
        plt.tight_layout()
        plt.savefig(
            paths["figures"] / f"{architecture}_learning_rate_curve.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()


def predict_probabilities_in_batches(
    model: tf.keras.Model,
    X: np.ndarray,
    batch_size: int,
    verbose: bool = False,
) -> np.ndarray:
    """Predict without Keras' internal tf.data graph for cross-version stability."""
    n = int(len(X))
    if n == 0:
        return np.empty((0, NUM_CLASSES), dtype=np.float32)
    output = np.empty((n, NUM_CLASSES), dtype=np.float32)
    total_batches = math.ceil(n / batch_size)
    for batch_index, start in enumerate(range(0, n, batch_size), start=1):
        stop = min(start + batch_size, n)
        batch = tf.convert_to_tensor(X[start:stop], dtype=tf.float32)
        values = model(batch, training=False)
        values = np.asarray(values.numpy(), dtype=np.float32)
        if values.shape != (stop - start, NUM_CLASSES):
            raise RuntimeError(
                f"Unexpected prediction shape {values.shape}; "
                f"expected {(stop - start, NUM_CLASSES)}."
            )
        output[start:stop] = values
        if verbose and (batch_index == 1 or batch_index == total_batches or batch_index % 50 == 0):
            print(f"Prediction batch {batch_index}/{total_batches}")
    if not np.all(np.isfinite(output)):
        raise FloatingPointError("Model predictions contain NaN or infinite values.")
    output = np.clip(output, 1e-8, 1.0)
    row_sums = output.sum(axis=1, keepdims=True)
    if np.any(row_sums <= 0):
        raise FloatingPointError("At least one probability row has a non-positive sum.")
    return (output / row_sums).astype(np.float32)


def inference_benchmark(
    model: tf.keras.Model,
    X: np.ndarray,
    batch_size: int,
    repeats: int = 3,
) -> Dict[str, float]:
    sample = X[: min(len(X), 1024)]
    if len(sample) == 0:
        return {
            "benchmark_samples": 0,
            "inference_seconds": float("nan"),
            "milliseconds_per_epoch": float("nan"),
            "epochs_per_second": float("nan"),
        }
    _ = predict_probabilities_in_batches(
        model, sample[: min(len(sample), batch_size)], batch_size, verbose=False
    )
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        _ = predict_probabilities_in_batches(model, sample, batch_size, verbose=False)
        times.append(time.perf_counter() - start)
    median_seconds = float(np.median(times))
    return {
        "benchmark_samples": int(len(sample)),
        "inference_seconds": median_seconds,
        "milliseconds_per_epoch": float(1000 * median_seconds / len(sample)),
        "epochs_per_second": float(len(sample) / median_seconds),
    }


def _save_confusion_matrix_figure(
    cm: np.ndarray,
    architecture: str,
    normalized: bool,
    output_path: Path,
) -> None:
    """Save count or row-normalized confusion matrix with safe formatting."""
    if normalized:
        matrix = cm.astype(np.float64)
        matrix = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1.0)
    else:
        matrix = cm.astype(np.int64, copy=False)

    plt.figure(figsize=(7.5, 6.5))
    plt.imshow(matrix, interpolation="nearest")
    title_suffix = "Normalized" if normalized else "Counts"
    plt.title(f"{architecture}: Confusion Matrix ({title_suffix})")
    plt.colorbar()
    ticks = np.arange(NUM_CLASSES)
    plt.xticks(ticks, CLASS_NAMES, rotation=45)
    plt.yticks(ticks, CLASS_NAMES)
    threshold = float(np.max(matrix)) / 2.0 if matrix.size else 0.0
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            if normalized:
                value = f"{float(matrix[i, j]):.2f}"
            else:
                value = f"{int(matrix[i, j]):d}"
            plt.text(
                j,
                i,
                value,
                ha="center",
                va="center",
                color="white" if float(matrix[i, j]) > threshold else "black",
            )
    plt.ylabel("True stage")
    plt.xlabel("Predicted stage")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def evaluate_model(

    model: tf.keras.Model,
    architecture: str,
    X_test: np.ndarray,
    y_test: np.ndarray,
    subjects_test: np.ndarray,
    recordings_test: np.ndarray,
    positions_test: np.ndarray,
    paths: Dict[str, Path],
    batch_size: int,
    bootstrap_iterations: int,
    seed: int,
) -> Dict[str, Any]:
    if len(X_test) != len(y_test):
        raise ValueError(
            f"X_test/y_test length mismatch: {len(X_test)} vs {len(y_test)}"
        )
    probabilities = predict_probabilities_in_batches(
        model, X_test, batch_size=batch_size, verbose=True
    )
    predictions = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    entropy = -np.sum(
        probabilities * np.log(np.clip(probabilities, 1e-8, 1.0)),
        axis=1,
    )

    prediction_table = pd.DataFrame(
        {
            "subject": subjects_test,
            "recording": recordings_test,
            "epoch_position": positions_test,
            "true_id": y_test,
            "true_label": [CLASS_NAMES[i] for i in y_test],
            "predicted_id": predictions,
            "predicted_label": [CLASS_NAMES[i] for i in predictions],
            "correct": predictions == y_test,
            "confidence": confidence,
            "predictive_entropy": entropy,
        }
    )
    for class_idx, class_name in enumerate(CLASS_NAMES):
        prediction_table[f"prob_{class_name}"] = probabilities[:, class_idx]
    prediction_table.to_csv(
        paths["predictions"] / f"{architecture}_predictions.csv",
        index=False,
    )

    report = classification_report(
        y_test,
        predictions,
        labels=np.arange(NUM_CLASSES),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(report).T.to_csv(
        paths["metrics"] / f"{architecture}_classification_report.csv"
    )
    (paths["metrics"] / f"{architecture}_classification_report.txt").write_text(
        classification_report(
            y_test,
            predictions,
            labels=np.arange(NUM_CLASSES),
            target_names=CLASS_NAMES,
            zero_division=0,
        ),
        encoding="utf-8",
    )

    cm = confusion_matrix(y_test, predictions, labels=np.arange(NUM_CLASSES))
    pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(
        paths["metrics"] / f"{architecture}_confusion_matrix.csv"
    )

    per_class_rows: List[Dict[str, Any]] = []
    for class_idx, class_name in enumerate(CLASS_NAMES):
        tp = int(cm[class_idx, class_idx])
        fn = int(cm[class_idx, :].sum() - tp)
        fp = int(cm[:, class_idx].sum() - tp)
        tn = int(cm.sum() - tp - fn - fp)
        sensitivity = tp / (tp + fn) if tp + fn else 0.0
        specificity = tn / (tn + fp) if tn + fp else 0.0
        precision = tp / (tp + fp) if tp + fp else 0.0
        negative_predictive_value = tn / (tn + fn) if tn + fn else 0.0
        f1 = (
            2 * precision * sensitivity / (precision + sensitivity)
            if precision + sensitivity
            else 0.0
        )
        per_class_rows.append(
            {
                "class": class_name,
                "tp": tp,
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "precision_ppv": precision,
                "sensitivity_recall_tpr": sensitivity,
                "specificity_tnr": specificity,
                "negative_predictive_value": negative_predictive_value,
                "f1_score": f1,
                "support": int(cm[class_idx, :].sum()),
            }
        )
    pd.DataFrame(per_class_rows).to_csv(
        paths["metrics"] / f"{architecture}_per_class_metrics.csv",
        index=False,
    )

    # Confusion matrices. Counts remain integer; normalized values are float.
    _save_confusion_matrix_figure(
        cm,
        architecture,
        normalized=False,
        output_path=paths["figures"] / f"{architecture}_confusion_matrix_counts.png",
    )
    _save_confusion_matrix_figure(
        cm,
        architecture,
        normalized=True,
        output_path=paths["figures"] / f"{architecture}_confusion_matrix_normalized.png",
    )

    y_binary = label_binarize(y_test, classes=np.arange(NUM_CLASSES))

    # ROC curves
    roc_rows = []
    plt.figure(figsize=(8, 6))
    for i, class_name in enumerate(CLASS_NAMES):
        binary_targets = y_binary[:, i]
        if np.unique(binary_targets).size < 2:
            roc_rows.append({"class": class_name, "roc_auc": float("nan")})
            continue
        fpr, tpr, _ = roc_curve(binary_targets, probabilities[:, i])
        class_auc = auc(fpr, tpr)
        roc_rows.append({"class": class_name, "roc_auc": class_auc})
        plt.plot(fpr, tpr, label=f"{class_name} (AUC={class_auc:.3f})")
    if np.unique(y_binary.ravel()).size >= 2:
        micro_fpr, micro_tpr, _ = roc_curve(
            y_binary.ravel(), probabilities.ravel()
        )
        micro_auc = float(auc(micro_fpr, micro_tpr))
        plt.plot(
            micro_fpr, micro_tpr, linestyle=":",
            label=f"Micro (AUC={micro_auc:.3f})"
        )
    else:
        micro_auc = float("nan")
    plt.plot([0, 1], [0, 1], linestyle="--", label="Chance")
    plt.xlabel("False-positive rate")
    plt.ylabel("True-positive rate")
    plt.title(f"{architecture}: One-vs-Rest ROC")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(
        paths["figures"] / f"{architecture}_roc_curves.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()
    pd.DataFrame(roc_rows).to_csv(
        paths["metrics"] / f"{architecture}_roc_auc.csv", index=False
    )

    # Precision-recall curves
    pr_rows = []
    plt.figure(figsize=(8, 6))
    for i, class_name in enumerate(CLASS_NAMES):
        binary_targets = y_binary[:, i]
        if np.unique(binary_targets).size < 2:
            pr_rows.append({"class": class_name, "pr_auc": float("nan")})
            continue
        precision_curve, recall_curve, _ = precision_recall_curve(
            binary_targets, probabilities[:, i]
        )
        # sklearn returns recall in decreasing order; reverse for numerical AUC.
        pr_auc = float(auc(recall_curve[::-1], precision_curve[::-1]))
        pr_rows.append({"class": class_name, "pr_auc": pr_auc})
        plt.plot(
            recall_curve,
            precision_curve,
            label=f"{class_name} (AUC={pr_auc:.3f})",
        )
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"{architecture}: Precision-Recall Curves")
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(
        paths["figures"] / f"{architecture}_precision_recall_curves.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()
    pd.DataFrame(pr_rows).to_csv(
        paths["metrics"] / f"{architecture}_pr_auc.csv", index=False
    )

    # Reliability diagram
    correctness = (predictions == y_test).astype(int)
    try:
        prob_true, prob_pred = calibration_curve(
            correctness,
            confidence,
            n_bins=10,
            strategy="uniform",
        )
    except ValueError:
        prob_true = np.asarray([], dtype=float)
        prob_pred = np.asarray([], dtype=float)
    plt.figure(figsize=(6, 6))
    if len(prob_true):
        plt.plot(prob_pred, prob_true, marker="o", label="Model")
    plt.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
    plt.xlabel("Mean confidence")
    plt.ylabel("Observed accuracy")
    plt.title(f"{architecture}: Reliability Diagram")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        paths["figures"] / f"{architecture}_reliability_diagram.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    # Subject-wise performance
    subject_rows = []
    for subject in np.unique(subjects_test):
        mask = subjects_test == subject
        subject_rows.append(
            {
                "subject": subject,
                "samples": int(mask.sum()),
                "accuracy": float(accuracy_score(y_test[mask], predictions[mask])),
                "balanced_accuracy": float(
                    balanced_accuracy_score(y_test[mask], predictions[mask])
                ),
                "macro_f1": macro_f1_sklearn(y_test[mask], predictions[mask]),
            }
        )
    pd.DataFrame(subject_rows).to_csv(
        paths["metrics"] / f"{architecture}_subjectwise_metrics.csv",
        index=False,
    )

    accuracy_ci = bootstrap_metric_ci(
        y_test,
        predictions,
        accuracy_score,
        bootstrap_iterations,
        seed,
    )
    macro_f1_ci = bootstrap_metric_ci(
        y_test,
        predictions,
        macro_f1_sklearn,
        bootstrap_iterations,
        seed + 1,
    )
    balanced_ci = bootstrap_metric_ci(
        y_test,
        predictions,
        balanced_accuracy_score,
        bootstrap_iterations,
        seed + 2,
    )

    macro_precision, macro_recall, macro_f1, _ = (
        precision_recall_fscore_support(
            y_test,
            predictions,
            average="macro",
            zero_division=0,
        )
    )
    weighted_precision, weighted_recall, weighted_f1, _ = (
        precision_recall_fscore_support(
            y_test,
            predictions,
            average="weighted",
            zero_division=0,
        )
    )

    try:
        macro_roc_auc = float(
            roc_auc_score(
                y_binary,
                probabilities,
                average="macro",
                multi_class="ovr",
            )
        )
    except ValueError:
        macro_roc_auc = float("nan")

    metrics = {
        "model": architecture,
        "test_samples": int(len(y_test)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "accuracy_ci95_low": accuracy_ci[1],
        "accuracy_ci95_high": accuracy_ci[2],
        "balanced_accuracy": float(
            balanced_accuracy_score(y_test, predictions)
        ),
        "balanced_accuracy_ci95_low": balanced_ci[1],
        "balanced_accuracy_ci95_high": balanced_ci[2],
        "macro_precision": float(macro_precision),
        "macro_recall_sensitivity": float(macro_recall),
        "macro_f1": float(macro_f1),
        "macro_f1_ci95_low": macro_f1_ci[1],
        "macro_f1_ci95_high": macro_f1_ci[2],
        "weighted_precision": float(weighted_precision),
        "weighted_recall": float(weighted_recall),
        "weighted_f1": float(weighted_f1),
        "cohen_kappa": float(cohen_kappa_score(y_test, predictions)),
        "matthews_correlation_coefficient": float(
            matthews_corrcoef(y_test, predictions)
        ),
        "macro_roc_auc_ovr": macro_roc_auc,
        "micro_roc_auc": float(micro_auc),
        "mean_confidence": float(confidence.mean()),
        "mean_predictive_entropy": float(entropy.mean()),
        "expected_calibration_error_15_bins": expected_calibration_error(
            y_test, probabilities, bins=15
        ),
        "multiclass_brier_score": multiclass_brier_score(
            y_test, probabilities
        ),
        **inference_benchmark(model, X_test, batch_size),
    }

    write_json(paths["metrics"] / f"{architecture}_summary.json", metrics)
    np.save(paths["predictions"] / f"{architecture}_y_true.npy", y_test)
    np.save(paths["predictions"] / f"{architecture}_y_pred.npy", predictions)
    np.save(
        paths["predictions"] / f"{architecture}_probabilities.npy",
        probabilities,
    )
    return metrics


# ---------------------------------------------------------------------------
# Statistical comparison
# ---------------------------------------------------------------------------

def mcnemar_exact_or_chi_square(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
) -> Dict[str, float]:
    correct_a = pred_a == y_true
    correct_b = pred_b == y_true
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))

    if b + c == 0:
        return {
            "a_correct_b_wrong": b,
            "a_wrong_b_correct": c,
            "statistic": 0.0,
            "p_value": 1.0,
        }

    statistic = (abs(b - c) - 1.0) ** 2 / (b + c)
    p_value = float(chi2.sf(statistic, df=1))
    return {
        "a_correct_b_wrong": b,
        "a_wrong_b_correct": c,
        "statistic": float(statistic),
        "p_value": p_value,
    }


def save_model_comparison_plots(
    comparison: pd.DataFrame,
    paths: Dict[str, Path],
) -> None:
    comparison.to_csv(paths["metrics"] / "all_model_comparison.csv", index=False)

    if comparison.empty:
        return

    for metric in [
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "cohen_kappa",
        "macro_roc_auc_ovr",
    ]:
        if metric not in comparison:
            continue
        ordered = comparison.sort_values(metric, ascending=False)
        plt.figure(figsize=(10, 5))
        plt.bar(ordered["model"], ordered[metric])
        plt.xticks(rotation=35, ha="right")
        plt.ylabel(metric.replace("_", " ").title())
        plt.title(f"Model Comparison: {metric.replace('_', ' ').title()}")
        plt.tight_layout()
        plt.savefig(
            paths["figures"] / f"comparison_{metric}.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Research-grade Sleep-EDF sleep-stage classification pipeline."
    )
    parser.add_argument("--data_dir", type=str, default="./sleep_edf")
    parser.add_argument("--out_dir", type=str, default="./results_sleep_stage_research")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--max_subjects", type=int, default=None)
    parser.add_argument("--max_records", type=int, default=None)
    parser.add_argument("--rebuild_cache", action="store_true")
    parser.add_argument(
        "--force_retrain",
        action="store_true",
        help="Ignore compatible saved model/history checkpoints and train again.",
    )

    parser.add_argument("--channel", type=str, default="EEG Fpz-Cz")
    parser.add_argument("--target_fs", type=int, default=100)
    parser.add_argument("--epoch_seconds", type=int, default=30)
    parser.add_argument("--low_hz", type=float, default=0.3)
    parser.add_argument("--high_hz", type=float, default=35.0)
    parser.add_argument("--filter_order", type=int, default=4)
    parser.add_argument("--trim_wake_minutes", type=int, default=30)
    parser.add_argument("--amplitude_rejection_uv", type=float, default=500.0)
    parser.add_argument("--flat_std_uv", type=float, default=0.1)
    parser.add_argument(
        "--normalization",
        choices=["zscore", "robust_zscore", "none"],
        default="zscore",
    )
    parser.add_argument(
        "--context_epochs",
        type=int,
        default=1,
        help="Odd number of contiguous 30-second epochs to concatenate; try 3 or 5.",
    )

    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--reduce_lr_patience", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--class_balance",
        choices=["balanced", "none"],
        default="balanced",
    )
    parser.add_argument("--label_smoothing", type=float, default=0.0)
    parser.add_argument("--use_focal_loss", action="store_true")
    parser.add_argument("--focal_gamma", type=float, default=2.0)

    parser.add_argument("--tune_trials", type=int, default=30)
    parser.add_argument("--tuner_epochs", type=int, default=30)
    parser.add_argument("--skip_tuning", action="store_true")
    parser.add_argument("--overwrite_tuner", action="store_true")

    parser.add_argument("--run_baselines", action="store_true")
    parser.add_argument("--run_ablations", action="store_true")
    parser.add_argument(
        "--bootstrap_iterations",
        type=int,
        default=1000,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_global_determinism(args.seed)

    output_root = Path(args.out_dir)
    paths = ensure_dirs(output_root)

    environment = configure_gpu()
    environment["pipeline_version"] = PIPELINE_VERSION
    write_json(paths["root"] / "environment.json", environment)
    write_json(paths["root"] / "arguments.json", vars(args))

    preprocessing_cfg = PreprocessingConfig(
        channel=args.channel,
        target_fs=args.target_fs,
        epoch_seconds=args.epoch_seconds,
        low_hz=args.low_hz,
        high_hz=args.high_hz,
        filter_order=args.filter_order,
        trim_wake_minutes=args.trim_wake_minutes,
        amplitude_rejection_uv=args.amplitude_rejection_uv,
        flat_std_uv=args.flat_std_uv,
        normalize=args.normalization,
        context_epochs=args.context_epochs,
    )
    split_cfg = SplitConfig()
    train_cfg = TrainingConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        patience=args.patience,
        reduce_lr_patience=args.reduce_lr_patience,
        seed=args.seed,
        class_balance=args.class_balance,
        label_smoothing=args.label_smoothing,
        force_retrain=args.force_retrain,
    )
    validate_configuration(preprocessing_cfg, train_cfg, args)
    write_json(
        paths["root"] / "configuration.json",
        {
            "preprocessing": asdict(preprocessing_cfg),
            "split": asdict(split_cfg),
            "training": asdict(train_cfg),
        },
    )

    data_dir = Path(args.data_dir)
    if args.download:
        maybe_download_sleep_edf(data_dir, args.max_subjects)

    dataset = build_or_load_dataset(
        data_dir=data_dir,
        cache_dir=paths["cache"],
        cfg=preprocessing_cfg,
        max_records=args.max_records,
        rebuild_cache=args.rebuild_cache,
    )
    dataset = create_context_windows(
        X=dataset["X"],
        y=dataset["y"],
        subjects=dataset["subjects"],
        recordings=dataset["recordings"],
        positions=dataset["positions"],
        context_epochs=args.context_epochs,
    )

    X = dataset["X"]
    y = dataset["y"]
    subjects = dataset["subjects"]
    print(f"Dataset shape: X={X.shape}, y={y.shape}")
    print(f"Unique subjects: {len(np.unique(subjects))}")
    print("Class distribution:", class_distribution(y))

    pd.DataFrame(
        {
            "class_id": np.arange(NUM_CLASSES),
            "class": CLASS_NAMES,
            "count": np.bincount(y, minlength=NUM_CLASSES),
        }
    ).to_csv(paths["metrics"] / "class_distribution.csv", index=False)

    split = find_valid_subject_split(y, subjects, split_cfg, args.seed)
    save_split_manifest(paths, split, dataset)

    train_idx = split["train"]
    val_idx = split["val"]
    test_idx = split["test"]

    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    class_weights, focal_alpha = compute_class_weights(
        y_train, args.class_balance
    )
    write_json(paths["metrics"] / "class_weights.json", class_weights or {})
    write_json(paths["metrics"] / "focal_alpha.json", focal_alpha or [])

    input_shape = tuple(X_train.shape[1:])
    print(
        f"Train={len(y_train)}, validation={len(y_val)}, test={len(y_test)}, "
        f"input_shape={input_shape}"
    )

    model_metrics: List[Dict[str, Any]] = []
    training_information: List[Dict[str, Any]] = []
    predictions_by_model: Dict[str, np.ndarray] = {}

    architectures: List[str] = []
    if args.run_baselines:
        architectures.extend(["cnn", "lstm", "gru", "cnn_lstm", "cnn_gru"])
    if args.run_ablations:
        architectures.extend(["cnn_bilstm", "cnn_attention"])

    for architecture in architectures:
        print("\n" + "=" * 80)
        print(f"Training {architecture}")
        print("=" * 80)
        model, history, info = train_single_model(
            architecture=architecture,
            input_shape=input_shape,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            paths=paths,
            train_cfg=train_cfg,
            class_weights=class_weights,
            focal_alpha=focal_alpha,
            focal_loss=args.use_focal_loss,
            focal_gamma=args.focal_gamma,
        )
        save_training_curves(history, architecture, paths)
        metrics = evaluate_model(
            model=model,
            architecture=architecture,
            X_test=X_test,
            y_test=y_test,
            subjects_test=dataset["subjects"][test_idx],
            recordings_test=dataset["recordings"][test_idx],
            positions_test=dataset["positions"][test_idx],
            paths=paths,
            batch_size=args.batch_size,
            bootstrap_iterations=args.bootstrap_iterations,
            seed=args.seed,
        )
        model_metrics.append(metrics)
        training_information.append(info)
        predictions_by_model[architecture] = np.load(
            paths["predictions"] / f"{architecture}_y_pred.npy"
        )
        tf.keras.backend.clear_session()

    print("\n" + "=" * 80)
    print("Hyperparameter optimization for the proposed model")
    print("=" * 80)

    best_model_kwargs: Dict[str, Any] = {}
    if not args.skip_tuning:
        hypermodel = SleepStageHyperModel(
            input_shape=input_shape,
            label_smoothing=args.label_smoothing,
            focal_loss=args.use_focal_loss,
            focal_gamma=args.focal_gamma,
            focal_alpha=focal_alpha,
        )
        tuner = kt.BayesianOptimization(
            hypermodel=hypermodel,
            objective=kt.Objective("val_macro_f1", direction="max"),
            max_trials=args.tune_trials,
            directory=str(paths["tuner"]),
            project_name="cnn_bilstm_attention",
            overwrite=args.overwrite_tuner,
            seed=args.seed,
        )

        tuner.search(
            make_tf_dataset(
                X_train, y_train, args.batch_size, True, args.seed
            ),
            validation_data=make_tf_dataset(
                X_val, y_val, args.batch_size, False, args.seed
            ),
            epochs=args.tuner_epochs,
            callbacks=[
                callbacks.EarlyStopping(
                    monitor="val_macro_f1",
                    mode="max",
                    patience=max(5, args.patience // 2),
                    restore_best_weights=True,
                ),
                callbacks.ReduceLROnPlateau(
                    monitor="val_loss",
                    factor=0.5,
                    patience=max(2, args.reduce_lr_patience // 2),
                    min_lr=1e-6,
                ),
                callbacks.TerminateOnNaN(),
            ],
            class_weight=class_weights,
            shuffle=False,
            verbose=1,
        )

        best_hps = tuner.get_best_hyperparameters(1)
        if not best_hps:
            raise RuntimeError(
                "Hyperparameter tuning produced no successful trial. "
                "Inspect the tuner directory and trial logs."
            )
        best_hp = best_hps[0]
        write_json(
            paths["metrics"] / "best_hyperparameters.json",
            best_hp.values,
        )
        export_tuner_trials(
            tuner,
            paths["metrics"] / "hyperparameter_trials.csv",
        )

        block_count = int(best_hp.get("conv_blocks"))
        base_filters = int(best_hp.get("base_filters"))
        multiplier = int(best_hp.get("filter_multiplier"))
        best_model_kwargs = {
            "conv_filters": [
                min(base_filters * multiplier ** i, 256)
                for i in range(block_count)
            ],
            "kernel_size": int(best_hp.get("kernel_size")),
            "conv_dropout": float(best_hp.get("conv_dropout")),
            "rnn_units": int(best_hp.get("rnn_units")),
            "rnn_dropout": float(best_hp.get("rnn_dropout")),
            "attention_units": int(best_hp.get("attention_units")),
            "dense_units": int(best_hp.get("dense_units")),
            "dense_dropout": float(best_hp.get("dense_dropout")),
            "learning_rate": float(best_hp.get("learning_rate")),
            "l2_value": float(best_hp.get("l2_value")),
        }

    print("\n" + "=" * 80)
    print("Training final proposed model")
    print("=" * 80)
    proposed_model, proposed_history, proposed_info = train_single_model(
        architecture="proposed",
        input_shape=input_shape,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        paths=paths,
        train_cfg=train_cfg,
        class_weights=class_weights,
        focal_alpha=focal_alpha,
        focal_loss=args.use_focal_loss,
        focal_gamma=args.focal_gamma,
        model_kwargs=best_model_kwargs,
    )
    save_training_curves(proposed_history, "proposed", paths)
    proposed_metrics = evaluate_model(
        model=proposed_model,
        architecture="proposed",
        X_test=X_test,
        y_test=y_test,
        subjects_test=dataset["subjects"][test_idx],
        recordings_test=dataset["recordings"][test_idx],
        positions_test=dataset["positions"][test_idx],
        paths=paths,
        batch_size=args.batch_size,
        bootstrap_iterations=args.bootstrap_iterations,
        seed=args.seed,
    )
    model_metrics.append(proposed_metrics)
    training_information.append(proposed_info)
    predictions_by_model["proposed"] = np.load(
        paths["predictions"] / "proposed_y_pred.npy"
    )

    comparison_df = pd.DataFrame(model_metrics)
    save_model_comparison_plots(comparison_df, paths)
    pd.DataFrame(training_information).to_csv(
        paths["metrics"] / "training_and_complexity_summary.csv",
        index=False,
    )

    # Statistical comparison: each available model versus proposed.
    statistical_rows = []
    proposed_predictions = predictions_by_model["proposed"]
    for model_name, model_predictions in predictions_by_model.items():
        if model_name == "proposed":
            continue
        result = mcnemar_exact_or_chi_square(
            y_test,
            model_predictions,
            proposed_predictions,
        )
        statistical_rows.append(
            {
                "model_a": model_name,
                "model_b": "proposed",
                **result,
                "significant_at_0.05": result["p_value"] < 0.05,
            }
        )
    pd.DataFrame(statistical_rows).to_csv(
        paths["statistics"] / "mcnemar_comparisons.csv",
        index=False,
    )

    # Excel workbook for convenient reporting.
    try:
        with pd.ExcelWriter(
            paths["root"] / "research_results_summary.xlsx",
            engine="openpyxl",
        ) as writer:
            comparison_df.to_excel(writer, sheet_name="Model Comparison", index=False)
            pd.DataFrame(training_information).to_excel(
                writer, sheet_name="Training Complexity", index=False
            )
            pd.DataFrame(statistical_rows).to_excel(
                writer, sheet_name="Statistical Tests", index=False
            )
            pd.DataFrame(
                {
                    "class_id": np.arange(NUM_CLASSES),
                    "class": CLASS_NAMES,
                    "count": np.bincount(y, minlength=NUM_CLASSES),
                }
            ).to_excel(writer, sheet_name="Class Distribution", index=False)
    except Exception as exc:
        print(f"Excel export skipped: {exc}")

    print("\nFinal proposed-model metrics:")
    print(json.dumps(proposed_metrics, indent=2))
    print(f"\nAll outputs saved to: {output_root.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nExecution cancelled by user.")
        raise
    except Exception:
        traceback.print_exc()
        raise
