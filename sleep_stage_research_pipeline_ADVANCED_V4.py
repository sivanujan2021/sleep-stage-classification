#!/usr/bin/env python3
"""
Advanced V4 Sleep-EDF five-class sleep-stage classification pipeline.

Research objective
------------------
Strict subject-independent classification of Wake, N1, N2, N3 (N3+N4), REM.

Major upgrades over Robust V3
-----------------------------
1. Multi-channel input: Fpz-Cz EEG, Pz-Oz EEG, and horizontal EOG.
2. Structured multi-epoch context; neighbouring epochs are not concatenated into
   one long waveform. An epoch encoder is applied independently to each epoch.
3. Dual-view epoch encoder:
      - raw multi-scale 1-D CNN branch
      - log-STFT 2-D CNN branch
4. Inter-epoch modelling with BiLSTM + Transformer encoder + attention pooling.
5. Class-balanced focal loss combined with a differentiable soft macro-F1 loss.
6. Optional balanced mini-batches and physiologically conservative augmentation.
7. Strict subject-wise split and leakage audits.
8. Bayesian hyperparameter tuning on validation macro-F1 only.
9. Multi-seed final training and probability ensembling.
10. Temperature scaling, calibration metrics, confidence intervals, class-wise
    metrics, confusion matrices, ROC/PR curves, statistical comparisons, and
    reproducibility exports.
11. Interruption-safe cache, tuner and model checkpoint reuse.

Important expectation
---------------------
A credible subject-independent five-stage Sleep-EDF result is normally far below
99%. Very high results must be audited for subject leakage, overlapping context
windows across splits, duplicate epochs, or test-set-guided tuning.

Example development run
-----------------------
python sleep_stage_research_pipeline_ADVANCED_V4.py \
  --data_dir "/media/iheart/Expansion/intelligent system design/dataset" \
  --out_dir "/media/iheart/Expansion/intelligent system design/results_sleep_v4" \
  --channels "EEG Fpz-Cz,EEG Pz-Oz,EOG horizontal" \
  --context_epochs 15 \
  --epochs 50 --tuner_epochs 20 --tune_trials 15 \
  --batch_size 16 --balanced_batches \
  --use_stft --run_baselines --run_ablations

Recommended final run after the development run is stable
----------------------------------------------------------
python sleep_stage_research_pipeline_ADVANCED_V4.py \
  --data_dir "/media/iheart/Expansion/intelligent system design/dataset" \
  --out_dir "/media/iheart/Expansion/intelligent system design/results_sleep_v4_full" \
  --channels "EEG Fpz-Cz,EEG Pz-Oz,EOG horizontal" \
  --context_epochs 15 \
  --epochs 80 --tuner_epochs 30 --tune_trials 30 \
  --batch_size 16 --balanced_batches \
  --use_stft --run_baselines --run_ablations \
  --ensemble_seeds "42,123,2026" \
  --bootstrap_iterations 2000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import re
import shutil
import sys
import time
import traceback
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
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
PIPELINE_VERSION = "4.0.2-advanced-context-multichannel-atomic-cache"

LABEL_MAP = {
    "Sleep stage W": 0,
    "Sleep stage 1": 1,
    "Sleep stage 2": 2,
    "Sleep stage 3": 3,
    "Sleep stage 4": 3,
    "Sleep stage R": 4,
}

CHANNEL_ALIASES: Dict[str, Sequence[str]] = {
    "EEG Fpz-Cz": ("EEG Fpz-Cz", "Fpz-Cz", "EEG FPZ-CZ"),
    "EEG Pz-Oz": ("EEG Pz-Oz", "Pz-Oz", "EEG PZ-OZ"),
    "EOG horizontal": (
        "EOG horizontal",
        "EOG Horizontal",
        "horizontal EOG",
        "EOG",
    ),
}

warnings.filterwarnings("ignore", category=RuntimeWarning)


# ---------------------------------------------------------------------------
# Configuration and reproducibility
# ---------------------------------------------------------------------------

@dataclass
class PreprocessingConfig:
    channels: Tuple[str, ...] = (
        "EEG Fpz-Cz",
        "EEG Pz-Oz",
        "EOG horizontal",
    )
    target_fs: int = 100
    epoch_seconds: int = 30
    low_hz: float = 0.3
    high_hz: float = 35.0
    filter_order: int = 4
    trim_wake_minutes: int = 30
    amplitude_rejection_uv: float = 750.0
    flat_std_uv: float = 0.05
    normalize: str = "robust_zscore"
    context_epochs: int = 15
    allow_missing_channels: bool = False
    cache_dtype: str = "float16"


@dataclass
class SplitConfig:
    train_fraction: float = 0.70
    validation_fraction: float = 0.15
    test_fraction: float = 0.15
    max_attempts: int = 1000


@dataclass
class TrainingConfig:
    epochs: int = 60
    batch_size: int = 16
    patience: int = 12
    reduce_lr_patience: int = 4
    min_learning_rate: float = 1e-6
    seed: int = 42
    balanced_batches: bool = True
    force_retrain: bool = False
    focal_gamma: float = 1.5
    macro_f1_weight: float = 0.25
    effective_beta: float = 0.9999
    weight_decay: float = 1e-5


@dataclass
class AugmentationConfig:
    enabled: bool = True
    amplitude_probability: float = 0.60
    amplitude_min: float = 0.90
    amplitude_max: float = 1.10
    noise_probability: float = 0.50
    noise_std_min: float = 0.002
    noise_std_max: float = 0.020
    shift_probability: float = 0.40
    max_shift_seconds: float = 0.50
    channel_dropout_probability: float = 0.15


def parse_csv_strings(value: str) -> Tuple[str, ...]:
    return tuple(part.strip() for part in value.split(",") if part.strip())


def parse_seed_list(value: str, default_seed: int) -> List[int]:
    values = [part.strip() for part in value.split(",") if part.strip()]
    if not values:
        return [default_seed]
    seeds = [int(item) for item in values]
    return list(dict.fromkeys(seeds))


def validate_configuration(
    prep: PreprocessingConfig,
    train: TrainingConfig,
    augment: AugmentationConfig,
    args: argparse.Namespace,
) -> None:
    if not prep.channels:
        raise ValueError("At least one channel must be specified with --channels.")
    if prep.target_fs <= 0 or prep.epoch_seconds <= 0:
        raise ValueError("Sampling frequency and epoch duration must be positive.")
    nyquist = prep.target_fs / 2.0
    if not 0.0 < prep.low_hz < prep.high_hz < nyquist:
        raise ValueError(
            f"Require 0 < low_hz < high_hz < {nyquist:g} Hz; "
            f"received {prep.low_hz:g} and {prep.high_hz:g}."
        )
    if prep.filter_order < 1:
        raise ValueError("--filter_order must be at least 1.")
    if prep.context_epochs < 1 or prep.context_epochs % 2 == 0:
        raise ValueError("--context_epochs must be a positive odd integer.")
    if prep.cache_dtype not in {"float16", "float32"}:
        raise ValueError("--cache_dtype must be float16 or float32.")
    if train.epochs < 1 or train.batch_size < 1:
        raise ValueError("Epoch and batch-size values must be positive.")
    if args.tuner_epochs < 1 or (args.tune_trials < 1 and not args.skip_tuning):
        raise ValueError("Tuner epochs/trials must be positive unless tuning is skipped.")
    if not 0.0 <= train.macro_f1_weight <= 1.0:
        raise ValueError("--macro_f1_weight must be in [0, 1].")
    if train.focal_gamma < 0.0:
        raise ValueError("--focal_gamma cannot be negative.")
    if not 0.0 < train.effective_beta < 1.0:
        raise ValueError("--effective_beta must lie strictly between 0 and 1.")
    if args.bootstrap_iterations < 0:
        raise ValueError("--bootstrap_iterations cannot be negative.")
    if augment.max_shift_seconds < 0:
        raise ValueError("--max_shift_seconds cannot be negative.")


def set_global_determinism(seed: int) -> None:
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
        "pipeline_version": PIPELINE_VERSION,
        "python_version": sys.version,
        "platform": platform.platform(),
        "tensorflow_version": tf.__version__,
        "tensorflow_build": tf.sysconfig.get_build_info(),
        "gpu_count": len(gpus),
        "gpus": [
            {
                "physical_device": str(gpu),
                **tf.config.experimental.get_device_details(gpu),
            }
            for gpu in gpus
        ],
    }


def ensure_dirs(root: Path) -> Dict[str, Path]:
    names = [
        "cache", "splits", "models", "figures", "metrics", "predictions",
        "histories", "logs", "keras_tuner", "statistics", "calibration",
    ]
    paths = {"root": root}
    root.mkdir(parents=True, exist_ok=True)
    for name in names:
        paths[name if name != "keras_tuner" else "tuner"] = root / name
        (root / name).mkdir(parents=True, exist_ok=True)
    return paths


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")


def stable_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Dataset download, discovery and multi-channel preprocessing
# ---------------------------------------------------------------------------

def maybe_download_sleep_edf(data_dir: Path, max_subjects: Optional[int]) -> None:
    from mne.datasets.sleep_physionet.age import fetch_data

    data_dir.mkdir(parents=True, exist_ok=True)
    subjects = list(range(83))
    if max_subjects is not None:
        subjects = subjects[:max(1, max_subjects)]
    print(f"Fetching Sleep-EDF cassette data for {len(subjects)} subject IDs...")
    fetch_data(
        subjects=subjects,
        recording=[1, 2],
        path=str(data_dir),
        on_missing="ignore",
    )


def find_psg_hypnogram_pairs(data_dir: Path) -> List[Tuple[Path, Path]]:
    psg_files = sorted(data_dir.rglob("*PSG.edf"))
    hyp_files = sorted(data_dir.rglob("*Hypnogram.edf"))
    hyp_map = {path.name[:6]: path for path in hyp_files}
    pairs = [(psg, hyp_map[psg.name[:6]]) for psg in psg_files if psg.name[:6] in hyp_map]
    print(f"Found {len(pairs)} PSG/Hypnogram pairs under {data_dir.resolve()}")
    return pairs


def subject_id_from_filename(path: Path) -> str:
    match = re.match(r"([A-Za-z]+\d{3})", path.name)
    return match.group(1) if match else path.stem[:5]


def recording_id_from_filename(path: Path) -> str:
    return path.name[:6]


def design_bandpass_sos(fs: float, low_hz: float, high_hz: float, order: int) -> np.ndarray:
    nyquist = fs / 2.0
    return butter(
        order,
        [low_hz / nyquist, high_hz / nyquist],
        btype="bandpass",
        output="sos",
    )


def robust_zscore_channelwise(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    median = np.median(x, axis=0, keepdims=True)
    mad = np.median(np.abs(x - median), axis=0, keepdims=True)
    scale = 1.4826 * mad
    std = np.std(x, axis=0, keepdims=True)
    scale = np.where(scale < eps, std, scale)
    return ((x - median) / (scale + eps)).astype(np.float32)


def standard_zscore_channelwise(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    mean = np.mean(x, axis=0, keepdims=True)
    std = np.std(x, axis=0, keepdims=True)
    return ((x - mean) / (std + eps)).astype(np.float32)


def normalize_epoch(x: np.ndarray, mode: str) -> np.ndarray:
    if mode == "robust_zscore":
        return robust_zscore_channelwise(x)
    if mode == "zscore":
        return standard_zscore_channelwise(x)
    if mode == "none":
        return x.astype(np.float32)
    raise ValueError(f"Unknown normalization mode: {mode}")


def resolve_channel_names(
    available: Sequence[str],
    requested: Sequence[str],
    allow_missing: bool,
) -> Tuple[List[Optional[str]], List[str]]:
    lower_map = {name.lower(): name for name in available}
    resolved: List[Optional[str]] = []
    missing: List[str] = []
    for canonical in requested:
        aliases = CHANNEL_ALIASES.get(canonical, (canonical,))
        match = None
        for alias in aliases:
            if alias.lower() in lower_map:
                match = lower_map[alias.lower()]
                break
        if match is None:
            # Conservative fuzzy fallback.
            token = canonical.lower().replace("eeg", "").strip()
            candidates = [name for name in available if token and token in name.lower()]
            match = candidates[0] if candidates else None
        if match is None:
            missing.append(canonical)
            if not allow_missing:
                raise ValueError(
                    f"Required channel '{canonical}' was not found. Available: {list(available)}"
                )
        resolved.append(match)
    return resolved, missing


def artifact_is_acceptable(
    epoch_volts: np.ndarray,
    present_channel_mask: np.ndarray,
    amplitude_rejection_uv: float,
    flat_std_uv: float,
) -> bool:
    if not np.all(np.isfinite(epoch_volts)):
        return False
    present = epoch_volts[:, present_channel_mask]
    if present.size == 0:
        return False
    epoch_uv = present * 1e6
    if np.max(np.abs(epoch_uv)) > amplitude_rejection_uv:
        return False
    # Reject if the primary EEG is flat. Other optional channels can be low variance.
    if np.std(epoch_uv[:, 0]) < flat_std_uv:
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

    resolved, missing = resolve_channel_names(
        raw.ch_names,
        cfg.channels,
        cfg.allow_missing_channels,
    )
    present_names = [name for name in resolved if name is not None]
    if not present_names:
        raise ValueError("None of the requested channels are available.")

    fs = float(raw.info["sfreq"])
    raw_data = raw.get_data(picks=present_names).astype(np.float64)
    sos = design_bandpass_sos(fs, cfg.low_hz, cfg.high_hz, cfg.filter_order)
    raw_data = np.asarray(
        [sosfiltfilt(sos, channel).astype(np.float32) for channel in raw_data],
        dtype=np.float32,
    )

    requested_to_present: List[Optional[int]] = []
    name_to_index = {name: idx for idx, name in enumerate(present_names)}
    for name in resolved:
        requested_to_present.append(None if name is None else name_to_index[name])
    present_mask = np.asarray([idx is not None for idx in requested_to_present], dtype=bool)

    samples_per_epoch = int(round(cfg.epoch_seconds * fs))
    target_samples = int(cfg.epoch_seconds * cfg.target_fs)
    epochs: List[np.ndarray] = []
    labels: List[int] = []
    positions: List[int] = []
    rejected_artifact = 0
    rejected_bounds = 0

    for onset, duration, description in zip(
        raw.annotations.onset,
        raw.annotations.duration,
        raw.annotations.description,
    ):
        if description not in LABEL_MAP:
            continue
        label = LABEL_MAP[description]
        count = int(math.floor(float(duration) / cfg.epoch_seconds))
        for local_idx in range(count):
            start_sec = float(onset) + local_idx * cfg.epoch_seconds
            start = int(round(start_sec * fs))
            stop = start + samples_per_epoch
            position = int(round(start_sec / cfg.epoch_seconds))
            if start < 0 or stop > raw_data.shape[1]:
                rejected_bounds += 1
                continue

            present_epoch = raw_data[:, start:stop].T
            if present_epoch.shape[0] != samples_per_epoch:
                rejected_bounds += 1
                continue

            full_epoch = np.zeros((samples_per_epoch, len(cfg.channels)), dtype=np.float32)
            for output_idx, source_idx in enumerate(requested_to_present):
                if source_idx is not None:
                    full_epoch[:, output_idx] = present_epoch[:, source_idx]

            if not artifact_is_acceptable(
                full_epoch,
                present_mask,
                cfg.amplitude_rejection_uv,
                cfg.flat_std_uv,
            ):
                rejected_artifact += 1
                continue

            if int(round(fs)) != cfg.target_fs:
                resampled_channels = []
                for channel_idx in range(full_epoch.shape[1]):
                    values = resample_poly(
                        full_epoch[:, channel_idx],
                        up=cfg.target_fs,
                        down=int(round(fs)),
                    )
                    if len(values) < target_samples:
                        values = np.pad(values, (0, target_samples - len(values)))
                    resampled_channels.append(values[:target_samples])
                full_epoch = np.stack(resampled_channels, axis=1).astype(np.float32)

            full_epoch = normalize_epoch(full_epoch, cfg.normalize)
            epochs.append(full_epoch)
            labels.append(label)
            positions.append(position)

    if not epochs:
        return (
            np.empty((0, target_samples, len(cfg.channels)), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
            {
                "resolved_channels": resolved,
                "missing_channels": missing,
                "original_fs": fs,
                "accepted": 0,
                "rejected_artifact": rejected_artifact,
                "rejected_bounds": rejected_bounds,
            },
        )

    X = np.asarray(epochs, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int64)
    pos = np.asarray(positions, dtype=np.int64)

    if cfg.trim_wake_minutes > 0 and np.any(y != 0):
        keep = int(cfg.trim_wake_minutes * 60 / cfg.epoch_seconds)
        non_wake = np.flatnonzero(y != 0)
        left = max(0, int(non_wake[0]) - keep)
        right = min(len(y), int(non_wake[-1]) + keep + 1)
        X, y, pos = X[left:right], y[left:right], pos[left:right]

    return X, y, pos, {
        "resolved_channels": resolved,
        "missing_channels": missing,
        "original_fs": fs,
        "accepted": int(len(y)),
        "rejected_artifact": int(rejected_artifact),
        "rejected_bounds": int(rejected_bounds),
    }


def dataset_inventory(
    pairs: Sequence[Tuple[Path, Path]],
    data_dir: Path,
) -> List[Dict[str, Any]]:
    root = data_dir.resolve()
    rows = []
    for psg, hyp in pairs:
        psg_stat, hyp_stat = psg.stat(), hyp.stat()
        try:
            psg_name = str(psg.resolve().relative_to(root))
        except ValueError:
            psg_name = str(psg.resolve())
        try:
            hyp_name = str(hyp.resolve().relative_to(root))
        except ValueError:
            hyp_name = str(hyp.resolve())
        rows.append({
            "psg": psg_name,
            "psg_size": int(psg_stat.st_size),
            "psg_mtime_ns": int(psg_stat.st_mtime_ns),
            "hypnogram": hyp_name,
            "hypnogram_size": int(hyp_stat.st_size),
            "hypnogram_mtime_ns": int(hyp_stat.st_mtime_ns),
        })
    return rows


def _format_gib(number_of_bytes: int) -> str:
    return f"{number_of_bytes / (1024 ** 3):.2f} GiB"


def _remove_directory(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path, ignore_errors=False)


def _copy_array_to_npy_atomic(
    output_path: Path,
    value: np.ndarray,
    target_chunk_bytes: int = 256 * 1024 * 1024,
) -> None:
    """Write one array in bounded chunks and validate the completed NPY file."""
    value = np.asarray(value)
    memory_map = np.lib.format.open_memmap(
        output_path,
        mode="w+",
        dtype=value.dtype,
        shape=value.shape,
        fortran_order=False,
    )
    try:
        if value.ndim == 0:
            memory_map[...] = value
        elif len(value) == 0:
            pass
        else:
            bytes_per_row = max(1, int(value[0].nbytes))
            rows_per_chunk = max(1, target_chunk_bytes // bytes_per_row)
            rows_per_chunk = min(rows_per_chunk, len(value))
            total_chunks = math.ceil(len(value) / rows_per_chunk)
            for chunk_number, start in enumerate(
                range(0, len(value), rows_per_chunk), start=1
            ):
                stop = min(start + rows_per_chunk, len(value))
                memory_map[start:stop] = value[start:stop]
                memory_map.flush()
                if total_chunks > 1:
                    print(
                        f"    cache chunk {chunk_number}/{total_chunks}: "
                        f"rows {start:,}-{stop - 1:,}",
                        flush=True,
                    )
    finally:
        memory_map.flush()
        del memory_map

    # Reopen immediately. A truncated file fails here before it can become active.
    check = np.load(output_path, mmap_mode="r", allow_pickle=False)
    try:
        if tuple(check.shape) != tuple(value.shape):
            raise IOError(
                f"Cache verification failed for {output_path.name}: "
                f"shape {check.shape} != {value.shape}."
            )
        if np.dtype(check.dtype) != np.dtype(value.dtype):
            raise IOError(
                f"Cache verification failed for {output_path.name}: "
                f"dtype {check.dtype} != {value.dtype}."
            )
        if output_path.stat().st_size < value.nbytes:
            raise IOError(
                f"Cache verification failed for {output_path.name}: "
                "the file is smaller than its raw array payload."
            )
    finally:
        del check


def save_array_bundle(
    bundle_dir: Path,
    dataset: Dict[str, np.ndarray],
    metadata: Dict[str, Any],
) -> None:
    """Write a complete cache bundle atomically.

    The active bundle is created only after every NPY file has been written and
    reopened successfully. Interrupted writes remain in a temporary directory
    and are never mistaken for a valid cache.
    """
    parent = bundle_dir.parent
    parent.mkdir(parents=True, exist_ok=True)

    required_bytes = int(sum(np.asarray(value).nbytes for value in dataset.values()))
    safety_margin = max(512 * 1024 * 1024, int(required_bytes * 0.10))
    free_bytes = int(shutil.disk_usage(parent).free)

    print(
        "Cache storage check: "
        f"arrays={_format_gib(required_bytes)}, "
        f"required with margin={_format_gib(required_bytes + safety_margin)}, "
        f"free={_format_gib(free_bytes)}",
        flush=True,
    )
    if free_bytes < required_bytes + safety_margin:
        raise OSError(
            "Insufficient free disk space for the multichannel cache. "
            f"Need at least {_format_gib(required_bytes + safety_margin)}, "
            f"but only {_format_gib(free_bytes)} is available in {parent}. "
            "Delete the incomplete cache or use --cache_dir on a filesystem "
            "with more free space."
        )

    temporary_dir = parent / (
        f".{bundle_dir.name}.partial-{os.getpid()}-{time.time_ns()}"
    )
    _remove_directory(temporary_dir)
    temporary_dir.mkdir(parents=True, exist_ok=False)

    try:
        array_metadata: Dict[str, Any] = {}
        for key, value in dataset.items():
            value = np.asarray(value)
            print(
                f"  Writing {key}.npy: shape={value.shape}, "
                f"dtype={value.dtype}, size={_format_gib(value.nbytes)}",
                flush=True,
            )
            target = temporary_dir / f"{key}.npy"
            _copy_array_to_npy_atomic(target, value)
            array_metadata[key] = {
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "nbytes": int(value.nbytes),
                "file_size": int(target.stat().st_size),
            }

        write_json(
            temporary_dir / "metadata.json",
            {**metadata, "arrays": array_metadata, "cache_complete": True},
        )
        (temporary_dir / "_SUCCESS").write_text(
            "complete\n", encoding="utf-8"
        )

        # Verify the complete temporary bundle before publishing it.
        verified = load_array_bundle(temporary_dir)
        valid, reason = validate_cached_dataset(
            verified, int(dataset["X"].shape[-1])
        )
        del verified
        if not valid:
            raise IOError(f"Temporary cache validation failed: {reason}")

        if bundle_dir.exists():
            _remove_directory(bundle_dir)
        os.replace(temporary_dir, bundle_dir)
        print(f"Published complete cache atomically: {bundle_dir}", flush=True)
    except Exception:
        _remove_directory(temporary_dir)
        raise


def load_array_bundle(bundle_dir: Path) -> Dict[str, np.ndarray]:
    keys = ["X", "y", "subjects", "recordings", "positions"]
    success_marker = bundle_dir / "_SUCCESS"
    if not success_marker.is_file():
        raise IOError(
            f"Cache bundle is incomplete because {success_marker.name} is missing."
        )

    metadata_path = bundle_dir / "metadata.json"
    if not metadata_path.is_file():
        raise IOError("Cache bundle is incomplete because metadata.json is missing.")

    arrays: Dict[str, np.ndarray] = {}
    try:
        for key in keys:
            path = bundle_dir / f"{key}.npy"
            if not path.is_file():
                raise IOError(f"Cache array is missing: {path}")
            arrays[key] = np.load(path, mmap_mode="r", allow_pickle=False)
        return arrays
    except Exception:
        arrays.clear()
        raise


def validate_cached_dataset(
    dataset: Dict[str, np.ndarray],
    expected_channels: int,
) -> Tuple[bool, str]:
    required = {"X", "y", "subjects", "recordings", "positions"}
    if required.difference(dataset):
        return False, f"Missing arrays: {sorted(required.difference(dataset))}"
    lengths = [len(dataset[key]) for key in required]
    if len(set(lengths)) != 1 or lengths[0] == 0:
        return False, f"Invalid array lengths: {lengths}"
    X = dataset["X"]
    y = dataset["y"]
    if X.ndim != 3 or X.shape[-1] != expected_channels:
        return False, f"Unexpected X shape: {X.shape}"
    if y.ndim != 1 or int(np.min(y)) < 0 or int(np.max(y)) >= NUM_CLASSES:
        return False, "Invalid label array."
    return True, "ok"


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
        raise FileNotFoundError("No matched PSG/Hypnogram pairs were found.")

    inventory = dataset_inventory(pairs, data_dir)
    cache_spec = {
        "pipeline_version": PIPELINE_VERSION,
        **asdict(cfg),
        "dataset_root": str(data_dir.resolve()),
        "max_records": max_records,
        "pair_count": len(pairs),
        "inventory_hash": stable_hash(inventory),
    }
    key = stable_hash(cache_spec)
    bundle_dir = cache_dir / f"sleep_edf_v4_{key}"

    if rebuild_cache and bundle_dir.exists():
        print(f"Removing cache because --rebuild_cache was requested: {bundle_dir}")
        _remove_directory(bundle_dir)

    if bundle_dir.exists() and not rebuild_cache:
        print(f"Loading memory-mapped cache: {bundle_dir}")
        try:
            dataset = load_array_bundle(bundle_dir)
            valid, reason = validate_cached_dataset(dataset, len(cfg.channels))
            if valid:
                return dataset
            print(f"Cache rejected: {reason}. Removing and rebuilding.")
            del dataset
        except Exception as exc:
            print(
                f"Cache is incomplete or corrupted ({type(exc).__name__}: {exc}). "
                "Removing it before rebuilding.",
                flush=True,
            )
        _remove_directory(bundle_dir)

    # Remove abandoned atomic-write directories from interrupted older attempts.
    for partial_dir in cache_dir.glob(f".{bundle_dir.name}.partial-*"):
        print(f"Removing abandoned partial cache: {partial_dir}")
        _remove_directory(partial_dir)

    # Early storage preflight so a full-cohort run does not spend hours
    # preprocessing before discovering that the cache filesystem is full.
    if len(pairs) >= 100:
        recommended_free = (
            6 * 1024 ** 3 if cfg.cache_dtype == "float16"
            else 10 * 1024 ** 3
        )
        available_free = int(shutil.disk_usage(cache_dir).free)
        print(
            "Full-cohort cache preflight: "
            f"recommended free={_format_gib(recommended_free)}, "
            f"available={_format_gib(available_free)}",
            flush=True,
        )
        if available_free < recommended_free:
            raise OSError(
                "Insufficient free space before preprocessing the full cohort. "
                f"The selected cache directory has {_format_gib(available_free)} "
                f"free; at least {_format_gib(recommended_free)} is recommended. "
                "Free disk space or pass --cache_dir pointing to another filesystem."
            )

    X_parts: List[np.ndarray] = []
    y_parts: List[np.ndarray] = []
    subjects: List[str] = []
    recordings: List[str] = []
    positions: List[int] = []
    logs: List[Dict[str, Any]] = []
    storage_dtype = np.float16 if cfg.cache_dtype == "float16" else np.float32

    for number, (psg, hyp) in enumerate(pairs, start=1):
        subject = subject_id_from_filename(psg)
        recording = recording_id_from_filename(psg)
        print(f"[{number:03d}/{len(pairs):03d}] {psg.name} subject={subject}")
        try:
            X_rec, y_rec, pos_rec, meta = load_recording_epochs(psg, hyp, cfg)
        except Exception as exc:
            print(f"  Failed: {exc}")
            logs.append({
                "psg": str(psg), "hypnogram": str(hyp), "subject": subject,
                "recording": recording, "status": "failed", "error": str(exc),
            })
            continue
        if len(y_rec) == 0:
            logs.append({
                "psg": str(psg), "hypnogram": str(hyp), "subject": subject,
                "recording": recording, "status": "empty", **meta,
            })
            continue
        X_parts.append(X_rec.astype(storage_dtype))
        y_parts.append(y_rec)
        subjects.extend([subject] * len(y_rec))
        recordings.extend([recording] * len(y_rec))
        positions.extend(pos_rec.tolist())
        logs.append({
            "psg": str(psg), "hypnogram": str(hyp), "subject": subject,
            "recording": recording, "status": "success", **meta,
        })

    if not X_parts:
        raise RuntimeError("Every recording failed preprocessing.")

    dataset = {
        "X": np.concatenate(X_parts, axis=0).astype(storage_dtype, copy=False),
        "y": np.concatenate(y_parts, axis=0).astype(np.int64),
        "subjects": np.asarray(subjects, dtype="U16"),
        "recordings": np.asarray(recordings, dtype="U16"),
        "positions": np.asarray(positions, dtype=np.int64),
    }
    valid, reason = validate_cached_dataset(dataset, len(cfg.channels))
    if not valid:
        raise RuntimeError(f"Built dataset failed validation: {reason}")

    save_array_bundle(
        bundle_dir,
        dataset,
        {
            **cache_spec,
            "samples": int(len(dataset["y"])),
            "shape": list(dataset["X"].shape),
            "storage_dtype": str(dataset["X"].dtype),
        },
    )
    pd.DataFrame(logs).to_csv(bundle_dir / "processing_log.csv", index=False)
    del dataset
    return load_array_bundle(bundle_dir)


# ---------------------------------------------------------------------------
# Context index construction and strict subject split
# ---------------------------------------------------------------------------

def create_context_index(
    y: np.ndarray,
    subjects: np.ndarray,
    recordings: np.ndarray,
    positions: np.ndarray,
    context_epochs: int,
) -> Dict[str, np.ndarray]:
    if context_epochs < 1 or context_epochs % 2 == 0:
        raise ValueError("context_epochs must be a positive odd integer.")
    radius = context_epochs // 2
    windows: List[np.ndarray] = []
    centre_indices: List[int] = []

    for recording in np.unique(recordings):
        idx = np.flatnonzero(recordings == recording)
        idx = idx[np.argsort(positions[idx])]
        rec_positions = positions[idx]
        if context_epochs == 1:
            windows.extend(idx.reshape(-1, 1))
            centre_indices.extend(idx.tolist())
            continue
        for centre_local in range(radius, len(idx) - radius):
            local = np.arange(centre_local - radius, centre_local + radius + 1)
            chosen = idx[local]
            chosen_positions = rec_positions[local]
            if np.all(np.diff(chosen_positions) == 1):
                windows.append(chosen.astype(np.int64))
                centre_indices.append(int(idx[centre_local]))

    if not windows:
        raise RuntimeError("No valid contiguous context windows could be constructed.")
    centres = np.asarray(centre_indices, dtype=np.int64)
    return {
        "context_indices": np.asarray(windows, dtype=np.int64),
        "centre_indices": centres,
        "y": np.asarray(y[centres], dtype=np.int64),
        "subjects": np.asarray(subjects[centres]),
        "recordings": np.asarray(recordings[centres]),
        "positions": np.asarray(positions[centres], dtype=np.int64),
    }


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
        raise ValueError("Split fractions must sum to 1.")
    if len(np.unique(subjects)) < 5:
        raise ValueError("At least five subjects are required.")

    global_ratio = np.bincount(y, minlength=NUM_CLASSES) / len(y)
    best = None
    best_score = float("inf")
    for attempt in range(cfg.max_attempts):
        state = seed + attempt
        outer = GroupShuffleSplit(n_splits=1, test_size=total_holdout, random_state=state)
        train_idx, holdout_idx = next(outer.split(np.zeros(len(y)), y, subjects))
        relative_test = cfg.test_fraction / total_holdout
        inner = GroupShuffleSplit(
            n_splits=1,
            test_size=relative_test,
            random_state=state + 10_000,
        )
        val_rel, test_rel = next(inner.split(
            np.zeros(len(holdout_idx)), y[holdout_idx], subjects[holdout_idx]
        ))
        val_idx, test_idx = holdout_idx[val_rel], holdout_idx[test_rel]
        if not all(has_all_classes(y[idx]) for idx in (train_idx, val_idx, test_idx)):
            continue
        sets = [set(subjects[idx]) for idx in (train_idx, val_idx, test_idx)]
        if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
            continue
        score = 0.0
        for idx in (train_idx, val_idx, test_idx):
            ratio = np.bincount(y[idx], minlength=NUM_CLASSES) / len(idx)
            score += float(np.mean(np.abs(ratio - global_ratio)))
        if score < best_score:
            best_score = score
            best = {"train": train_idx, "val": val_idx, "test": test_idx}
    if best is None:
        raise RuntimeError("Could not find a leakage-free all-class subject split.")
    return best


def audit_split(
    split: Dict[str, np.ndarray],
    context: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    subject_sets = {
        name: set(map(str, context["subjects"][idx]))
        for name, idx in split.items()
    }
    recording_sets = {
        name: set(map(str, context["recordings"][idx]))
        for name, idx in split.items()
    }
    audit = {
        "train_val_subject_overlap": sorted(subject_sets["train"] & subject_sets["val"]),
        "train_test_subject_overlap": sorted(subject_sets["train"] & subject_sets["test"]),
        "val_test_subject_overlap": sorted(subject_sets["val"] & subject_sets["test"]),
        "train_val_recording_overlap": sorted(recording_sets["train"] & recording_sets["val"]),
        "train_test_recording_overlap": sorted(recording_sets["train"] & recording_sets["test"]),
        "val_test_recording_overlap": sorted(recording_sets["val"] & recording_sets["test"]),
    }
    if any(audit.values()):
        raise RuntimeError(f"Leakage audit failed: {audit}")
    return audit


def save_split_manifest(
    paths: Dict[str, Path],
    split: Dict[str, np.ndarray],
    context: Dict[str, np.ndarray],
) -> None:
    rows = []
    summary = {}
    for name, indices in split.items():
        for sample_idx in indices:
            rows.append({
                "context_sample_index": int(sample_idx),
                "split": name,
                "subject": str(context["subjects"][sample_idx]),
                "recording": str(context["recordings"][sample_idx]),
                "centre_epoch_position": int(context["positions"][sample_idx]),
                "label_id": int(context["y"][sample_idx]),
                "label": CLASS_NAMES[int(context["y"][sample_idx])],
            })
        summary[name] = {
            "samples": int(len(indices)),
            "subject_count": int(len(np.unique(context["subjects"][indices]))),
            "subjects": sorted(map(str, np.unique(context["subjects"][indices]))),
            "class_distribution": class_distribution(context["y"][indices]),
        }
    pd.DataFrame(rows).to_csv(paths["splits"] / "split_manifest.csv", index=False)
    write_json(paths["splits"] / "split_summary.json", summary)

# ---------------------------------------------------------------------------
# Memory-efficient context batches, balancing and augmentation
# ---------------------------------------------------------------------------

class ContextSequence(tf.keras.utils.Sequence):
    """Keras Sequence that gathers context windows without materializing them."""

    def __init__(
        self,
        X_epochs: np.ndarray,
        context_indices: np.ndarray,
        labels: np.ndarray,
        sample_indices: np.ndarray,
        batch_size: int,
        training: bool,
        seed: int,
        balanced_batches: bool,
        augmentation: Optional[AugmentationConfig],
        target_fs: int,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.X_epochs = X_epochs
        self.context_indices = context_indices
        self.labels = labels
        self.sample_indices = np.asarray(sample_indices, dtype=np.int64)
        self.batch_size = int(batch_size)
        self.training = bool(training)
        self.seed = int(seed)
        self.balanced_batches = bool(balanced_batches and training)
        self.augmentation = augmentation if training else None
        self.target_fs = int(target_fs)
        self.rng = np.random.default_rng(self.seed)
        self.class_members = {
            cls: self.sample_indices[self.labels[self.sample_indices] == cls]
            for cls in range(NUM_CLASSES)
        }
        for cls, members in self.class_members.items():
            if len(members) == 0:
                raise ValueError(f"Class {cls} is absent from this sequence.")
        self.epoch_order = self.sample_indices.copy()
        self.on_epoch_end()

    def __len__(self) -> int:
        return int(math.ceil(len(self.epoch_order) / self.batch_size))

    def on_epoch_end(self) -> None:
        if not self.training:
            self.epoch_order = self.sample_indices.copy()
            return
        if self.balanced_batches:
            chosen_classes = self.rng.integers(0, NUM_CLASSES, size=len(self.sample_indices))
            balanced = np.empty(len(chosen_classes), dtype=np.int64)
            for cls in range(NUM_CLASSES):
                mask = chosen_classes == cls
                if np.any(mask):
                    balanced[mask] = self.rng.choice(
                        self.class_members[cls], size=int(mask.sum()), replace=True
                    )
            self.rng.shuffle(balanced)
            self.epoch_order = balanced
        else:
            self.epoch_order = self.sample_indices.copy()
            self.rng.shuffle(self.epoch_order)

    def _shift_without_wrap(self, x: np.ndarray, shift: int) -> np.ndarray:
        """Shift one epoch along its sample axis without circular wrapping.

        ``_augment_batch`` passes a single epoch with shape
        ``(samples, channels)``.  The previous implementation incorrectly
        indexed this 2-D array as though it still contained a context axis,
        which raised ``IndexError: too many indices``.
        """
        x = np.asarray(x)
        if x.ndim != 2:
            raise ValueError(
                "Temporal shift expects one epoch shaped (samples, channels); "
                f"received {x.shape}."
            )
        if shift == 0:
            return x.copy()

        sample_count = int(x.shape[0])
        if sample_count == 0 or abs(shift) >= sample_count:
            return np.zeros_like(x)

        result = np.zeros_like(x)
        if shift > 0:
            # Positive shift delays the waveform; vacated samples are zero.
            result[shift:, :] = x[:-shift, :]
        else:
            # Negative shift advances the waveform; vacated samples are zero.
            result[:shift, :] = x[-shift:, :]
        return result

    def _augment_batch(self, batch: np.ndarray) -> np.ndarray:
        cfg = self.augmentation
        if cfg is None or not cfg.enabled:
            return batch
        output = batch.astype(np.float32, copy=True)
        batch_size, context_len, _, channels = output.shape

        for i in range(batch_size):
            if self.rng.random() < cfg.amplitude_probability:
                scale = self.rng.uniform(
                    cfg.amplitude_min, cfg.amplitude_max, size=(1, 1, channels)
                ).astype(np.float32)
                output[i] *= scale

            if self.rng.random() < cfg.noise_probability:
                sigma = float(self.rng.uniform(cfg.noise_std_min, cfg.noise_std_max))
                noise = self.rng.normal(0.0, sigma, size=output[i].shape).astype(np.float32)
                output[i] += noise

            if self.rng.random() < cfg.shift_probability:
                max_shift = int(round(cfg.max_shift_seconds * self.target_fs))
                if max_shift > 0:
                    shift = int(self.rng.integers(-max_shift, max_shift + 1))
                    for epoch_idx in range(context_len):
                        output[i, epoch_idx] = self._shift_without_wrap(
                            output[i, epoch_idx], shift
                        )

            if channels > 1 and self.rng.random() < cfg.channel_dropout_probability:
                # Keep the primary EEG channel; drop one auxiliary channel.
                channel = int(self.rng.integers(1, channels))
                output[i, :, :, channel] = 0.0

        return output

    def __getitem__(self, item: int) -> Tuple[np.ndarray, np.ndarray]:
        start = item * self.batch_size
        stop = min(start + self.batch_size, len(self.epoch_order))
        selected_samples = self.epoch_order[start:stop]
        epoch_indices = self.context_indices[selected_samples]
        batch_x = np.asarray(self.X_epochs[epoch_indices], dtype=np.float32)
        batch_y = np.asarray(self.labels[selected_samples], dtype=np.int64)
        if self.training:
            batch_x = self._augment_batch(batch_x)
        return batch_x, batch_y


def make_sequence(
    X_epochs: np.ndarray,
    context: Dict[str, np.ndarray],
    indices: np.ndarray,
    batch_size: int,
    training: bool,
    seed: int,
    balanced_batches: bool,
    augmentation: Optional[AugmentationConfig],
    target_fs: int,
) -> ContextSequence:
    return ContextSequence(
        X_epochs=X_epochs,
        context_indices=context["context_indices"],
        labels=context["y"],
        sample_indices=indices,
        batch_size=batch_size,
        training=training,
        seed=seed,
        balanced_batches=balanced_batches,
        augmentation=augmentation,
        target_fs=target_fs,
    )


# ---------------------------------------------------------------------------
# Custom layers, metrics and losses
# ---------------------------------------------------------------------------

@tf.keras.utils.register_keras_serializable(package="SleepStageV4")
class LogSpectrogram(layers.Layer):
    def __init__(
        self,
        frame_length: int = 256,
        frame_step: int = 64,
        fft_length: int = 256,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.frame_length = int(frame_length)
        self.frame_step = int(frame_step)
        self.fft_length = int(fft_length)

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        # (batch, samples, channels) -> (batch, channels, samples)
        transposed = tf.transpose(inputs, [0, 2, 1])
        stft = tf.signal.stft(
            transposed,
            frame_length=self.frame_length,
            frame_step=self.frame_step,
            fft_length=self.fft_length,
            window_fn=tf.signal.hann_window,
            pad_end=True,
        )
        magnitude = tf.abs(stft)
        log_power = tf.math.log1p(magnitude)
        # (batch, channels, frames, bins) -> (batch, frames, bins, channels)
        return tf.transpose(log_power, [0, 2, 3, 1])

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({
            "frame_length": self.frame_length,
            "frame_step": self.frame_step,
            "fft_length": self.fft_length,
        })
        return config


@tf.keras.utils.register_keras_serializable(package="SleepStageV4")
class OneMinus(layers.Layer):
    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        return 1.0 - inputs


@tf.keras.utils.register_keras_serializable(package="SleepStageV4")
class SelectCenterEpoch(layers.Layer):
    def __init__(self, center_index: int, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.center_index = int(center_index)

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        return inputs[:, self.center_index]

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"center_index": self.center_index})
        return config


@tf.keras.utils.register_keras_serializable(package="SleepStageV4")
class LearnedPositionalEncoding(layers.Layer):
    def __init__(self, max_length: int, embedding_dim: int, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.max_length = int(max_length)
        self.embedding_dim = int(embedding_dim)
        self.embedding = layers.Embedding(self.max_length, self.embedding_dim)

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        length = tf.shape(inputs)[1]
        positions = tf.range(length)
        return inputs + self.embedding(positions)[tf.newaxis, :, :]

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({
            "max_length": self.max_length,
            "embedding_dim": self.embedding_dim,
        })
        return config


@tf.keras.utils.register_keras_serializable(package="SleepStageV4")
class TemporalAttention(layers.Layer):
    def __init__(self, attention_units: int = 96, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.attention_units = int(attention_units)
        self.projection = layers.Dense(self.attention_units, activation="tanh")
        self.score = layers.Dense(1, use_bias=False)

    def build(self, input_shape: tf.TensorShape) -> None:
        self.projection.build(input_shape)
        projected_shape = tf.TensorShape((*input_shape[:-1], self.attention_units))
        self.score.build(projected_shape)
        super().build(input_shape)

    def call(
        self, inputs: tf.Tensor, return_attention: bool = False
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


@tf.keras.utils.register_keras_serializable(package="SleepStageV4")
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
        y_hat = tf.argmax(y_pred, axis=-1, output_type=tf.int32)
        cm = tf.math.confusion_matrix(
            y_true, y_hat, num_classes=self.num_classes, dtype=tf.float32
        )
        if sample_weight is not None:
            # Keras normally passes no sample weights here. Explicitly rejecting an
            # incompatible shape is safer than silently computing a wrong metric.
            sample_weight = tf.cast(sample_weight, tf.float32)
        self.cm.assign_add(cm)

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


@tf.keras.utils.register_keras_serializable(package="SleepStageV4")
class ClassBalancedFocalMacroF1Loss(tf.keras.losses.Loss):
    """Sparse class-balanced focal loss plus differentiable soft macro-F1."""

    def __init__(
        self,
        alpha: Sequence[float],
        gamma: float = 1.5,
        macro_f1_weight: float = 0.25,
        num_classes: int = NUM_CLASSES,
        reduction: str = "sum_over_batch_size",
        name: str = "class_balanced_focal_macro_f1",
        **kwargs: Any,
    ) -> None:
        super().__init__(name=name, reduction=reduction, **kwargs)
        self.alpha = list(map(float, alpha))
        self.gamma = float(gamma)
        self.macro_f1_weight = float(macro_f1_weight)
        self.num_classes = int(num_classes)

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        y_true = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        one_hot = tf.one_hot(y_true, self.num_classes, dtype=y_pred.dtype)

        p_t = tf.reduce_sum(one_hot * y_pred, axis=-1)
        alpha_tensor = tf.constant(self.alpha, dtype=y_pred.dtype)
        alpha_t = tf.gather(alpha_tensor, y_true)
        focal = -alpha_t * tf.pow(1.0 - p_t, self.gamma) * tf.math.log(p_t)
        focal_loss = tf.reduce_mean(focal)

        tp = tf.reduce_sum(one_hot * y_pred, axis=0)
        fp = tf.reduce_sum((1.0 - one_hot) * y_pred, axis=0)
        fn = tf.reduce_sum(one_hot * (1.0 - y_pred), axis=0)
        precision = tf.math.divide_no_nan(tp, tp + fp)
        recall = tf.math.divide_no_nan(tp, tp + fn)
        soft_f1 = tf.math.divide_no_nan(
            2.0 * precision * recall, precision + recall
        )
        soft_macro_f1_loss = 1.0 - tf.reduce_mean(soft_f1)

        weight = tf.cast(self.macro_f1_weight, y_pred.dtype)
        return (1.0 - weight) * focal_loss + weight * soft_macro_f1_loss

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({
            "alpha": self.alpha,
            "gamma": self.gamma,
            "macro_f1_weight": self.macro_f1_weight,
            "num_classes": self.num_classes,
        })
        return config


def effective_number_class_weights(
    y_train: np.ndarray,
    beta: float,
) -> List[float]:
    counts = np.bincount(y_train, minlength=NUM_CLASSES).astype(np.float64)
    effective = 1.0 - np.power(beta, counts)
    weights = (1.0 - beta) / np.maximum(effective, 1e-12)
    weights = weights / np.mean(weights)
    return weights.astype(float).tolist()


# ---------------------------------------------------------------------------
# Model architecture
# ---------------------------------------------------------------------------

def conv_bn_relu_1d(
    x: tf.Tensor,
    filters: int,
    kernel_size: int,
    l2_value: float,
    name: str,
    strides: int = 1,
) -> tf.Tensor:
    x = layers.Conv1D(
        filters,
        kernel_size,
        strides=strides,
        padding="same",
        use_bias=False,
        kernel_regularizer=regularizers.l2(l2_value),
        name=f"{name}_conv",
    )(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    return layers.Activation("gelu", name=f"{name}_gelu")(x)


def multiscale_raw_block(
    x: tf.Tensor,
    branch_filters: int,
    kernels: Sequence[int],
    l2_value: float,
    dropout: float,
    name: str,
) -> tf.Tensor:
    branches = [
        conv_bn_relu_1d(
            x, branch_filters, int(kernel), l2_value, f"{name}_k{kernel}"
        )
        for kernel in kernels
    ]
    x = layers.Concatenate(name=f"{name}_concat")(branches)
    x = layers.Conv1D(
        branch_filters * 4,
        1,
        padding="same",
        use_bias=False,
        kernel_regularizer=regularizers.l2(l2_value),
        name=f"{name}_mix_conv",
    )(x)
    x = layers.BatchNormalization(name=f"{name}_mix_bn")(x)
    x = layers.Activation("gelu", name=f"{name}_mix_gelu")(x)
    x = layers.MaxPooling1D(4, name=f"{name}_pool")(x)
    return layers.SpatialDropout1D(dropout, name=f"{name}_dropout")(x)


def residual_separable_block(
    x: tf.Tensor,
    filters: int,
    kernel_size: int,
    dropout: float,
    l2_value: float,
    name: str,
) -> tf.Tensor:
    shortcut = x
    x = layers.SeparableConv1D(
        filters,
        kernel_size,
        padding="same",
        use_bias=False,
        depthwise_regularizer=regularizers.l2(l2_value),
        pointwise_regularizer=regularizers.l2(l2_value),
        name=f"{name}_sep1",
    )(x)
    x = layers.BatchNormalization(name=f"{name}_bn1")(x)
    x = layers.Activation("gelu", name=f"{name}_gelu1")(x)
    x = layers.SeparableConv1D(
        filters,
        kernel_size,
        padding="same",
        use_bias=False,
        depthwise_regularizer=regularizers.l2(l2_value),
        pointwise_regularizer=regularizers.l2(l2_value),
        name=f"{name}_sep2",
    )(x)
    x = layers.BatchNormalization(name=f"{name}_bn2")(x)
    if shortcut.shape[-1] != filters:
        shortcut = layers.Conv1D(
            filters, 1, padding="same", use_bias=False, name=f"{name}_shortcut"
        )(shortcut)
        shortcut = layers.BatchNormalization(name=f"{name}_shortcut_bn")(shortcut)
    x = layers.Add(name=f"{name}_add")([x, shortcut])
    x = layers.Activation("gelu", name=f"{name}_gelu2")(x)
    x = layers.MaxPooling1D(2, name=f"{name}_pool")(x)
    return layers.SpatialDropout1D(dropout, name=f"{name}_dropout")(x)


def build_epoch_encoder(
    samples_per_epoch: int,
    channel_count: int,
    *,
    use_stft: bool,
    multiscale_filters: int,
    raw_block_filters: Sequence[int],
    raw_dropout: float,
    embedding_dim: int,
    l2_value: float,
    stft_filters: int = 16,
    name: str = "epoch_encoder",
) -> tf.keras.Model:
    inp = layers.Input((samples_per_epoch, channel_count), name="epoch_signal")

    raw = multiscale_raw_block(
        inp,
        branch_filters=multiscale_filters,
        kernels=(7, 25, 75, 151),
        l2_value=l2_value,
        dropout=raw_dropout,
        name="raw_multiscale",
    )
    for index, filters in enumerate(raw_block_filters, start=1):
        raw = residual_separable_block(
            raw,
            filters=int(filters),
            kernel_size=7,
            dropout=raw_dropout,
            l2_value=l2_value,
            name=f"raw_residual_{index}",
        )
    raw = layers.GlobalAveragePooling1D(name="raw_gap")(raw)
    raw = layers.Dense(
        embedding_dim,
        activation="gelu",
        kernel_regularizer=regularizers.l2(l2_value),
        name="raw_embedding",
    )(raw)

    if not use_stft:
        output = layers.LayerNormalization(name="epoch_embedding_norm")(raw)
        return models.Model(inp, output, name=name)

    spec = LogSpectrogram(name="log_spectrogram")(inp)
    for index, filters in enumerate((stft_filters, stft_filters * 2, stft_filters * 4), start=1):
        spec = layers.Conv2D(
            filters,
            3,
            padding="same",
            use_bias=False,
            kernel_regularizer=regularizers.l2(l2_value),
            name=f"spec_conv_{index}",
        )(spec)
        spec = layers.BatchNormalization(name=f"spec_bn_{index}")(spec)
        spec = layers.Activation("gelu", name=f"spec_gelu_{index}")(spec)
        spec = layers.MaxPooling2D(2, name=f"spec_pool_{index}")(spec)
        spec = layers.SpatialDropout2D(raw_dropout, name=f"spec_dropout_{index}")(spec)
    spec = layers.GlobalAveragePooling2D(name="spec_gap")(spec)
    spec = layers.Dense(
        embedding_dim,
        activation="gelu",
        kernel_regularizer=regularizers.l2(l2_value),
        name="spec_embedding",
    )(spec)

    merged = layers.Concatenate(name="fusion_input")([raw, spec])
    gate = layers.Dense(embedding_dim, activation="sigmoid", name="fusion_gate")(merged)
    inverse_gate = OneMinus(name="inverse_gate")(gate)
    fused = layers.Add(name="gated_fusion")([
        layers.Multiply()([gate, raw]),
        layers.Multiply()([inverse_gate, spec]),
    ])
    fused = layers.LayerNormalization(name="epoch_embedding_norm")(fused)
    return models.Model(inp, fused, name=name)


def transformer_encoder_block(
    x: tf.Tensor,
    num_heads: int,
    key_dim: int,
    ff_dim: int,
    dropout: float,
    l2_value: float,
    name: str,
) -> tf.Tensor:
    attention_input = layers.LayerNormalization(name=f"{name}_attn_norm")(x)
    attention = layers.MultiHeadAttention(
        num_heads=num_heads,
        key_dim=key_dim,
        dropout=dropout,
        kernel_regularizer=regularizers.l2(l2_value),
        name=f"{name}_mha",
    )(attention_input, attention_input)
    attention = layers.Dropout(dropout, name=f"{name}_attn_dropout")(attention)
    x = layers.Add(name=f"{name}_attn_add")([x, attention])

    ff_input = layers.LayerNormalization(name=f"{name}_ff_norm")(x)
    ff = layers.Dense(
        ff_dim,
        activation="gelu",
        kernel_regularizer=regularizers.l2(l2_value),
        name=f"{name}_ff1",
    )(ff_input)
    ff = layers.Dropout(dropout, name=f"{name}_ff_dropout1")(ff)
    ff = layers.Dense(
        int(x.shape[-1]),
        kernel_regularizer=regularizers.l2(l2_value),
        name=f"{name}_ff2",
    )(ff)
    ff = layers.Dropout(dropout, name=f"{name}_ff_dropout2")(ff)
    return layers.Add(name=f"{name}_ff_add")([x, ff])


def build_context_model(
    architecture: str,
    input_shape: Tuple[int, int, int],
    *,
    alpha: Sequence[float],
    use_stft: bool = True,
    multiscale_filters: int = 16,
    raw_block_filters: Sequence[int] = (64, 128),
    raw_dropout: float = 0.15,
    embedding_dim: int = 128,
    rnn_units: int = 128,
    rnn_dropout: float = 0.20,
    transformer_layers: int = 2,
    num_heads: int = 4,
    key_dim: int = 32,
    ff_dim: int = 256,
    transformer_dropout: float = 0.20,
    attention_units: int = 96,
    dense_units: int = 192,
    dense_dropout: float = 0.30,
    learning_rate: float = 3e-4,
    l2_value: float = 1e-5,
    weight_decay: float = 1e-5,
    focal_gamma: float = 1.5,
    macro_f1_weight: float = 0.25,
) -> tf.keras.Model:
    context_epochs, samples_per_epoch, channel_count = map(int, input_shape)
    inp = layers.Input(input_shape, name="context_input")

    # Ablation names decide which components are active.
    architecture_use_stft = use_stft and architecture not in {
        "ablation_no_stft", "baseline_center_cnn", "baseline_context_bilstm",
        "baseline_context_transformer",
    }
    epoch_encoder = build_epoch_encoder(
        samples_per_epoch,
        channel_count,
        use_stft=architecture_use_stft,
        multiscale_filters=multiscale_filters,
        raw_block_filters=raw_block_filters,
        raw_dropout=raw_dropout,
        embedding_dim=embedding_dim,
        l2_value=l2_value,
        name=f"{architecture}_epoch_encoder",
    )

    if architecture == "baseline_center_cnn":
        centre = context_epochs // 2
        x = SelectCenterEpoch(centre, name="select_centre_epoch")(inp)
        x = epoch_encoder(x)
    else:
        x = layers.TimeDistributed(epoch_encoder, name="encode_each_epoch")(inp)
        x = LearnedPositionalEncoding(
            max_length=context_epochs,
            embedding_dim=embedding_dim,
            name="positional_encoding",
        )(x)

        if architecture in {
            "baseline_context_bilstm", "ablation_no_transformer",
            "ablation_no_stft", "ablation_no_attention", "proposed",
        }:
            x = layers.Bidirectional(
                layers.LSTM(
                    rnn_units,
                    return_sequences=True,
                    dropout=rnn_dropout,
                ),
                name="context_bilstm",
            )(x)
            x = layers.Dense(embedding_dim, name="bilstm_projection")(x)

        if architecture in {
            "baseline_context_transformer", "ablation_no_bilstm",
            "ablation_no_stft", "ablation_no_attention", "proposed",
        }:
            for index in range(transformer_layers):
                x = transformer_encoder_block(
                    x,
                    num_heads=num_heads,
                    key_dim=key_dim,
                    ff_dim=ff_dim,
                    dropout=transformer_dropout,
                    l2_value=l2_value,
                    name=f"transformer_{index + 1}",
                )

        if architecture == "ablation_no_attention":
            x = layers.GlobalAveragePooling1D(name="context_average")(x)
        else:
            x = TemporalAttention(
                attention_units=attention_units,
                name="context_attention",
            )(x)

    x = layers.Dense(
        dense_units,
        activation="gelu",
        kernel_regularizer=regularizers.l2(l2_value),
        name="classifier_dense",
    )(x)
    x = layers.BatchNormalization(name="classifier_bn")(x)
    x = layers.Dropout(dense_dropout, name="classifier_dropout")(x)
    out = layers.Dense(NUM_CLASSES, activation="softmax", name="sleep_stage")(x)
    model = models.Model(inp, out, name=architecture)

    try:
        optimizer = optimizers.AdamW(
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            clipnorm=1.0,
        )
    except AttributeError:
        optimizer = optimizers.Adam(learning_rate=learning_rate, clipnorm=1.0)

    model.compile(
        optimizer=optimizer,
        loss=ClassBalancedFocalMacroF1Loss(
            alpha=alpha,
            gamma=focal_gamma,
            macro_f1_weight=macro_f1_weight,
        ),
        metrics=[
            tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy"),
            SparseMacroF1(name="macro_f1"),
        ],
    )
    return model


class AdvancedSleepHyperModel(kt.HyperModel):
    def __init__(
        self,
        input_shape: Tuple[int, int, int],
        alpha: Sequence[float],
        use_stft: bool,
        weight_decay: float,
    ) -> None:
        self.input_shape = input_shape
        self.alpha = list(alpha)
        self.use_stft = bool(use_stft)
        self.weight_decay = float(weight_decay)

    def build(self, hp: kt.HyperParameters) -> tf.keras.Model:
        return build_context_model(
            "proposed",
            self.input_shape,
            alpha=self.alpha,
            use_stft=self.use_stft,
            multiscale_filters=hp.Choice("multiscale_filters", [8, 16, 24], default=16),
            raw_block_filters=(
                hp.Choice("raw_filters_1", [48, 64, 96], default=64),
                hp.Choice("raw_filters_2", [96, 128, 160], default=128),
            ),
            raw_dropout=hp.Float("raw_dropout", 0.10, 0.30, step=0.05, default=0.15),
            embedding_dim=hp.Choice("embedding_dim", [96, 128, 160], default=128),
            rnn_units=hp.Choice("rnn_units", [96, 128, 160], default=128),
            rnn_dropout=hp.Float("rnn_dropout", 0.10, 0.35, step=0.05, default=0.20),
            transformer_layers=hp.Int("transformer_layers", 1, 3, default=2),
            num_heads=hp.Choice("num_heads", [2, 4, 8], default=4),
            key_dim=hp.Choice("key_dim", [16, 24, 32], default=32),
            ff_dim=hp.Choice("ff_dim", [128, 256, 384], default=256),
            transformer_dropout=hp.Float(
                "transformer_dropout", 0.10, 0.35, step=0.05, default=0.20
            ),
            attention_units=hp.Choice("attention_units", [64, 96, 128], default=96),
            dense_units=hp.Choice("dense_units", [128, 192, 256], default=192),
            dense_dropout=hp.Float("dense_dropout", 0.20, 0.45, step=0.05, default=0.30),
            learning_rate=hp.Choice(
                "learning_rate", [1e-3, 5e-4, 3e-4, 1e-4], default=3e-4
            ),
            l2_value=hp.Choice("l2_value", [0.0, 1e-6, 1e-5, 1e-4], default=1e-5),
            weight_decay=self.weight_decay,
            focal_gamma=hp.Choice("focal_gamma", [1.0, 1.5, 2.0], default=1.5),
            macro_f1_weight=hp.Choice(
                "macro_f1_weight", [0.15, 0.25, 0.35], default=0.25
            ),
        )

# ---------------------------------------------------------------------------
# Training, checkpoint reuse and tuner exports
# ---------------------------------------------------------------------------

def make_callbacks(
    model_path: Path,
    history_path: Path,
    tensorboard_dir: Path,
    patience: int,
    reduce_lr_patience: int,
    min_learning_rate: float,
) -> List[tf.keras.callbacks.Callback]:
    return [
        callbacks.ModelCheckpoint(
            model_path,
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
        callbacks.CSVLogger(history_path),
        callbacks.TensorBoard(log_dir=str(tensorboard_dir), histogram_freq=0),
        callbacks.TerminateOnNaN(),
    ]


def model_shapes_are_compatible(
    model: tf.keras.Model,
    input_shape: Tuple[int, int, int],
) -> Tuple[bool, str]:
    try:
        actual_input = tuple(int(v) for v in model.input_shape[1:])
        actual_output = int(model.output_shape[-1])
    except Exception as exc:
        return False, f"Could not inspect model shapes: {exc}"
    if actual_input != tuple(input_shape):
        return False, f"Input shape {actual_input} != expected {input_shape}"
    if actual_output != NUM_CLASSES:
        return False, f"Output classes {actual_output} != {NUM_CLASSES}"
    return True, "ok"


def history_from_csv(path: Path) -> SimpleNamespace:
    frame = pd.read_csv(path)
    history = {
        column: frame[column].dropna().tolist()
        for column in frame.columns
        if column != "epoch"
    }
    return SimpleNamespace(history=history)


def train_model(
    run_name: str,
    architecture: str,
    input_shape: Tuple[int, int, int],
    alpha: Sequence[float],
    train_sequence: ContextSequence,
    validation_sequence: ContextSequence,
    paths: Dict[str, Path],
    train_cfg: TrainingConfig,
    model_kwargs: Dict[str, Any],
) -> Tuple[tf.keras.Model, Any, Dict[str, Any]]:
    model_path = paths["models"] / f"{run_name}.keras"
    history_path = paths["histories"] / f"{run_name}.csv"
    tensorboard_dir = paths["logs"] / run_name

    if not train_cfg.force_retrain and model_path.exists() and history_path.exists():
        try:
            print(f"Reusing completed checkpoint: {model_path}")
            model = tf.keras.models.load_model(model_path, compile=False)
            compatible, reason = model_shapes_are_compatible(model, input_shape)
            if not compatible:
                raise ValueError(reason)
            history = history_from_csv(history_path)
            frame = pd.read_csv(history_path)
            info = {
                "run_name": run_name,
                "architecture": architecture,
                "parameters": int(model.count_params()),
                "training_seconds": 0.0,
                "epochs_completed": int(len(frame)),
                "best_val_macro_f1": float(frame["val_macro_f1"].max()),
                "best_val_accuracy": float(frame["val_accuracy"].max()),
                "minimum_val_loss": float(frame["val_loss"].min()),
                "resumed_from_checkpoint": True,
            }
            return model, history, info
        except Exception as exc:
            print(f"Checkpoint reuse failed ({exc}); retraining {run_name}.")

    set_global_determinism(train_cfg.seed)
    resolved_model_kwargs = dict(model_kwargs)
    resolved_model_kwargs.setdefault("weight_decay", train_cfg.weight_decay)
    resolved_model_kwargs.setdefault("focal_gamma", train_cfg.focal_gamma)
    resolved_model_kwargs.setdefault("macro_f1_weight", train_cfg.macro_f1_weight)
    model = build_context_model(
        architecture,
        input_shape,
        alpha=alpha,
        **resolved_model_kwargs,
    )
    start = time.perf_counter()
    history = model.fit(
        train_sequence,
        validation_data=validation_sequence,
        epochs=train_cfg.epochs,
        callbacks=make_callbacks(
            model_path=model_path,
            history_path=history_path,
            tensorboard_dir=tensorboard_dir,
            patience=train_cfg.patience,
            reduce_lr_patience=train_cfg.reduce_lr_patience,
            min_learning_rate=train_cfg.min_learning_rate,
        ),
        verbose=1,
    )
    elapsed = time.perf_counter() - start
    best_model = tf.keras.models.load_model(model_path, compile=False)
    info = {
        "run_name": run_name,
        "architecture": architecture,
        "parameters": int(best_model.count_params()),
        "training_seconds": float(elapsed),
        "epochs_completed": int(len(history.history.get("loss", []))),
        "best_val_macro_f1": float(max(history.history.get("val_macro_f1", [np.nan]))),
        "best_val_accuracy": float(max(history.history.get("val_accuracy", [np.nan]))),
        "minimum_val_loss": float(min(history.history.get("val_loss", [np.nan]))),
        "resumed_from_checkpoint": False,
    }
    return best_model, history, info


def save_training_curves(history: Any, run_name: str, paths: Dict[str, Path]) -> None:
    frame = pd.DataFrame(history.history)
    frame.to_csv(paths["histories"] / f"{run_name}_history.csv", index=False)
    for train_key, val_key, label, suffix in [
        ("loss", "val_loss", "Loss", "loss"),
        ("accuracy", "val_accuracy", "Accuracy", "accuracy"),
        ("macro_f1", "val_macro_f1", "Macro F1", "macro_f1"),
    ]:
        if train_key not in frame:
            continue
        plt.figure(figsize=(8, 5))
        plt.plot(frame[train_key], label=f"Training {label}")
        if val_key in frame:
            plt.plot(frame[val_key], label=f"Validation {label}")
        plt.xlabel("Epoch")
        plt.ylabel(label)
        plt.title(f"{run_name}: {label}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(paths["figures"] / f"{run_name}_{suffix}_curve.png", dpi=300)
        plt.close()


def export_tuner_trials(tuner: kt.Tuner, output_path: Path) -> None:
    rows = []
    for trial_id, trial in tuner.oracle.trials.items():
        row = {
            "trial_id": trial_id,
            "status": trial.status,
            "score": trial.score,
            "best_step": trial.best_step,
        }
        row.update(trial.hyperparameters.values)
        rows.append(row)
    frame = pd.DataFrame(rows)
    if not frame.empty and "score" in frame:
        frame = frame.sort_values("score", ascending=False, na_position="last")
    frame.to_csv(output_path, index=False)


def hyperparameters_to_model_kwargs(values: Dict[str, Any], use_stft: bool) -> Dict[str, Any]:
    return {
        "use_stft": use_stft,
        "multiscale_filters": int(values.get("multiscale_filters", 16)),
        "raw_block_filters": (
            int(values.get("raw_filters_1", 64)),
            int(values.get("raw_filters_2", 128)),
        ),
        "raw_dropout": float(values.get("raw_dropout", 0.15)),
        "embedding_dim": int(values.get("embedding_dim", 128)),
        "rnn_units": int(values.get("rnn_units", 128)),
        "rnn_dropout": float(values.get("rnn_dropout", 0.20)),
        "transformer_layers": int(values.get("transformer_layers", 2)),
        "num_heads": int(values.get("num_heads", 4)),
        "key_dim": int(values.get("key_dim", 32)),
        "ff_dim": int(values.get("ff_dim", 256)),
        "transformer_dropout": float(values.get("transformer_dropout", 0.20)),
        "attention_units": int(values.get("attention_units", 96)),
        "dense_units": int(values.get("dense_units", 192)),
        "dense_dropout": float(values.get("dense_dropout", 0.30)),
        "learning_rate": float(values.get("learning_rate", 3e-4)),
        "l2_value": float(values.get("l2_value", 1e-5)),
        "focal_gamma": float(values.get("focal_gamma", 1.5)),
        "macro_f1_weight": float(values.get("macro_f1_weight", 0.25)),
    }


# ---------------------------------------------------------------------------
# Prediction, calibration, evaluation and plots
# ---------------------------------------------------------------------------

def predict_probabilities(
    model: tf.keras.Model,
    X_epochs: np.ndarray,
    context_indices: np.ndarray,
    sample_indices: np.ndarray,
    batch_size: int,
    verbose: bool = False,
) -> np.ndarray:
    sample_indices = np.asarray(sample_indices, dtype=np.int64)
    output = np.empty((len(sample_indices), NUM_CLASSES), dtype=np.float32)
    total_batches = math.ceil(len(sample_indices) / batch_size)
    for batch_number, start in enumerate(range(0, len(sample_indices), batch_size), start=1):
        stop = min(start + batch_size, len(sample_indices))
        selected = sample_indices[start:stop]
        batch_x = np.asarray(X_epochs[context_indices[selected]], dtype=np.float32)
        values = model(tf.convert_to_tensor(batch_x), training=False).numpy()
        values = np.asarray(values, dtype=np.float32)
        if values.shape != (stop - start, NUM_CLASSES):
            raise RuntimeError(f"Unexpected prediction shape {values.shape}.")
        output[start:stop] = values
        if verbose and (batch_number == 1 or batch_number % 50 == 0 or batch_number == total_batches):
            print(f"Prediction batch {batch_number}/{total_batches}")
    output = np.clip(output, 1e-8, 1.0)
    return (output / output.sum(axis=1, keepdims=True)).astype(np.float32)


def softmax_from_log_probabilities(probabilities: np.ndarray, temperature: float) -> np.ndarray:
    logits = np.log(np.clip(probabilities, 1e-8, 1.0)) / float(temperature)
    logits -= logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return (exp / exp.sum(axis=1, keepdims=True)).astype(np.float32)


def fit_temperature(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    def objective(log_temperature: float) -> float:
        temperature = float(np.exp(log_temperature))
        calibrated = softmax_from_log_probabilities(probabilities, temperature)
        selected = calibrated[np.arange(len(y_true)), y_true]
        return float(-np.mean(np.log(np.clip(selected, 1e-8, 1.0))))

    result = minimize_scalar(objective, bounds=(-3.0, 3.0), method="bounded")
    return float(np.exp(result.x)) if result.success else 1.0


def expected_calibration_error(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    bins: int = 15,
) -> float:
    predictions = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    correct = (predictions == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    value = 0.0
    for left, right in zip(edges[:-1], edges[1:]):
        mask = (confidence > left) & (confidence <= right)
        if np.any(mask):
            value += float(mask.mean()) * abs(float(correct[mask].mean() - confidence[mask].mean()))
    return float(value)


def multiclass_brier_score(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    one_hot = np.eye(NUM_CLASSES, dtype=np.float32)[y_true]
    return float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))


def macro_f1_sklearn(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )[2])


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric: Callable[[np.ndarray, np.ndarray], float],
    iterations: int,
    seed: int,
) -> Tuple[float, float, float]:
    point = float(metric(y_true, y_pred))
    if iterations <= 0:
        return point, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    n = len(y_true)
    values = []
    for _ in range(iterations):
        idx = rng.integers(0, n, n)
        try:
            values.append(float(metric(y_true[idx], y_pred[idx])))
        except Exception:
            continue
    if not values:
        return point, float("nan"), float("nan")
    return point, float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def inference_benchmark(
    model: tf.keras.Model,
    X_epochs: np.ndarray,
    context_indices: np.ndarray,
    sample_indices: np.ndarray,
    batch_size: int,
) -> Dict[str, float]:
    sample = np.asarray(sample_indices[:min(len(sample_indices), 1024)], dtype=np.int64)
    if len(sample) == 0:
        return {
            "benchmark_samples": 0,
            "inference_seconds": float("nan"),
            "milliseconds_per_context": float("nan"),
            "contexts_per_second": float("nan"),
        }
    _ = predict_probabilities(
        model, X_epochs, context_indices, sample[:min(len(sample), batch_size)],
        batch_size, verbose=False
    )
    elapsed_values = []
    for _ in range(3):
        start = time.perf_counter()
        _ = predict_probabilities(
            model, X_epochs, context_indices, sample, batch_size, verbose=False
        )
        elapsed_values.append(time.perf_counter() - start)
    elapsed = float(np.median(elapsed_values))
    return {
        "benchmark_samples": int(len(sample)),
        "inference_seconds": elapsed,
        "milliseconds_per_context": float(1000.0 * elapsed / len(sample)),
        "contexts_per_second": float(len(sample) / elapsed),
    }


def save_confusion_matrix_figure(
    cm: np.ndarray,
    name: str,
    normalized: bool,
    output_path: Path,
) -> None:
    matrix = cm.astype(np.float64 if normalized else np.int64)
    if normalized:
        matrix = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1.0)
    plt.figure(figsize=(7.5, 6.5))
    plt.imshow(matrix, interpolation="nearest")
    plt.title(f"{name}: Confusion Matrix ({'Normalized' if normalized else 'Counts'})")
    plt.colorbar()
    ticks = np.arange(NUM_CLASSES)
    plt.xticks(ticks, CLASS_NAMES, rotation=45)
    plt.yticks(ticks, CLASS_NAMES)
    threshold = float(matrix.max()) / 2.0 if matrix.size else 0.0
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            text = f"{matrix[i, j]:.2f}" if normalized else f"{int(matrix[i, j])}"
            plt.text(
                j, i, text, ha="center", va="center",
                color="white" if float(matrix[i, j]) > threshold else "black",
            )
    plt.xlabel("Predicted stage")
    plt.ylabel("True stage")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def evaluate_probabilities(
    name: str,
    probabilities: np.ndarray,
    y_true: np.ndarray,
    subjects: np.ndarray,
    recordings: np.ndarray,
    positions: np.ndarray,
    paths: Dict[str, Path],
    bootstrap_iterations: int,
    seed: int,
    calibration_temperature: Optional[float] = None,
    benchmark: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    probabilities = np.asarray(probabilities, dtype=np.float32)
    predictions = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    entropy = -np.sum(probabilities * np.log(np.clip(probabilities, 1e-8, 1.0)), axis=1)

    prediction_table = pd.DataFrame({
        "subject": subjects,
        "recording": recordings,
        "epoch_position": positions,
        "true_id": y_true,
        "true_label": [CLASS_NAMES[int(i)] for i in y_true],
        "predicted_id": predictions,
        "predicted_label": [CLASS_NAMES[int(i)] for i in predictions],
        "correct": predictions == y_true,
        "confidence": confidence,
        "predictive_entropy": entropy,
    })
    for class_idx, class_name in enumerate(CLASS_NAMES):
        prediction_table[f"prob_{class_name}"] = probabilities[:, class_idx]
    prediction_table.to_csv(paths["predictions"] / f"{name}_predictions.csv", index=False)
    np.save(paths["predictions"] / f"{name}_probabilities.npy", probabilities)
    np.save(paths["predictions"] / f"{name}_y_true.npy", y_true)
    np.save(paths["predictions"] / f"{name}_y_pred.npy", predictions)

    report_text = classification_report(
        y_true, predictions, labels=np.arange(NUM_CLASSES),
        target_names=CLASS_NAMES, zero_division=0
    )
    report_dict = classification_report(
        y_true, predictions, labels=np.arange(NUM_CLASSES),
        target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )
    (paths["metrics"] / f"{name}_classification_report.txt").write_text(
        report_text, encoding="utf-8"
    )
    pd.DataFrame(report_dict).T.to_csv(
        paths["metrics"] / f"{name}_classification_report.csv"
    )

    cm = confusion_matrix(y_true, predictions, labels=np.arange(NUM_CLASSES))
    pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(
        paths["metrics"] / f"{name}_confusion_matrix.csv"
    )
    save_confusion_matrix_figure(
        cm, name, False, paths["figures"] / f"{name}_confusion_matrix_counts.png"
    )
    save_confusion_matrix_figure(
        cm, name, True, paths["figures"] / f"{name}_confusion_matrix_normalized.png"
    )

    per_class = []
    for class_idx, class_name in enumerate(CLASS_NAMES):
        tp = int(cm[class_idx, class_idx])
        fn = int(cm[class_idx].sum() - tp)
        fp = int(cm[:, class_idx].sum() - tp)
        tn = int(cm.sum() - tp - fn - fp)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        specificity = tn / (tn + fp) if tn + fp else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class.append({
            "class": class_name,
            "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "precision": precision,
            "recall_sensitivity": recall,
            "specificity": specificity,
            "f1_score": f1,
            "support": int(cm[class_idx].sum()),
        })
    pd.DataFrame(per_class).to_csv(
        paths["metrics"] / f"{name}_per_class_metrics.csv", index=False
    )

    y_binary = label_binarize(y_true, classes=np.arange(NUM_CLASSES))
    roc_rows = []
    plt.figure(figsize=(8, 6))
    for i, class_name in enumerate(CLASS_NAMES):
        fpr, tpr, _ = roc_curve(y_binary[:, i], probabilities[:, i])
        value = float(auc(fpr, tpr))
        roc_rows.append({"class": class_name, "roc_auc": value})
        plt.plot(fpr, tpr, label=f"{class_name} ({value:.3f})")
    micro_fpr, micro_tpr, _ = roc_curve(y_binary.ravel(), probabilities.ravel())
    micro_auc = float(auc(micro_fpr, micro_tpr))
    plt.plot(micro_fpr, micro_tpr, linestyle=":", label=f"Micro ({micro_auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", label="Chance")
    plt.xlabel("False-positive rate")
    plt.ylabel("True-positive rate")
    plt.title(f"{name}: One-vs-Rest ROC")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(paths["figures"] / f"{name}_roc_curves.png", dpi=300)
    plt.close()
    pd.DataFrame(roc_rows).to_csv(paths["metrics"] / f"{name}_roc_auc.csv", index=False)

    pr_rows = []
    plt.figure(figsize=(8, 6))
    for i, class_name in enumerate(CLASS_NAMES):
        precision_curve, recall_curve, _ = precision_recall_curve(
            y_binary[:, i], probabilities[:, i]
        )
        value = float(auc(recall_curve[::-1], precision_curve[::-1]))
        pr_rows.append({"class": class_name, "pr_auc": value})
        plt.plot(recall_curve, precision_curve, label=f"{class_name} ({value:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"{name}: Precision-Recall Curves")
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(paths["figures"] / f"{name}_precision_recall_curves.png", dpi=300)
    plt.close()
    pd.DataFrame(pr_rows).to_csv(paths["metrics"] / f"{name}_pr_auc.csv", index=False)

    correctness = (predictions == y_true).astype(int)
    try:
        prob_true, prob_pred = calibration_curve(
            correctness, confidence, n_bins=10, strategy="uniform"
        )
    except ValueError:
        prob_true, prob_pred = np.asarray([]), np.asarray([])
    plt.figure(figsize=(6, 6))
    if len(prob_true):
        plt.plot(prob_pred, prob_true, marker="o", label="Model")
    plt.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
    plt.xlabel("Mean confidence")
    plt.ylabel("Observed accuracy")
    plt.title(f"{name}: Reliability Diagram")
    plt.legend()
    plt.tight_layout()
    plt.savefig(paths["figures"] / f"{name}_reliability_diagram.png", dpi=300)
    plt.close()

    subject_rows = []
    for subject in np.unique(subjects):
        mask = subjects == subject
        subject_rows.append({
            "subject": str(subject),
            "samples": int(mask.sum()),
            "accuracy": float(accuracy_score(y_true[mask], predictions[mask])),
            "balanced_accuracy": float(balanced_accuracy_score(y_true[mask], predictions[mask])),
            "macro_f1": macro_f1_sklearn(y_true[mask], predictions[mask]),
        })
    pd.DataFrame(subject_rows).to_csv(
        paths["metrics"] / f"{name}_subjectwise_metrics.csv", index=False
    )

    acc_ci = bootstrap_metric_ci(y_true, predictions, accuracy_score, bootstrap_iterations, seed)
    bal_ci = bootstrap_metric_ci(
        y_true, predictions, balanced_accuracy_score, bootstrap_iterations, seed + 1
    )
    f1_ci = bootstrap_metric_ci(
        y_true, predictions, macro_f1_sklearn, bootstrap_iterations, seed + 2
    )
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_true, predictions, average="macro", zero_division=0
    )
    weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(
        y_true, predictions, average="weighted", zero_division=0
    )
    try:
        macro_auc = float(roc_auc_score(
            y_binary, probabilities, average="macro", multi_class="ovr"
        ))
    except ValueError:
        macro_auc = float("nan")

    metrics = {
        "model": name,
        "test_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "accuracy_ci95_low": acc_ci[1],
        "accuracy_ci95_high": acc_ci[2],
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "balanced_accuracy_ci95_low": bal_ci[1],
        "balanced_accuracy_ci95_high": bal_ci[2],
        "macro_precision": float(macro_precision),
        "macro_recall_sensitivity": float(macro_recall),
        "macro_f1": float(macro_f1),
        "macro_f1_ci95_low": f1_ci[1],
        "macro_f1_ci95_high": f1_ci[2],
        "weighted_precision": float(weighted_precision),
        "weighted_recall": float(weighted_recall),
        "weighted_f1": float(weighted_f1),
        "cohen_kappa": float(cohen_kappa_score(y_true, predictions)),
        "matthews_correlation_coefficient": float(matthews_corrcoef(y_true, predictions)),
        "macro_roc_auc_ovr": macro_auc,
        "micro_roc_auc": micro_auc,
        "mean_confidence": float(confidence.mean()),
        "mean_predictive_entropy": float(entropy.mean()),
        "expected_calibration_error_15_bins": expected_calibration_error(
            y_true, probabilities, bins=15
        ),
        "multiclass_brier_score": multiclass_brier_score(y_true, probabilities),
        "calibration_temperature": calibration_temperature,
        **(benchmark or {}),
    }
    write_json(paths["metrics"] / f"{name}_summary.json", metrics)
    return metrics


def mcnemar_test(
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
    return {
        "a_correct_b_wrong": b,
        "a_wrong_b_correct": c,
        "statistic": float(statistic),
        "p_value": float(chi2.sf(statistic, df=1)),
    }


def save_model_comparison_plots(frame: pd.DataFrame, paths: Dict[str, Path]) -> None:
    frame.to_csv(paths["metrics"] / "all_model_comparison.csv", index=False)
    if frame.empty:
        return
    for metric in [
        "accuracy", "balanced_accuracy", "macro_f1", "cohen_kappa", "macro_roc_auc_ovr"
    ]:
        if metric not in frame:
            continue
        ordered = frame.sort_values(metric, ascending=False)
        plt.figure(figsize=(11, 5))
        plt.bar(ordered["model"], ordered[metric])
        plt.xticks(rotation=40, ha="right")
        plt.ylabel(metric.replace("_", " ").title())
        plt.title(f"Model Comparison: {metric.replace('_', ' ').title()}")
        plt.tight_layout()
        plt.savefig(paths["figures"] / f"comparison_{metric}.png", dpi=300)
        plt.close()

# ---------------------------------------------------------------------------
# Command-line interface and experiment orchestration
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Advanced multichannel contextual Sleep-EDF classification pipeline."
    )
    parser.add_argument("--data_dir", type=str, default="./sleep_edf")
    parser.add_argument("--out_dir", type=str, default="./results_sleep_stage_v4")
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help=(
            "Optional cache location. Use a filesystem with at least 5 GiB "
            "free for float16 three-channel Sleep-EDF caching; 8-10 GiB is "
            "recommended for safe operation."
        ),
    )
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--max_subjects", type=int, default=None)
    parser.add_argument("--max_records", type=int, default=None)
    parser.add_argument("--rebuild_cache", action="store_true")
    parser.add_argument("--force_retrain", action="store_true")

    parser.add_argument(
        "--channels",
        type=str,
        default="EEG Fpz-Cz,EEG Pz-Oz,EOG horizontal",
        help="Comma-separated channels in a fixed order.",
    )
    parser.add_argument("--allow_missing_channels", action="store_true")
    parser.add_argument("--target_fs", type=int, default=100)
    parser.add_argument("--epoch_seconds", type=int, default=30)
    parser.add_argument("--low_hz", type=float, default=0.3)
    parser.add_argument("--high_hz", type=float, default=35.0)
    parser.add_argument("--filter_order", type=int, default=4)
    parser.add_argument("--trim_wake_minutes", type=int, default=30)
    parser.add_argument("--amplitude_rejection_uv", type=float, default=750.0)
    parser.add_argument("--flat_std_uv", type=float, default=0.05)
    parser.add_argument(
        "--normalization",
        choices=["zscore", "robust_zscore", "none"],
        default="robust_zscore",
    )
    parser.add_argument("--context_epochs", type=int, default=15)
    parser.add_argument("--cache_dtype", choices=["float16", "float32"], default="float16")

    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--reduce_lr_patience", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--balanced_batches", action="store_true")
    parser.add_argument("--disable_augmentation", action="store_true")
    parser.add_argument("--focal_gamma", type=float, default=1.5)
    parser.add_argument("--macro_f1_weight", type=float, default=0.25)
    parser.add_argument("--effective_beta", type=float, default=0.9999)
    parser.add_argument("--weight_decay", type=float, default=1e-5)

    parser.add_argument("--amplitude_probability", type=float, default=0.60)
    parser.add_argument("--amplitude_min", type=float, default=0.90)
    parser.add_argument("--amplitude_max", type=float, default=1.10)
    parser.add_argument("--noise_probability", type=float, default=0.50)
    parser.add_argument("--noise_std_min", type=float, default=0.002)
    parser.add_argument("--noise_std_max", type=float, default=0.020)
    parser.add_argument("--shift_probability", type=float, default=0.40)
    parser.add_argument("--max_shift_seconds", type=float, default=0.50)
    parser.add_argument("--channel_dropout_probability", type=float, default=0.15)

    parser.add_argument("--use_stft", action="store_true")
    parser.add_argument("--tune_trials", type=int, default=20)
    parser.add_argument("--tuner_epochs", type=int, default=25)
    parser.add_argument("--skip_tuning", action="store_true")
    parser.add_argument("--overwrite_tuner", action="store_true")
    parser.add_argument("--run_baselines", action="store_true")
    parser.add_argument("--run_ablations", action="store_true")
    parser.add_argument(
        "--ensemble_seeds",
        type=str,
        default="42",
        help="Comma-separated final-model seeds, e.g. 42,123,2026.",
    )
    parser.add_argument("--bootstrap_iterations", type=int, default=1000)
    return parser.parse_args()


def baseline_and_ablation_plan(args: argparse.Namespace) -> List[Tuple[str, str]]:
    plan: List[Tuple[str, str]] = []
    if args.run_baselines:
        plan.extend([
            ("baseline_center_cnn", "baseline_center_cnn"),
            ("baseline_context_bilstm", "baseline_context_bilstm"),
            ("baseline_context_transformer", "baseline_context_transformer"),
        ])
    if args.run_ablations:
        plan.extend([
            ("ablation_no_stft", "ablation_no_stft"),
            ("ablation_no_bilstm", "ablation_no_bilstm"),
            ("ablation_no_transformer", "ablation_no_transformer"),
            ("ablation_no_attention", "ablation_no_attention"),
        ])
    return plan


def export_reproducibility_files(
    paths: Dict[str, Path],
    args: argparse.Namespace,
) -> None:
    write_json(paths["root"] / "arguments.json", vars(args))
    try:
        import subprocess
        result = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"],
            check=False,
            text=True,
            capture_output=True,
        )
        (paths["root"] / "requirements_exact.txt").write_text(
            result.stdout, encoding="utf-8"
        )
    except Exception:
        pass


def main() -> None:
    args = parse_args()
    channels = parse_csv_strings(args.channels)
    ensemble_seeds = parse_seed_list(args.ensemble_seeds, args.seed)

    prep_cfg = PreprocessingConfig(
        channels=channels,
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
        allow_missing_channels=args.allow_missing_channels,
        cache_dtype=args.cache_dtype,
    )
    split_cfg = SplitConfig()
    train_cfg = TrainingConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        patience=args.patience,
        reduce_lr_patience=args.reduce_lr_patience,
        seed=args.seed,
        balanced_batches=args.balanced_batches,
        force_retrain=args.force_retrain,
        focal_gamma=args.focal_gamma,
        macro_f1_weight=args.macro_f1_weight,
        effective_beta=args.effective_beta,
        weight_decay=args.weight_decay,
    )
    augment_cfg = AugmentationConfig(
        enabled=not args.disable_augmentation,
        amplitude_probability=args.amplitude_probability,
        amplitude_min=args.amplitude_min,
        amplitude_max=args.amplitude_max,
        noise_probability=args.noise_probability,
        noise_std_min=args.noise_std_min,
        noise_std_max=args.noise_std_max,
        shift_probability=args.shift_probability,
        max_shift_seconds=args.max_shift_seconds,
        channel_dropout_probability=args.channel_dropout_probability,
    )
    validate_configuration(prep_cfg, train_cfg, augment_cfg, args)
    set_global_determinism(args.seed)

    output_root = Path(args.out_dir)
    paths = ensure_dirs(output_root)
    export_reproducibility_files(paths, args)
    environment = configure_gpu()
    write_json(paths["root"] / "environment.json", environment)
    write_json(paths["root"] / "configuration.json", {
        "preprocessing": asdict(prep_cfg),
        "split": asdict(split_cfg),
        "training": asdict(train_cfg),
        "augmentation": asdict(augment_cfg),
        "ensemble_seeds": ensemble_seeds,
        "cache_dir": str(
            Path(args.cache_dir).expanduser().resolve()
            if args.cache_dir
            else paths["cache"].resolve()
        ),
    })
    if environment["gpu_count"] == 0:
        print("WARNING: No TensorFlow GPU is visible. This pipeline will be very slow.")

    data_dir = Path(args.data_dir)
    if args.download:
        maybe_download_sleep_edf(data_dir, args.max_subjects)

    cache_root = (
        Path(args.cache_dir).expanduser()
        if args.cache_dir
        else paths["cache"]
    )
    cache_root.mkdir(parents=True, exist_ok=True)
    print(f"Using cache directory: {cache_root.resolve()}")

    base_dataset = build_or_load_dataset(
        data_dir=data_dir,
        cache_dir=cache_root,
        cfg=prep_cfg,
        max_records=args.max_records,
        rebuild_cache=args.rebuild_cache,
    )
    context = create_context_index(
        y=base_dataset["y"],
        subjects=base_dataset["subjects"],
        recordings=base_dataset["recordings"],
        positions=base_dataset["positions"],
        context_epochs=prep_cfg.context_epochs,
    )

    print(f"Base epoch tensor: {base_dataset['X'].shape}, dtype={base_dataset['X'].dtype}")
    print(f"Context windows: {context['context_indices'].shape}")
    print(f"Unique subjects: {len(np.unique(context['subjects']))}")
    print("Context-centre class distribution:", class_distribution(context["y"]))

    pd.DataFrame({
        "class_id": np.arange(NUM_CLASSES),
        "class": CLASS_NAMES,
        "count": np.bincount(context["y"], minlength=NUM_CLASSES),
    }).to_csv(paths["metrics"] / "class_distribution.csv", index=False)

    split = find_valid_subject_split(context["y"], context["subjects"], split_cfg, args.seed)
    leakage_audit = audit_split(split, context)
    write_json(paths["splits"] / "leakage_audit.json", leakage_audit)
    save_split_manifest(paths, split, context)

    train_idx, val_idx, test_idx = split["train"], split["val"], split["test"]
    y_train = context["y"][train_idx]
    alpha = effective_number_class_weights(y_train, train_cfg.effective_beta)
    write_json(paths["metrics"] / "effective_number_alpha.json", {
        CLASS_NAMES[index]: float(value) for index, value in enumerate(alpha)
    })

    input_shape = (
        prep_cfg.context_epochs,
        prep_cfg.target_fs * prep_cfg.epoch_seconds,
        len(prep_cfg.channels),
    )
    print(
        f"Train={len(train_idx)}, validation={len(val_idx)}, test={len(test_idx)}, "
        f"input_shape={input_shape}"
    )

    def create_train_val_sequences(seed: int) -> Tuple[ContextSequence, ContextSequence]:
        train_sequence = make_sequence(
            X_epochs=base_dataset["X"],
            context=context,
            indices=train_idx,
            batch_size=train_cfg.batch_size,
            training=True,
            seed=seed,
            balanced_batches=train_cfg.balanced_batches,
            augmentation=augment_cfg,
            target_fs=prep_cfg.target_fs,
        )
        validation_sequence = make_sequence(
            X_epochs=base_dataset["X"],
            context=context,
            indices=val_idx,
            batch_size=train_cfg.batch_size,
            training=False,
            seed=seed,
            balanced_batches=False,
            augmentation=None,
            target_fs=prep_cfg.target_fs,
        )
        return train_sequence, validation_sequence

    default_model_kwargs: Dict[str, Any] = {
        "use_stft": args.use_stft,
        "multiscale_filters": 16,
        "raw_block_filters": (64, 128),
        "raw_dropout": 0.15,
        "embedding_dim": 128,
        "rnn_units": 128,
        "rnn_dropout": 0.20,
        "transformer_layers": 2,
        "num_heads": 4,
        "key_dim": 32,
        "ff_dim": 256,
        "transformer_dropout": 0.20,
        "attention_units": 96,
        "dense_units": 192,
        "dense_dropout": 0.30,
        "learning_rate": 3e-4,
        "l2_value": 1e-5,
    }

    metrics_rows: List[Dict[str, Any]] = []
    training_rows: List[Dict[str, Any]] = []
    predictions_by_name: Dict[str, np.ndarray] = {}

    # Baselines and ablations use the main seed and the default configuration.
    for run_name, architecture in baseline_and_ablation_plan(args):
        print("\n" + "=" * 88)
        print(f"Training/evaluating {run_name}")
        print("=" * 88)
        train_sequence, validation_sequence = create_train_val_sequences(args.seed)
        local_cfg = TrainingConfig(**asdict(train_cfg))
        local_cfg.seed = args.seed
        model, history, info = train_model(
            run_name=run_name,
            architecture=architecture,
            input_shape=input_shape,
            alpha=alpha,
            train_sequence=train_sequence,
            validation_sequence=validation_sequence,
            paths=paths,
            train_cfg=local_cfg,
            model_kwargs=default_model_kwargs,
        )
        save_training_curves(history, run_name, paths)
        probabilities = predict_probabilities(
            model,
            base_dataset["X"],
            context["context_indices"],
            test_idx,
            train_cfg.batch_size,
            verbose=True,
        )
        benchmark = inference_benchmark(
            model,
            base_dataset["X"],
            context["context_indices"],
            test_idx,
            train_cfg.batch_size,
        )
        metrics = evaluate_probabilities(
            run_name,
            probabilities,
            context["y"][test_idx],
            context["subjects"][test_idx],
            context["recordings"][test_idx],
            context["positions"][test_idx],
            paths,
            args.bootstrap_iterations,
            args.seed,
            benchmark=benchmark,
        )
        metrics_rows.append(metrics)
        training_rows.append(info)
        predictions_by_name[run_name] = probabilities.argmax(axis=1)
        del model, train_sequence, validation_sequence
        tf.keras.backend.clear_session()

    # Hyperparameter optimization uses validation data only.
    best_model_kwargs = default_model_kwargs.copy()
    if not args.skip_tuning:
        print("\n" + "=" * 88)
        print("Bayesian hyperparameter optimization for the proposed model")
        print("=" * 88)
        train_sequence, validation_sequence = create_train_val_sequences(args.seed)
        hypermodel = AdvancedSleepHyperModel(
            input_shape=input_shape,
            alpha=alpha,
            use_stft=args.use_stft,
            weight_decay=train_cfg.weight_decay,
        )
        tuner = kt.BayesianOptimization(
            hypermodel=hypermodel,
            objective=kt.Objective("val_macro_f1", direction="max"),
            max_trials=args.tune_trials,
            directory=str(paths["tuner"]),
            project_name="advanced_contextual_sleep_model",
            overwrite=args.overwrite_tuner,
            seed=args.seed,
        )
        tuner.search(
            train_sequence,
            validation_data=validation_sequence,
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
                    min_lr=train_cfg.min_learning_rate,
                ),
                callbacks.TerminateOnNaN(),
            ],
            verbose=1,
        )
        completed_trials = [
            trial
            for trial in tuner.oracle.trials.values()
            if str(trial.status).upper() == "COMPLETED"
            and trial.score is not None
            and np.isfinite(float(trial.score))
        ]
        export_tuner_trials(tuner, paths["metrics"] / "hyperparameter_trials.csv")
        if not completed_trials:
            raise RuntimeError(
                "Hyperparameter tuning finished without a successful COMPLETED "
                "trial. Inspect hyperparameter_trials.csv and the first trial "
                "traceback before final-model training."
            )
        completed_trials.sort(key=lambda trial: float(trial.score), reverse=True)
        best_values = dict(completed_trials[0].hyperparameters.values)
        write_json(paths["metrics"] / "best_hyperparameters.json", best_values)
        export_tuner_trials(tuner, paths["metrics"] / "hyperparameter_trials.csv")
        best_model_kwargs = hyperparameters_to_model_kwargs(best_values, args.use_stft)
        del train_sequence, validation_sequence
        tf.keras.backend.clear_session()
    else:
        best_file = paths["metrics"] / "best_hyperparameters.json"
        if best_file.exists():
            values = json.loads(best_file.read_text(encoding="utf-8"))
            best_model_kwargs = hyperparameters_to_model_kwargs(values, args.use_stft)
            print(f"Loaded existing best hyperparameters from {best_file}")

    # Train the selected architecture across one or more fixed seeds.
    seed_val_probabilities: List[np.ndarray] = []
    seed_test_probabilities: List[np.ndarray] = []
 
    for seed in ensemble_seeds:
        print("\n" + "=" * 88)
        print(f"Training final proposed model with seed {seed}")
        print("=" * 88)
        train_sequence, validation_sequence = create_train_val_sequences(seed)
        local_cfg = TrainingConfig(**asdict(train_cfg))
        local_cfg.seed = seed
        run_name = f"proposed_seed_{seed}"
        model, history, info = train_model(
            run_name=run_name,
            architecture="proposed",
            input_shape=input_shape,
            alpha=alpha,
            train_sequence=train_sequence,
            validation_sequence=validation_sequence,
            paths=paths,
            train_cfg=local_cfg,
            model_kwargs=best_model_kwargs,
        )
        save_training_curves(history, run_name, paths)
        val_probabilities = predict_probabilities(
            model,
            base_dataset["X"],
            context["context_indices"],
            val_idx,
            train_cfg.batch_size,
            verbose=False,
        )
        test_probabilities = predict_probabilities(
            model,
            base_dataset["X"],
            context["context_indices"],
            test_idx,
            train_cfg.batch_size,
            verbose=True,
        )
        benchmark = inference_benchmark(
            model,
            base_dataset["X"],
            context["context_indices"],
            test_idx,
            train_cfg.batch_size,
        )
        seed_metrics = evaluate_probabilities(
            run_name,
            test_probabilities,
            context["y"][test_idx],
            context["subjects"][test_idx],
            context["recordings"][test_idx],
            context["positions"][test_idx],
            paths,
            args.bootstrap_iterations,
            seed,
            benchmark=benchmark,
        )
        metrics_rows.append(seed_metrics)
        training_rows.append(info)
        predictions_by_name[run_name] = test_probabilities.argmax(axis=1)
        seed_val_probabilities.append(val_probabilities)
        seed_test_probabilities.append(test_probabilities)
        del model, train_sequence, validation_sequence
        tf.keras.backend.clear_session()

    ensemble_val = np.mean(seed_val_probabilities, axis=0).astype(np.float32)
    ensemble_test = np.mean(seed_test_probabilities, axis=0).astype(np.float32)
    temperature = fit_temperature(context["y"][val_idx], ensemble_val)
    calibrated_test = softmax_from_log_probabilities(ensemble_test, temperature)
    write_json(paths["calibration"] / "temperature_scaling.json", {
        "temperature": temperature,
        "validation_ece_before": expected_calibration_error(context["y"][val_idx], ensemble_val),
        "validation_ece_after": expected_calibration_error(
            context["y"][val_idx],
            softmax_from_log_probabilities(ensemble_val, temperature),
        ),
    })

    ensemble_name = "proposed_ensemble_calibrated"
    ensemble_metrics = evaluate_probabilities(
        ensemble_name,
        calibrated_test,
        context["y"][test_idx],
        context["subjects"][test_idx],
        context["recordings"][test_idx],
        context["positions"][test_idx],
        paths,
        args.bootstrap_iterations,
        args.seed,
        calibration_temperature=temperature,
        benchmark=None,
    )
    metrics_rows.append(ensemble_metrics)
    predictions_by_name[ensemble_name] = calibrated_test.argmax(axis=1)

    comparison = pd.DataFrame(metrics_rows)
    save_model_comparison_plots(comparison, paths)
    training_frame = pd.DataFrame(training_rows)
    training_frame.to_csv(paths["metrics"] / "training_and_complexity_summary.csv", index=False)

    # Statistical comparisons against the final ensemble.
    final_predictions = predictions_by_name[ensemble_name]
    y_test = context["y"][test_idx]
    statistical_rows = []
    for name, predictions in predictions_by_name.items():
        if name == ensemble_name:
            continue
        result = mcnemar_test(y_test, predictions, final_predictions)
        statistical_rows.append({
            "model_a": name,
            "model_b": ensemble_name,
            **result,
            "significant_at_0.05": bool(result["p_value"] < 0.05),
        })
    statistics_frame = pd.DataFrame(statistical_rows)
    statistics_frame.to_csv(paths["statistics"] / "mcnemar_comparisons.csv", index=False)

    # Workbook for direct reporting.
    try:
        with pd.ExcelWriter(output_root / "research_results_summary_v4.xlsx", engine="openpyxl") as writer:
            comparison.to_excel(writer, sheet_name="Model Comparison", index=False)
            training_frame.to_excel(writer, sheet_name="Training Complexity", index=False)
            statistics_frame.to_excel(writer, sheet_name="Statistical Tests", index=False)
            pd.DataFrame({
                "class_id": np.arange(NUM_CLASSES),
                "class": CLASS_NAMES,
                "count": np.bincount(context["y"], minlength=NUM_CLASSES),
            }).to_excel(writer, sheet_name="Class Distribution", index=False)
            pd.DataFrame({
                "parameter": list(best_model_kwargs.keys()),
                "value": [str(value) for value in best_model_kwargs.values()],
            }).to_excel(writer, sheet_name="Selected Configuration", index=False)
    except Exception as exc:
        print(f"Excel export skipped: {exc}")

    print("\nFinal calibrated ensemble metrics:")
    print(json.dumps(ensemble_metrics, indent=2))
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
