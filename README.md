# Sleep Stage Classification

Research pipelines for subject-independent, five-class sleep stage classification on Sleep-EDF recordings. The project compares neural baselines with contextual models using EEG and EOG signals, and exports evaluation and reproducibility artifacts.

## Objectives and features

- Classify 30-second epochs as Wake, N1, N2, N3, or REM; merge the original stages 3 and 4 into N3.
- Compare Robust V3 baselines and an Advanced V4 multichannel contextual architecture.
- Process EDF recordings and expert hypnograms with MNE, filtering, resampling, normalization, and signal quality checks.
- Build recording-contiguous context windows and separate train, validation, and test subjects, with overlap audits.
- Support Bayesian hyperparameter search, class balancing, augmentation, ablations, checkpoint reuse, and optional multi-seed probability ensembling.
- Export class-wise metrics, confusion matrices, ROC/PR curves, calibration analysis, bootstrap intervals, and statistical comparisons.

## Implementations

| File | Purpose |
| --- | --- |
| `sleep_stage_research_pipeline_ADVANCED_V4_2.py` | Advanced implementation; internally identifies as version `4.0.2-advanced-context-multichannel-atomic-cache`. Recommended entry point for new runs. |
| `sleep_stage_research_pipeline_ADVANCED_V4.py` | Alternate filename used by the existing V4 shell launcher; currently byte-identical to `ADVANCED_V4_2.py`. |
| `sleep_stage_research_pipeline_ROBUST_V3.py` | Earlier robust pipeline with baseline comparisons and interruption recovery. |
| `download_sleep_edf_retry.py` | Retrying MNE downloader for the Sleep-EDF age/cassette cohort; expects 153 recording pairs. |
| `run_sleep_stage_ADVANCED_V4.sh`, `run_sleep_full_gpu.sh` | Historical Linux launchers with an environment path specific to the original machine. |
| `fix_tensorflow_gpu.sh` | Optional Linux environment repair helper; changes library links and virtual-environment activation. Read before running. |

The source package directory is retained as supplied; its V3 script matches the root V3 script. Both Advanced filenames currently have the same SHA-256 digest and identify as version 4.0.2. The historical V3 README describes an earlier recovery run; its example paths are not the current data layout.

## Technologies

Python and Bash; TensorFlow/Keras, Keras Tuner, MNE, NumPy, pandas, SciPy, scikit-learn, Matplotlib, TensorBoard, and openpyxl. There is no web service or graphical application.

## Folder structure

```text
.
├── README.md
├── .gitignore
├── requirements_sleep_stage_ADVANCED_V4.txt
├── requirements_sleep_stage_ROBUST_V3.txt
├── sleep_stage_research_pipeline_ADVANCED_V4_2.py
├── sleep_stage_research_pipeline_ADVANCED_V4.py
├── sleep_stage_research_pipeline_ROBUST_V3.py
├── download_sleep_edf_retry.py
├── run_sleep_stage_ADVANCED_V4.sh
├── run_sleep_full_gpu.sh
├── fix_tensorflow_gpu.sh
├── README_sleep_stage_ROBUST_V3.md
├── sleep_stage_research_pipeline_ROBUST_V3_PACKAGE/
└── docs/
    ├── GITHUB_PREPARATION.md
    └── upload-manifest.csv
```

Local-only folders include `dataset/`, `sleep_stage_cache_v4/`, and `results*/`. Recordings, predictions, subject manifests, weights, logs, presentations, and result archives are excluded from the proposed repository.

## Installation

Run commands from this project directory. Use a fresh environment; dependency files contain version ranges and are not complete environment locks. Python 3.11 is a suggested starting point, subject to the selected TensorFlow wheel's requirements. Installation and training have not been validated on the publication-preparation machine.

For Advanced V4 on Linux or Windows WSL2 with a compatible NVIDIA driver:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements_sleep_stage_ADVANCED_V4.txt
python -c "import tensorflow as tf; print(tf.__version__); print(tf.config.list_physical_devices('GPU'))"
```

The Advanced dependency file pins `tensorflow[and-cuda]==2.21.0`; preserve that experiment requirement when reproducing this version. Consult the [official TensorFlow installation guide](https://www.tensorflow.org/install/pip) for platform and driver requirements. Modern TensorFlow NVIDIA GPU execution on Windows uses WSL2.

For the earlier Robust V3 pipeline, install `requirements_sleep_stage_ROBUST_V3.txt` in a separate environment. In Windows PowerShell, create an environment with `py -3.11 -m venv .venv` and activate it with `.\.venv\Scripts\Activate.ps1`. Native Windows CPU execution may be slow; the Advanced CUDA dependency file targets Linux/WSL2.

## Data setup

Obtain data from [Sleep-EDF Expanded on PhysioNet](https://physionet.org/content/sleep-edfx/1.0.0/) under its applicable terms and citation requirements. Download locally rather than committing recordings:

```bash
python download_sleep_edf_retry.py
```

The helper writes beneath `dataset/` and can perform a substantial download with repeated retries. Alternatively, supply an existing directory containing paired `*PSG.edf` and `*Hypnogram.edf` files; the pipeline searches recursively. The default Advanced channels are `EEG Fpz-Cz`, `EEG Pz-Oz`, and `EOG horizontal`.

## Running

Inspect available arguments:

```bash
python sleep_stage_research_pipeline_ADVANCED_V4_2.py --help
```

Start with a short development run using a new output directory:

```bash
python sleep_stage_research_pipeline_ADVANCED_V4_2.py --data_dir ./dataset --out_dir ./results_development --max_subjects 10 --epochs 1 --skip_tuning --batch_size 8 --context_epochs 3 --use_stft --bootstrap_iterations 0
```

This checks execution, not scientific performance. At least five subjects are required, and the selected subset must admit all five classes in each split; increase the subset if splitting fails. Context construction and preprocessing can still require substantial memory and time.

Example larger experiment, adapted from the supplied V4 launcher:

```bash
python sleep_stage_research_pipeline_ADVANCED_V4_2.py --data_dir ./dataset --out_dir ./results_advanced_v4_2 --channels "EEG Fpz-Cz,EEG Pz-Oz,EOG horizontal" --context_epochs 15 --normalization robust_zscore --cache_dtype float16 --use_stft --epochs 50 --tuner_epochs 20 --tune_trials 15 --batch_size 16 --patience 10 --balanced_batches --run_baselines --run_ablations --ensemble_seeds "42" --bootstrap_iterations 500
```

One seed does not provide multi-seed variability. Use multiple comma-separated seeds for that analysis. The existing shell launcher runs `ADVANCED_V4.py`, currently identical to `ADVANCED_V4_2.py`; the direct command above makes the selected filename explicit. Historical launchers require their hard-coded Linux virtual-environment paths to match your machine.

Use a distinct output directory for changed experiments. Compatible caches and checkpoints may be reused; `--force_retrain`, `--rebuild_cache`, and `--overwrite_tuner` explicitly request regeneration and should be used deliberately. See the V3 README for recovery behavior specific to V3.

## Architecture and methodology

```text
EDF signals + hypnograms
  → channel selection, filtering, resampling, quality checks, labeled epochs
  → contiguous context windows and subject-disjoint partitioning
  → per-epoch raw multiscale 1-D CNN + optional log-STFT 2-D CNN
  → inter-epoch BiLSTM + Transformer + attention pooling
  → five-class probabilities
  → optional seed ensemble + validation temperature scaling
  → evaluation and reproducibility exports
```

Advanced V4 combines class-balanced focal loss with a soft macro-F1 term. Tuning uses validation macro-F1. Split selection searches subject-disjoint candidates for class coverage and distribution balance, including held-out label distributions; describe this procedure accurately when reporting results. Overlap audits do not establish every form of independence or remove all possible selection bias.

The supplied bootstrap implementation resamples epochs, rather than subjects. Adjacent epochs and overlapping context windows are correlated; those intervals should not be interpreted as subject-level uncertainty. Statistical comparisons likewise require care about dependent observations. These implementation characteristics are documented without changing the algorithms.

## Expected outputs and results

Advanced runs write model checkpoints, training histories, `metrics/all_model_comparison.csv`, per-class reports, confusion matrices, ROC/PR and reliability figures, predictions, calibration parameters, split manifests and leakage audits, statistical comparisons, and `research_results_summary_v4.xlsx`, plus arguments, configuration, and environment information. Exact files depend on enabled options and successful completion.

No accuracy or performance guarantee is made. Existing experimental results and unpublished research artifacts remain local and are not included in this source release. Training was not rerun for repository preparation. Retain the seed, split, configuration, software versions, and data provenance when comparing experiments.

## References and reuse

- [Sleep-EDF Expanded](https://physionet.org/content/sleep-edfx/1.0.0/): dataset description, terms, and required citations.
- Kemp et al. (2000), *Analysis of a sleep-dependent neuronal feedback loop: the slow-wave microcontinuity of the EEG*. [DOI: 10.1109/10.867928](https://doi.org/10.1109/10.867928).
- [MNE sleep-staging tutorial](https://mne.tools/stable/auto_tutorials/clinical/60_sleep.html) and [TensorFlow installation documentation](https://www.tensorflow.org/install/pip).

No software license has been selected for this repository. Dataset terms are separate from software permissions; obtain the owner's permission before redistribution or reuse beyond applicable rights.
