#!/usr/bin/env python3
"""Download the complete Sleep-EDF cassette cohort with automatic retries."""

from pathlib import Path
import time

from mne.datasets.sleep_physionet.age import fetch_data


DATA_DIR = Path(__file__).resolve().parent / "dataset"

SUBJECTS = list(range(83))
RECORDINGS = [1, 2]

MAX_ATTEMPTS_PER_SUBJECT = 20
INITIAL_RETRY_DELAY_SECONDS = 20
MAX_RETRY_DELAY_SECONDS = 300

# The Sleep-EDF age/cassette subset contains 153 available recordings.
EXPECTED_PAIRS = 153


def dataset_counts() -> tuple[int, int, int]:
    """Return PSG count, hypnogram count and valid pair count."""
    psg_files = sorted(DATA_DIR.rglob("*PSG.edf"))
    hyp_files = sorted(DATA_DIR.rglob("*Hypnogram.edf"))

    hypnogram_keys = {path.name[:6] for path in hyp_files}
    pair_count = sum(
        1 for psg_path in psg_files
        if psg_path.name[:6] in hypnogram_keys
    )

    return len(psg_files), len(hyp_files), pair_count


def download_subject(subject: int) -> bool:
    """Download both available recordings for one subject."""
    for attempt in range(1, MAX_ATTEMPTS_PER_SUBJECT + 1):
        try:
            print(
                f"\nSubject {subject:02d}: "
                f"attempt {attempt}/{MAX_ATTEMPTS_PER_SUBJECT}",
                flush=True,
            )

            fetch_data(
                subjects=[subject],
                recording=RECORDINGS,
                path=str(DATA_DIR),
                on_missing="ignore",
            )

            psg_count, hyp_count, pair_count = dataset_counts()

            print(
                f"Subject {subject:02d} completed. "
                f"Current totals: PSG={psg_count}, "
                f"Hypnograms={hyp_count}, pairs={pair_count}",
                flush=True,
            )
            return True

        except KeyboardInterrupt:
            raise

        except Exception as exc:
            print(
                f"Subject {subject:02d} failed on attempt {attempt}: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )

            if attempt == MAX_ATTEMPTS_PER_SUBJECT:
                return False

            delay = min(
                INITIAL_RETRY_DELAY_SECONDS * (2 ** (attempt - 1)),
                MAX_RETRY_DELAY_SECONDS,
            )

            print(
                f"Retrying subject {subject:02d} after "
                f"{delay} seconds...",
                flush=True,
            )
            time.sleep(delay)

    return False


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    initial_psg, initial_hyp, initial_pairs = dataset_counts()

    print("=" * 72)
    print("Sleep-EDF complete-cohort downloader")
    print("Dataset directory:", DATA_DIR)
    print(
        "Existing files:",
        f"PSG={initial_psg},",
        f"Hypnograms={initial_hyp},",
        f"pairs={initial_pairs}",
    )
    print("=" * 72)

    failed_subjects: list[int] = []

    for position, subject in enumerate(SUBJECTS, start=1):
        print(
            f"\n{'=' * 72}\n"
            f"Processing subject {subject:02d} "
            f"({position}/{len(SUBJECTS)})\n"
            f"{'=' * 72}",
            flush=True,
        )

        if not download_subject(subject):
            failed_subjects.append(subject)

    psg_count, hyp_count, pair_count = dataset_counts()

    print("\n" + "=" * 72)
    print("Final download summary")
    print("=" * 72)
    print("PSG files:", psg_count)
    print("Hypnogram files:", hyp_count)
    print("Valid PSG/Hypnogram pairs:", pair_count)
    print("Failed subject IDs:", failed_subjects)

    if failed_subjects:
        raise RuntimeError(
            "The following subjects could not be completed after all "
            f"retry attempts: {failed_subjects}. Run this script again."
        )

    if pair_count < EXPECTED_PAIRS:
        raise RuntimeError(
            f"Only {pair_count} valid recording pairs were found; "
            f"expected {EXPECTED_PAIRS}. Run this downloader again."
        )

    if pair_count > EXPECTED_PAIRS:
        print(
            f"Warning: found {pair_count} pairs, which is greater than "
            f"the expected {EXPECTED_PAIRS}. Check for duplicate files."
        )

    print("\nComplete Sleep-EDF dataset is ready.")
    print("Training may now start.")


if __name__ == "__main__":
    main()
