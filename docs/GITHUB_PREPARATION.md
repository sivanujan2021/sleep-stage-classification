# GitHub publication review

Prepared 2026-11-01. Publication is pending owner approval.

## Proposed repository

- Owner: `sivanujan2021` (authenticated using the existing GitHub CLI keyring login).
- Name: `sleep-stage-classification`.
- Visibility: **private**.
- Description: Subject-independent Sleep-EDF classification using multichannel EEG/EOG, CNNs, BiLSTM, Transformers, and reproducible evaluation.
- Repository root: the contents of `Sleep_Stage_Project/` only.

An authenticated repository lookup did not resolve `sivanujan2021/sleep-stage-classification`; creation is still pending approval.

## Preservation and history

The enclosing workspace is already a Git repository with origin `https://github.com/sivanujan2021/af-pathotargetiq.git`, branch `main`, and one existing commit: `2b112df` (AF-PathoTargetIQ initial release). Its history and remote must remain intact. There is no separate sleep-project Git repository or sleep-file history in that repository.

The parent working tree already reports modified root documentation and removed/moved protein files. These changes predate this preparation and must not be staged as part of the sleep release. The parent `.gitignore` excludes the sleep directory; it was left unchanged.

After approval, create an independent Git repository in a separate source-only publishing directory, copy only manifest-listed files, verify hashes, and push a new branch normally to the approved private GitHub repository. This avoids importing unrelated protein history or altering the original folder layout. Do not force-push. Recheck repository existence and the proposed manifest before publishing.

## Proposed changes

Only four new files are introduced in the original sleep folder:

- `README.md`: project overview, source versions, architecture, dependencies, setup, execution, outputs, methodological limits, and references.
- `.gitignore`: explicit source/documentation allowlist; all other files are ignored by default.
- `docs/GITHUB_PREPARATION.md`: this review and publication plan.
- `docs/upload-manifest.csv`: exact proposed upload paths, byte sizes, and SHA-256 digests. Its own entry uses `SELF` for size/hash to avoid a circular digest.

All pre-existing source, dependency specifications, shell launchers, research artifacts, and original documentation remain unchanged. No license was assigned without an owner decision.

## Data and size review

The original sleep folder contains 974 files totaling 13,447,318,614 bytes (about 13.45 GB). The proposed release contains source and documentation only. Exclusions include all 306 EDF files, results directories, predictions, subject-level manifests, figures, models, TensorBoard/tuner state, cached arrays, archives, logs, and the presentation. Unpublished results and data remain local even when below size limits.

Ten existing files are at least 50 MiB; seven exceed 100 MiB: the training log, three result ZIP archives, the V3 cache NPZ, and two V4 cached `X.npy` arrays. The largest archive is 2,307,797,023 bytes. None is allowlisted. No proposed upload approaches these limits; Git LFS is unnecessary for this source release.

## Credential and history review

- Scanned all 340 existing text files (`.py`, `.sh`, `.md`, `.txt`, `.json`, `.csv`, `.log`) in the sleep tree, including local results metadata and logs.
- Scanned all 19 blob objects in the enclosing Git object store, including unreachable blobs, using `git cat-file --batch-all-objects`; checked history object sizes and paths as well.
- Looked for private-key headers, common GitHub/AWS/Google token formats, bearer tokens, quoted password/key/token assignments, and credential-bearing HTTP URLs. No matches were found in those scans.
- Binary datasets, model files, presentation contents, and archive payloads are excluded rather than cleared for release. Pattern matching cannot guarantee absence of every kind of secret or private information. The explicit upload allowlist is the publication boundary.
- GitHub CLI authentication was successfully verified with network access for `sivanujan2021`. The initial restricted-network check failed; it did not establish an invalid token. No credentials were written to project files.

## Validation and remaining action

Git ignore behavior and upload enumeration are checked using an isolated temporary Git directory, leaving the parent repository untouched. `docs/upload-manifest.csv` provides hashes for reviewing the exact proposed source snapshot. Python training, dependency installation, and numerical results were not rerun. This machine does not have an identified suitable modern Python runtime on PATH; the located Python 3.7 installation is unsuitable for the documented dependency stack.

Before publication: obtain approval for private repository creation and the manifest, revalidate the upload contents and authentication, create the source-only repository, commit only approved files, push normally, and verify remote visibility and commit identity. No GitHub repository has been created, and no commit or push has been performed during preparation.
