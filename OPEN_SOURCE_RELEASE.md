# Wangcai Translator Release Guide

This project should be published as **source-available for non-commercial use**,
not as OSI-style open source. In public wording, use:

> Wangcai Translator is released for non-commercial education, research,
> teaching, and personal learning.

Avoid saying "MIT open source" or "Apache open source" for the Wangcai project
itself, because the project license intentionally forbids commercial use.

## Recommended Publishing Layout

### GitHub

Use GitHub for:

- source code that can be public;
- README, architecture docs, install docs, license and notices;
- issue tracking;
- release notes;
- small scripts and checksums.

Do not push large model files to normal Git history. Use GitHub Releases only
for small metadata, or point users to Hugging Face for model/download assets.

### Hugging Face

Use Hugging Face for:

- large Windows install zip/7z packages;
- model/download mirrors if licenses allow redistribution;
- demo videos and screenshots;
- model card style documentation.

Suggested repository type: Dataset or Space assets repo, not a model repo unless
you are publishing your own model weights.

## Required Release Files

- `README.md`
- `LICENSE`
- `THIRD_PARTY_NOTICES.md`
- `MODEL_LICENSES.md`
- `INSTALL.md` or `README_安装说明.txt`
- Checksums for large archives
- Clear non-commercial usage statement

## Package Policy

The public trial package may include protected `.pyd` modules for the ASR and
phonetic IME path. The corresponding research/source package can be published
separately if desired, but do not mix private dictionaries, unpublished training
corpora, or personally collected audio data into the public package.

Keep training/test corpora out of the installer unless every dataset's license
allows redistribution.
