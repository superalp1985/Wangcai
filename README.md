# Wangcai Translator

王大粘 [https://github.com/superalp1985/](https://github.com/superalp1985/)

Wangcai Translator is a local, offline meeting translation desktop app for non-commercial education, teaching, research, and personal use.

## What it does

- Offline Chinese-English meeting speech recognition
- Offline translation with local GGUF models
- Session recording and export
- Bilingual summary export
- Phonetic IME based correction pipeline

## License

This project is released under the PolyForm Noncommercial License 1.0.0.
See [LICENSE](LICENSE), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), and [MODEL_LICENSES.md](MODEL_LICENSES.md).

## Runtime

- Windows 10/11 x64
- Python 3.12
- Local models only

## Hardware Requirements

Minimum practical setup:

- OS: Windows 10/11 x64
- RAM: 16 GB
- CPU: recent x64 CPU, 4 cores or better
- GPU: not required
- Disk: SSD recommended; HDD works but first launch/model loading may stutter
- Microphone: built-in laptop microphone works, but a directional microphone or camera microphone is recommended
- Network: required only during installation for Python/Python package downloads; normal runtime is offline

Recommended setup:

- RAM: 32 GB
- CPU: 6 cores or better
- Disk: SSD/NVMe
- Microphone: directional microphone with hardware noise reduction

Approximate package/runtime footprint:

- Translation model and llama.cpp runtime: about 2 GB
- ASR models: about 1.3 GB
- Qwen background summary model: about 1.2 GB
- Phonetic IME runtime and dictionaries: about 1.8 GB
- Total packaged runtime: roughly 6-7 GB, depending on release contents

## Installation

Portable installer package:

1. Copy the whole `WangcaiTranslator_Install` folder to the target PC.
2. Run `install.bat`.
3. The installer copies the app to the same drive by default, installs/checks Python 3.12, creates `.venv`, installs dependencies from a China mirror, verifies protected `.pyd` modules, and creates a desktop shortcut.

Manual developer run:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python launch_wangcai.py
```

## Notes

- The project itself is non-commercial.
- Third-party models and runtimes keep their own licenses.
- Do not package training corpora or private test audio into public releases.
