"""Shared path resolution for portable Wangcai installs."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def app_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


APP_DIR = app_dir()
ASSETS_DIR = APP_DIR / "assets"
MODELS_DIR = APP_DIR / "models"
DATA_DIR = APP_DIR / "data"
LOGO_PATH = ASSETS_DIR / "wangcai_translate_logo.png"
ICON_PATH = ASSETS_DIR / "wangcai_translate_logo.ico"
SESSION_DB_PATH = DATA_DIR / "wangcai_sessions.sqlite3"
GLOSSARY_PATH = DATA_DIR / "glossary.json"


def ensure_data_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def model_path(name: str) -> Path:
    return MODELS_DIR / name


def resolve_model_file(path: Path) -> Path:
    """Resolve a direct model file or FDM's same-name nested folder."""
    if path.is_file():
        return path
    nested = path / path.name
    if nested.is_file():
        return nested
    return path


def find_translation_model() -> Path:
    """Locate the translation GGUF. Env override > known names > newest .gguf."""
    override = os.environ.get("WANGCAI_TRANSLATION_MODEL")
    if override:
        resolved = resolve_model_file(Path(override))
        if resolved.is_file():
            return resolved
    known = [
        MODELS_DIR / "hy-mt3-1.8b" / "Hy-MT3-1.8B-Q8_0.gguf",
        MODELS_DIR / "1.8q8" / "Hy-MT2-1.8B-Q8_0.gguf",
    ]
    for path in known:
        resolved = resolve_model_file(path)
        if resolved.is_file():
            return resolved
    ggufs = sorted(
        (path for path in MODELS_DIR.rglob("*.gguf") if path.is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if ggufs:
        return ggufs[0]
    return known[0]


def find_speech_enhancement_model() -> Path:
    """Locate the optional neural denoiser model."""
    override = os.environ.get("WANGCAI_NOISE_MODEL")
    if override:
        return Path(override)
    known = [
        MODELS_DIR / "speech-enhancement" / "dpdfnet2.onnx",
        MODELS_DIR / "speech-enhancement" / "dpdfnet_baseline.onnx",
        MODELS_DIR / "speech-enhancement" / "gtcrn_simple.onnx",
    ]
    for path in known:
        resolved = resolve_model_file(path)
        if resolved.is_file():
            return resolved
    return known[0]


def find_llama_dir() -> Path:
    """Locate the llama.cpp runtime folder (must contain llama-server.exe)."""
    override = os.environ.get("WANGCAI_LLAMA_DIR")
    if override and (Path(override) / "llama-server.exe").exists():
        return Path(override)
    candidates = [
        MODELS_DIR / "1.8q8" / "llama_cpp_b9601_cpu",
        APP_DIR / "runtime" / "llama-cpp",
        APP_DIR / "llama-cpp",
    ]
    for candidate in candidates:
        if (candidate / "llama-server.exe").exists():
            return candidate
    return candidates[0]


def bundled_pythonw() -> Path | None:
    candidates = [
        APP_DIR / "python" / "pythonw.exe",
        APP_DIR / "runtime" / "python" / "pythonw.exe",
        APP_DIR / "wanglaosan_ref" / "wanglaosan_pack" / "python" / "pythonw.exe",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser() if value else default
