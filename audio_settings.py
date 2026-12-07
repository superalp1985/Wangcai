"""Persistent audio preferences for Wangcai."""

from __future__ import annotations

import json
import math
from pathlib import Path


DEFAULT_AI_NOISE_STRENGTH = 0.10
SETTINGS_VERSION = 2


def _clamp_strength(value: object) -> float:
    try:
        strength = float(value)
    except (TypeError, ValueError):
        return DEFAULT_AI_NOISE_STRENGTH
    if not math.isfinite(strength):
        return DEFAULT_AI_NOISE_STRENGTH
    return max(0.0, min(1.0, strength))


def _load_settings(path: str | Path) -> dict[str, object]:
    settings_path = Path(path)
    try:
        data = json.loads(settings_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    return data if isinstance(data, dict) else {}


def load_ai_noise_strength(path: str | Path) -> float:
    settings = _load_settings(path)
    strength = _clamp_strength(
        settings.get("ai_noise_strength", DEFAULT_AI_NOISE_STRENGTH)
    )
    if (
        int(settings.get("settings_version", 1)) < SETTINGS_VERSION
        and abs(strength - 0.70) < 1e-6
    ):
        return DEFAULT_AI_NOISE_STRENGTH
    return strength


def save_ai_noise_strength(path: str | Path, value: object) -> None:
    settings_path = Path(path)
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings = _load_settings(settings_path)
    settings["ai_noise_strength"] = _clamp_strength(value)
    settings["settings_version"] = SETTINGS_VERSION
    temporary = settings_path.with_suffix(settings_path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(settings, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(settings_path)
