"""Neural speech enhancement used before ASR."""

from __future__ import annotations

import shutil
import threading
from pathlib import Path

import numpy as np


class NeuralSpeechDenoiser:
    """CPU-backed DPDFNet/GTCRN denoiser from sherpa-onnx."""

    def __init__(self, model_path: str | Path, strength: float = 1.0):
        import sherpa_onnx

        self.model_path = Path(model_path)
        self.strength = strength
        if not self.model_path.is_file():
            raise FileNotFoundError(f"降噪模型不存在: {self.model_path}")
        runtime_model_path = self._runtime_model_path()

        is_gtcrn = self.model_path.name.startswith("gtcrn")
        if is_gtcrn:
            backend = sherpa_onnx.OfflineSpeechDenoiserGtcrnModelConfig(
                model=runtime_model_path
            )
        else:
            backend = sherpa_onnx.OfflineSpeechDenoiserDpdfNetModelConfig(
                model=runtime_model_path
            )

        if is_gtcrn:
            model_config = sherpa_onnx.OfflineSpeechDenoiserModelConfig(
                gtcrn=backend,
                debug=False,
                num_threads=1,
                provider="cpu",
            )
        else:
            model_config = sherpa_onnx.OfflineSpeechDenoiserModelConfig(
                dpdfnet=backend,
                debug=False,
                num_threads=1,
                provider="cpu",
            )
        config = sherpa_onnx.OfflineSpeechDenoiserConfig(model=model_config)
        if not config.validate():
            raise RuntimeError(f"降噪配置无效: {self.model_path}")

        self._denoiser = sherpa_onnx.OfflineSpeechDenoiser(config)
        self._lock = threading.Lock()

    def _runtime_model_path(self) -> str:
        absolute = self.model_path.resolve()
        try:
            relative = absolute.relative_to(Path.cwd().resolve())
        except ValueError:
            relative = absolute
        candidate = str(relative)
        if candidate.isascii():
            return candidate

        cache_root = Path(f"{absolute.drive}\\Translater_ASRCache") if absolute.drive else Path.cwd() / ".asr_cache"
        cache_path = cache_root / "speech_enhancement" / absolute.name
        if not cache_path.is_file() or cache_path.stat().st_size != absolute.stat().st_size:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(absolute, cache_path)
        return str(cache_path)

    @property
    def sample_rate(self) -> int:
        return int(self._denoiser.sample_rate)

    @property
    def strength(self) -> float:
        return self._strength

    @strength.setter
    def strength(self, value: float) -> None:
        self._strength = max(0.0, min(1.0, float(value)))

    def process_segment(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        source = np.ascontiguousarray(audio, dtype=np.float32)
        if source.size == 0 or int(sample_rate) != self.sample_rate:
            return source
        if self.strength <= 0.0:
            return source

        with self._lock:
            denoised = self._denoiser(source, int(sample_rate))
        result = np.asarray(denoised.samples, dtype=np.float32)
        if result.size == 0 or not np.isfinite(result).all():
            return source
        if result.size > source.size:
            result = result[: source.size]
        elif result.size < source.size:
            result = np.pad(result, (0, source.size - result.size))
        if self.strength < 1.0:
            result = np.clip(
                source + self.strength * (result - source),
                -1.0,
                1.0,
            )
        return np.ascontiguousarray(result, dtype=np.float32)
