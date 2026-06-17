from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf


TRANSLATER = Path(r"E:\translater")
sys.path.insert(0, str(TRANSLATER))

from asr_engine import ASREngine  # noqa: E402


def load_audio(path: Path, target_sr: int = 16000) -> tuple[np.ndarray, int]:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != target_sr:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
        sr = target_sr
    return np.asarray(audio, dtype=np.float32), sr


def export_result(audio_path: Path, model: str) -> dict:
    root = TRANSLATER
    if model == "en":
        model_dir = root / "models" / "en"
        en_model_dir = None
    else:
        model_dir = root / "models" / "sherpa-onnx-paraformer-zh-2023-09-14"
        en_model_dir = root / "models" / "en"
    asr = ASREngine(model_dir, en_model_dir=en_model_dir, master_path=root / "master_dict.json")
    asr._init()
    rec = asr.recognizer_en if model == "en" and asr.recognizer_en else asr.recognizer
    audio, sr = load_audio(audio_path)
    stream = rec.create_stream()
    stream.accept_waveform(sr, audio)
    rec.decode_stream(stream)
    result = stream.result
    tokens = list(result.tokens or [])
    timestamps = list(result.timestamps or [])
    rows = []
    for i, token in enumerate(tokens):
        start = timestamps[i] if i < len(timestamps) else None
        end = timestamps[i + 1] if i + 1 < len(timestamps) else None
        rows.append(
            {
                "token": token,
                "start_ms": None if start is None else int(round(start * 1000)),
                "end_ms": None if end is None else int(round(end * 1000)),
            }
        )
    return {
        "audio": str(audio_path),
        "model": model,
        "text": result.text,
        "token_layer_type": "text_token_not_phonetic",
        "warning": "Current Paraformer vocabulary emits text tokens/BPE, not pinyin or phoneme units.",
        "tokens": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio")
    parser.add_argument("--model", choices=["zh", "en"], default="zh")
    parser.add_argument("--out")
    args = parser.parse_args()

    data = export_result(Path(args.audio), args.model)
    text = json.dumps(data, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
