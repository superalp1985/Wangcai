from __future__ import annotations

import argparse
import json
from pathlib import Path

import librosa
import numpy as np
import sherpa_onnx
import soundfile as sf


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20"

INITIALS = {
    "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h",
    "j", "q", "x", "zh", "ch", "sh", "r", "z", "c", "s", "y", "w",
}

TONE_MARKS = {
    "ā": ("a", "1"), "á": ("a", "2"), "ǎ": ("a", "3"), "à": ("a", "4"),
    "ē": ("e", "1"), "é": ("e", "2"), "ě": ("e", "3"), "è": ("e", "4"),
    "ī": ("i", "1"), "í": ("i", "2"), "ǐ": ("i", "3"), "ì": ("i", "4"),
    "ō": ("o", "1"), "ó": ("o", "2"), "ǒ": ("o", "3"), "ò": ("o", "4"),
    "ū": ("u", "1"), "ú": ("u", "2"), "ǔ": ("u", "3"), "ù": ("u", "4"),
    "ǖ": ("v", "1"), "ǘ": ("v", "2"), "ǚ": ("v", "3"), "ǜ": ("v", "4"),
    "ü": ("v", ""),
}


def load_audio(path: Path, target_sr: int = 16000) -> tuple[np.ndarray, int]:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != target_sr:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
        sr = target_sr
    return np.asarray(audio, dtype=np.float32), sr


def tone_number(text: str) -> str:
    tone = ""
    chars: list[str] = []
    for ch in text:
        if ch in TONE_MARKS:
            base, mark = TONE_MARKS[ch]
            chars.append(base)
            tone = mark or tone
        else:
            chars.append(ch)
    out = "".join(chars).lower()
    return out + tone if tone and not out[-1:].isdigit() else out


def is_pinyin_piece(token: str) -> bool:
    token = token.strip()
    if not token or token.upper() == token:
        return False
    return any(ch in "aeiouvüāáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜ" for ch in token) or token in INITIALS


def is_initial(token: str) -> bool:
    return token in INITIALS


def normalize_units(tokens: list[str], timestamps: list[float]) -> list[dict]:
    rows: list[dict] = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        start = timestamps[i] if i < len(timestamps) else None
        end_index = i + 1
        if is_pinyin_piece(token):
            value = token
            if is_initial(token) and i + 1 < len(tokens) and is_pinyin_piece(tokens[i + 1]) and not is_initial(tokens[i + 1]):
                value += tokens[i + 1]
                end_index = i + 2
            norm = tone_number(value)
            lang = "zh"
        else:
            norm = token.upper()
            lang = "en"
        end = timestamps[end_index] if end_index < len(timestamps) else (start + 0.08 if start is not None else None)
        rows.append(
            {
                "token": norm,
                "lang": lang,
                "start_ms": None if start is None else int(round(start * 1000)),
                "end_ms": None if end is None else int(round(end * 1000)),
            }
        )
        i = end_index
    return rows


def make_recognizer(model_dir: Path):
    return sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(model_dir / "tokens.txt"),
        encoder=str(model_dir / "encoder-epoch-13-avg-2-chunk-16-left-64.int8.onnx"),
        decoder=str(model_dir / "decoder-epoch-13-avg-2-chunk-16-left-64.onnx"),
        joiner=str(model_dir / "joiner-epoch-13-avg-2-chunk-16-left-64.int8.onnx"),
        num_threads=2,
        sample_rate=16000,
        feature_dim=80,
        decoding_method="greedy_search",
        provider="cpu",
    )


def export_phonetic(audio_path: Path, model_dir: Path) -> dict:
    rec = make_recognizer(model_dir)
    audio, sr = load_audio(audio_path)
    stream = rec.create_stream()
    stream.accept_waveform(sr, audio)
    stream.input_finished()
    while rec.is_ready(stream):
        rec.decode_stream(stream)
    tokens = list(rec.tokens(stream) or [])
    timestamps = list(rec.timestamps(stream) or [])
    return {
        "audio": str(audio_path),
        "model": str(model_dir),
        "raw": rec.get_result(stream),
        "raw_tokens": tokens,
        "raw_timestamps": timestamps,
        "units": normalize_units(tokens, timestamps),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio")
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL))
    parser.add_argument("--json-out")
    parser.add_argument("--timing-out")
    args = parser.parse_args()

    data = export_phonetic(Path(args.audio), Path(args.model_dir))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    else:
        print(json.dumps(data, ensure_ascii=False, indent=2))
    if args.timing_out:
        lines = [
            f"{row['token']} {row['start_ms']} {row['end_ms']}"
            for row in data["units"]
            if row["start_ms"] is not None and row["end_ms"] is not None
        ]
        Path(args.timing_out).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
