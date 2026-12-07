"""ASR runtime wired to the phonetic IME experiment pipeline."""
from __future__ import annotations

import os
import hashlib
import difflib
import re
import shutil
import threading
import time
import traceback
import statistics
import queue
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from english_asr_normalizer import EnglishASRNormalizer
from app_paths import MODELS_DIR

_ASR_RUNTIME_CACHE_LOCK = threading.RLock()
_STREAMING_RECOGNIZER_CACHE: dict[tuple[str, bool, str], object] = {}
_STREAMING_RECOGNIZER_LOCK = threading.RLock()
_EN_WORD_SET = None
_EN_WORD_LOCK = threading.Lock()


def tempfile_dir() -> str:
    return os.environ.get("TEMP") or os.environ.get("TMP") or str(Path.home())


def adaptive_segmentation_enabled() -> bool:
    value = os.environ.get("WANGCAI_SEGMENTATION_MODE", "adaptive").strip().lower()
    return value not in {"legacy", "old", "off", "0", "false"}


def prewarm_streaming_asr_models() -> None:
    """Load bilingual streaming recognizers once during app startup."""
    for lang in ("zh", "en"):
        recognizer = StreamingBoundaryRecognizer(lang, endpoint_detection=True)
        recognizer.init()


def _boundary_norm_char(ch: str) -> str:
    return ch.lower() if ch.isalnum() else ""


def remove_repeated_boundary_text(previous_text: str, new_text: str) -> str:
    """Remove text repeated because adjacent ASR jobs overlap in audio."""
    previous = (previous_text or "").strip()
    new = (new_text or "").strip()
    if not previous or not new:
        return new
    prev_norm = "".join(_boundary_norm_char(ch) for ch in previous)[-160:]
    new_norm = "".join(_boundary_norm_char(ch) for ch in new)
    if not prev_norm or not new_norm:
        return new

    overlap = 0
    for size in range(min(80, len(prev_norm), len(new_norm)), 1, -1):
        if prev_norm.endswith(new_norm[:size]):
            overlap = size
            break
    if overlap < 2:
        return new

    matched = new_norm[:overlap]
    chinese_count = sum(1 for ch in matched if "\u4e00" <= ch <= "\u9fff")
    if overlap < 3 and chinese_count < 2:
        return new
    if chinese_count < 2 and overlap < 8:
        return new

    seen = 0
    end_index = 0
    for index, ch in enumerate(new):
        if _boundary_norm_char(ch):
            seen += 1
        if seen >= overlap:
            end_index = index + 1
            break
    if seen < overlap:
        return new
    result = new[end_index:].lstrip(" \t\r\n,.;:!?，。；：！？、")
    return result.strip()


def _english_known_ratio(text: str) -> float:
    global _EN_WORD_SET
    words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text or "")
    if not words:
        return 0.0
    if _EN_WORD_SET is None:
        with _EN_WORD_LOCK:
            if _EN_WORD_SET is None:
                try:
                    import cmudict

                    _EN_WORD_SET = set(cmudict.dict().keys())
                except Exception:
                    _EN_WORD_SET = {
                        "the", "and", "is", "are", "we", "will", "review",
                        "budget", "plan", "translation", "system", "meeting",
                        "speech", "recognition", "result", "accurate", "speaker",
                    }
    known = sum(1 for word in words if word.lower() in _EN_WORD_SET)
    return known / max(1, len(words))


def choose_live_language(
    zh_text: str,
    en_text: str,
    elapsed_sec: float,
    preferred_lang: str = "",
) -> str:
    """Choose the live boundary lane with conservative Chinese preference."""
    if elapsed_sec < 1.2:
        return ""

    zh_text = (zh_text or "").strip()
    en_text = (en_text or "").strip()
    compact = re.sub(r"\s+", "", zh_text)
    cjk = sum(1 for ch in compact if "\u4e00" <= ch <= "\u9fff")
    latin = sum(1 for ch in compact if ch.isascii() and ch.isalpha())
    zh_ratio = cjk / max(1, cjk + latin)
    en_words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", en_text)
    en_confidence = _english_known_ratio(en_text)
    zh_confidence = _english_known_ratio(zh_text)

    candidate = ""
    if elapsed_sec >= 1.5 and cjk >= 8 and zh_ratio >= 0.70:
        candidate = "zh"
    elif elapsed_sec >= 1.8 and cjk >= 6 and zh_ratio >= 0.70:
        candidate = "zh"
    elif cjk >= 3 and zh_confidence >= 0.50 and en_confidence >= 0.50:
        candidate = "zh"
    elif (
        len(en_words) >= 4
        and en_confidence >= 0.80
        and zh_confidence < 0.50
    ):
        candidate = "en"
    elif (
        elapsed_sec >= 1.8
        and len(en_words) >= 3
        and en_confidence >= 0.60
        and (zh_confidence + 0.15 < en_confidence or zh_ratio < 0.55)
    ):
        candidate = "en"
    elif cjk >= 4 and zh_ratio >= 0.45 and elapsed_sec >= 2.0:
        candidate = "zh"
    elif elapsed_sec >= 2.0 and len(en_words) >= 3 and en_confidence >= 0.50:
        candidate = "en"
    elif elapsed_sec >= 1.8:
        if cjk:
            candidate = "zh"
        elif en_words:
            candidate = "en"

    if (
        candidate
        and preferred_lang
        and candidate != preferred_lang
        and elapsed_sec < 2.2
    ):
        return ""
    return candidate


class StreamingBoundaryRecognizer:
    """Streaming ASR used only as a pause/boundary clock."""

    def __init__(self, lang: str, threads: int = 2, endpoint_detection: bool = False):
        self.lang = lang
        self.threads = max(1, int(threads))
        self.endpoint_detection = bool(endpoint_detection)
        self.recognizer = None
        self.model_dir = self._find_model_dir(lang)

    @staticmethod
    def _find_model_dir(lang: str) -> Path:
        name = (
            "sherpa-onnx-streaming-zipformer-en-2023-02-21"
            if lang == "en"
            else "sherpa-onnx-streaming-zipformer-zh-int8-2025-06-30"
        )
        candidates = [
            MODELS_DIR / name,
        ]
        for path in candidates:
            if path.exists():
                return path
        return candidates[0]

    def init(self) -> None:
        if self.recognizer is not None:
            return
        cache_key = (self.lang, bool(self.endpoint_detection), str(self.model_dir))
        with _STREAMING_RECOGNIZER_LOCK:
            cached = _STREAMING_RECOGNIZER_CACHE.get(cache_key)
            if cached is not None:
                self.recognizer = cached
                return

            import sherpa_onnx

            adaptive = adaptive_segmentation_enabled()
            if self.lang == "en":
                rule1_silence = 1.6
                rule2_silence = 0.52
                rule3_length = 7.0 if adaptive else 10.0
            else:
                rule1_silence = 1.2
                rule2_silence = 0.38
                rule3_length = 7.0 if adaptive else 8.0

            common = {
                "tokens": str(self.model_dir / "tokens.txt"),
                "num_threads": self.threads,
                "sample_rate": 16000,
                "feature_dim": 80,
                "enable_endpoint_detection": self.endpoint_detection,
                "rule1_min_trailing_silence": rule1_silence,
                "rule2_min_trailing_silence": rule2_silence,
                "rule3_min_utterance_length": rule3_length,
                "decoding_method": "greedy_search",
                "provider": "cpu",
            }
            if self.lang == "en":
                self.recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
                    encoder=str(self.model_dir / "encoder-epoch-99-avg-1.int8.onnx"),
                    decoder=str(self.model_dir / "decoder-epoch-99-avg-1.onnx"),
                    joiner=str(self.model_dir / "joiner-epoch-99-avg-1.int8.onnx"),
                    **common,
                )
            else:
                self.recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
                    encoder=str(self.model_dir / "encoder.int8.onnx"),
                    decoder=str(self.model_dir / "decoder.onnx"),
                    joiner=str(self.model_dir / "joiner.int8.onnx"),
                    **common,
                )
            _STREAMING_RECOGNIZER_CACHE[cache_key] = self.recognizer

    def run(self, audio_np: np.ndarray, sample_rate: int = 16000, chunk_ms: int = 100) -> dict:
        if self.recognizer is None:
            self.init()
        rec = self.recognizer
        if rec is None:
            return {"text": "", "tokens": []}
        audio = np.asarray(audio_np, dtype=np.float32)
        if sample_rate != 16000:
            import librosa

            audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=16000)
            sample_rate = 16000
        stream = rec.create_stream()
        chunk = max(1, int(sample_rate * chunk_ms / 1000))
        for start in range(0, len(audio), chunk):
            stream.accept_waveform(sample_rate, audio[start:start + chunk])
            while rec.is_ready(stream):
                rec.decode_stream(stream)
        stream.input_finished()
        while rec.is_ready(stream):
            rec.decode_stream(stream)
        result = rec.get_result(stream)
        raw_tokens = list(rec.tokens(stream) or [])
        timestamps = list(rec.timestamps(stream) or [])
        return {"text": getattr(result, "text", "") or "", "tokens": self._tokens_to_rows(raw_tokens, timestamps)}

    @staticmethod
    def _tokens_to_rows(raw_tokens: list, timestamps: list) -> list[dict]:
        rows = []
        for index, token in enumerate(raw_tokens):
            start = timestamps[index] if index < len(timestamps) else None
            end = timestamps[index + 1] if index + 1 < len(timestamps) else None
            if start is not None and end is None:
                end = float(start) + 0.08
            rows.append(
                {
                    "token": str(token or ""),
                    "start_ms": None if start is None else int(round(float(start) * 1000)),
                    "end_ms": None if end is None else int(round(float(end) * 1000)),
                }
            )
        return rows

    @staticmethod
    def _offset_token_rows(rows: list[dict], offset_ms: int) -> list[dict]:
        if not offset_ms:
            return rows
        shifted = []
        for row in rows:
            item = dict(row)
            if item.get("start_ms") is not None:
                item["start_ms"] = int(item["start_ms"]) + int(offset_ms)
            if item.get("end_ms") is not None:
                item["end_ms"] = int(item["end_ms"]) + int(offset_ms)
            shifted.append(item)
        return shifted

    @staticmethod
    def _token_text(tokens: list[str]) -> str:
        if not tokens:
            return ""
        parts: list[str] = []
        pending_bytes = bytearray()

        def flush_bytes() -> None:
            nonlocal pending_bytes
            if not pending_bytes:
                return
            try:
                parts.append(pending_bytes.decode("utf-8"))
            except UnicodeDecodeError:
                pass
            pending_bytes = bytearray()

        for token in tokens:
            token = str(token or "")
            m = re.fullmatch(r"<0x([0-9A-Fa-f]{2})>", token.strip())
            if m:
                pending_bytes.append(int(m.group(1), 16))
                continue
            flush_bytes()
            parts.append(token.replace("\u2581", " "))
        flush_bytes()
        return " ".join("".join(parts).split()).strip()

    def run_endpoint_segments(self, audio_np: np.ndarray, sample_rate: int = 16000, chunk_ms: int = 100) -> list[dict]:
        if self.recognizer is None:
            self.init()
        rec = self.recognizer
        if rec is None:
            return []
        audio = np.asarray(audio_np, dtype=np.float32)
        if sample_rate != 16000:
            import librosa

            audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=16000)
            sample_rate = 16000
        stream = rec.create_stream()
        chunk = max(1, int(sample_rate * chunk_ms / 1000))
        segments: list[dict] = []
        segment_start_ms = 0
        last_decoded_ms = 0
        for start in range(0, len(audio), chunk):
            part = audio[start:start + chunk]
            stream.accept_waveform(sample_rate, part)
            last_decoded_ms = int(round((start + len(part)) * 1000 / sample_rate))
            while rec.is_ready(stream):
                rec.decode_stream(stream)
            if hasattr(rec, "is_endpoint") and rec.is_endpoint(stream):
                tokens = list(rec.tokens(stream) or [])
                timestamps = list(rec.timestamps(stream) or [])
                text = self._token_text(tokens)
                if text:
                    rows = self._offset_token_rows(self._tokens_to_rows(tokens, timestamps), segment_start_ms)
                    last_token_end = max(
                        [int(row["end_ms"]) for row in rows if row.get("end_ms") is not None],
                        default=last_decoded_ms,
                    )
                    segments.append(
                        {
                            "text": text,
                            "start_ms": segment_start_ms,
                            "end_ms": last_decoded_ms,
                            "duration_ms": max(0, last_decoded_ms - segment_start_ms),
                            "trailing_pause_ms": max(0, last_decoded_ms - last_token_end),
                            "tokens": rows,
                        }
                    )
                rec.reset(stream)
                segment_start_ms = last_decoded_ms
        stream.input_finished()
        while rec.is_ready(stream):
            rec.decode_stream(stream)
        tokens = list(rec.tokens(stream) or [])
        timestamps = list(rec.timestamps(stream) or [])
        text = self._token_text(tokens)
        if text:
            rows = self._offset_token_rows(self._tokens_to_rows(tokens, timestamps), segment_start_ms)
            audio_end_ms = int(round(len(audio) * 1000 / sample_rate))
            last_token_end = max(
                [int(row["end_ms"]) for row in rows if row.get("end_ms") is not None],
                default=audio_end_ms,
            )
            segments.append(
                {
                    "text": text,
                    "start_ms": segment_start_ms,
                    "end_ms": audio_end_ms,
                    "duration_ms": max(0, audio_end_ms - segment_start_ms),
                    "trailing_pause_ms": max(0, audio_end_ms - last_token_end),
                    "tokens": rows,
                }
            )
        return segments


class LiveStreamingEndpointSession:
    """One live streaming recognizer session fed by microphone blocks."""

    def __init__(self, lang: str = "zh", sample_rate: int = 16000):
        self.lang = lang
        self.sample_rate = sample_rate
        self.boundary = StreamingBoundaryRecognizer(lang, endpoint_detection=True)
        self.boundary.init()
        self.recognizer = self.boundary.recognizer
        self.stream = self.recognizer.create_stream() if self.recognizer is not None else None
        self.last_text = ""

    def reset(self) -> None:
        if self.recognizer is not None:
            self.stream = self.recognizer.create_stream()
        self.last_text = ""

    def accept(self, audio_block: np.ndarray, sample_rate: int = 16000) -> dict:
        if self.recognizer is None or self.stream is None:
            return {"text": "", "endpoint": False}
        audio = np.asarray(audio_block, dtype=np.float32)
        if sample_rate != self.sample_rate:
            import librosa

            audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=self.sample_rate)
            sample_rate = self.sample_rate
        self.stream.accept_waveform(sample_rate, audio)
        while self.recognizer.is_ready(self.stream):
            self.recognizer.decode_stream(self.stream)
        tokens = list(self.recognizer.tokens(self.stream) or [])
        text = self.boundary._token_text(tokens)
        endpoint = bool(
            hasattr(self.recognizer, "is_endpoint")
            and self.recognizer.is_endpoint(self.stream)
        )
        self.last_text = text or self.last_text
        if endpoint:
            final_text = self.last_text
            self.recognizer.reset(self.stream)
            self.last_text = ""
            return {"text": final_text, "endpoint": True}
        return {"text": text, "endpoint": False}


class DualLanguageLiveStreamingEndpointSession:
    """Run Chinese and English boundary lanes until one is clearly selected."""

    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = int(sample_rate)
        self.lang = ""
        self.preferred_lang = ""
        self.elapsed_sec = 0.0
        self.sessions = {
            lang: self._new_session(lang)
            for lang in ("zh", "en")
        }

    def _new_session(self, lang: str) -> dict:
        boundary = StreamingBoundaryRecognizer(lang, endpoint_detection=True)
        boundary.init()
        recognizer = boundary.recognizer
        return {
            "boundary": boundary,
            "recognizer": recognizer,
            "stream": recognizer.create_stream() if recognizer is not None else None,
            "last_text": "",
            "endpoint": False,
            "candidate_text": "",
            "stream_elapsed": 0.0,
        }

    def reset(self) -> None:
        if self.lang:
            self.preferred_lang = self.lang
        self.lang = self.preferred_lang
        self.elapsed_sec = 0.0
        for session in self.sessions.values():
            recognizer = session["recognizer"]
            session["stream"] = recognizer.create_stream() if recognizer is not None else None
            session["last_text"] = ""
            session["endpoint"] = False
            session["candidate_text"] = ""
            session["stream_elapsed"] = 0.0

    def _feed_session(
        self,
        lang: str,
        audio: np.ndarray,
        sample_rate: int,
        selected: bool,
    ) -> dict:
        session = self.sessions[lang]
        recognizer = session["recognizer"]
        stream = session["stream"]
        if recognizer is None or stream is None:
            return {"text": "", "endpoint": False}
        session["stream_elapsed"] += len(audio) / max(1, sample_rate)
        stream.accept_waveform(sample_rate, audio)
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
        tokens = list(recognizer.tokens(stream) or [])
        timestamps = list(recognizer.timestamps(stream) or [])
        text = session["boundary"]._token_text(tokens)
        candidate_text = (session["candidate_text"] or "").strip()
        combined_text = " ".join(part for part in (candidate_text, text) if part).strip()
        last_token_end = max((float(value) for value in timestamps), default=session["stream_elapsed"])
        trailing_pause_ms = max(
            0,
            int(round((float(session["stream_elapsed"]) - last_token_end) * 1000)),
        )
        endpoint = bool(
            hasattr(recognizer, "is_endpoint")
            and recognizer.is_endpoint(stream)
        )
        if selected:
            session["last_text"] = combined_text
            if endpoint:
                session["endpoint"] = True
        else:
            if endpoint:
                session["candidate_text"] = combined_text
                recognizer.reset(stream)
                session["stream_elapsed"] = 0.0
                session["last_text"] = ""
            else:
                session["last_text"] = combined_text
        return {
            "text": session["last_text"],
            "endpoint": bool(session["endpoint"]) if selected else False,
            "trailing_pause_ms": trailing_pause_ms if selected else 0,
        }

    def accept(self, audio_block: np.ndarray, sample_rate: int = 16000) -> dict:
        audio = np.asarray(audio_block, dtype=np.float32)
        if sample_rate != self.sample_rate:
            import librosa

            audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=self.sample_rate)
            sample_rate = self.sample_rate
        self.elapsed_sec += len(audio) / max(1, self.sample_rate)

        if self.lang:
            result = self._feed_session(self.lang, audio, sample_rate, selected=True)
        else:
            zh_result = self._feed_session("zh", audio, sample_rate, selected=False)
            en_result = self._feed_session("en", audio, sample_rate, selected=False)
            self.lang = choose_live_language(
                str(zh_result.get("text") or ""),
                str(en_result.get("text") or ""),
                self.elapsed_sec,
                self.preferred_lang,
            )
            if not self.lang and self.elapsed_sec >= 2.2:
                self.lang = self.preferred_lang or ("zh" if str(zh_result.get("text") or "").strip() else "en")
            if self.lang:
                self.preferred_lang = self.lang
                self.sessions[self.lang]["last_text"] = str(
                    (zh_result if self.lang == "zh" else en_result).get("text") or ""
                )
            result = zh_result if self.lang == "zh" else en_result if self.lang == "en" else {"text": "", "endpoint": False}

        return {
            "text": str(result.get("text") or "") if self.lang else "",
            "endpoint": bool(result.get("endpoint")) if self.lang else False,
            "trailing_pause_ms": int(result.get("trailing_pause_ms") or 0) if self.lang else 0,
            "lang": self.lang,
        }


class ASREngine:
    """Single ASR engine using phonetic-layer IME decoding only."""

    def __init__(self, model_dir, en_model_dir=None, hotword_path=None, master_path=None):
        self.model_dir = Path(model_dir)
        self.en_model_dir = Path(en_model_dir) if en_model_dir else None
        self.master_path = Path(master_path) if master_path else self.model_dir.parent / "master_dict.json"
        self.sample_rate = 16000
        self.lock = threading.RLock()
        self.initialized = False
        self.loading = False
        self.error = ""
        self.recognizer = None
        self.recognizer_en = None
        self.boundary_zh = None
        self.boundary_en = None
        self.phonetic_ime = None
        self.english_normalizer = EnglishASRNormalizer()

    def init_async(self):
        with self.lock:
            if self.initialized or self.loading:
                return
            self.loading = True
            self.error = ""
        threading.Thread(target=self._init, daemon=True).start()

    def _init(self):
        try:
            import sherpa_onnx

            model = self.model_dir / "model.int8.onnx"
            if not model.is_file():
                model = self.model_dir / "model.onnx"
            tokens = self.model_dir / "tokens.txt"
            if not model.is_file() or not tokens.is_file():
                raise FileNotFoundError(f"ASR route model files are missing: {self.model_dir}")

            runtime_model_dir = self._prepare_runtime_model_dir(model, tokens)
            self.recognizer = sherpa_onnx.OfflineRecognizer.from_paraformer(
                paraformer=str(runtime_model_dir / "model.int8.onnx"),
                tokens=str(runtime_model_dir / "tokens.txt"),
                num_threads=4,
                sample_rate=self.sample_rate,
                feature_dim=80,
                provider="cpu",
            )

            if self.en_model_dir and self.en_model_dir.is_dir():
                try:
                    en_model = self.en_model_dir / "model.int8.onnx"
                    if not en_model.is_file():
                        en_model = self.en_model_dir / "model.onnx"
                    en_tokens = self.en_model_dir / "tokens.txt"
                    if en_model.is_file() and en_tokens.is_file():
                        en_runtime = self._prepare_runtime_model_dir(en_model, en_tokens)
                        self.recognizer_en = sherpa_onnx.OfflineRecognizer.from_paraformer(
                            paraformer=str(en_runtime / "model.int8.onnx"),
                            tokens=str(en_runtime / "tokens.txt"),
                            num_threads=4,
                            sample_rate=self.sample_rate,
                            feature_dim=80,
                            provider="cpu",
                        )
                        print("[ASREngine] English route recognizer loaded")
                except Exception as exc:
                    print(f"[ASREngine] English route recognizer load failed: {exc}")
                    self.recognizer_en = None

            from phonetic_ime_bridge import PhoneticIMEBridge
            self.phonetic_ime = PhoneticIMEBridge()
            self.phonetic_ime.init()
            self.boundary_zh = StreamingBoundaryRecognizer("zh", endpoint_detection=True)
            self.boundary_en = StreamingBoundaryRecognizer("en", endpoint_detection=True)
            self.boundary_zh.init()
            self.boundary_en.init()

            with self.lock:
                self.initialized = True
                self.loading = False
                self.error = ""
            route_mode = "dual" if self.recognizer_en else "single"
            print(f"[ASREngine] initialized: route={route_mode}, phonetic_ime_correction=True, streaming_boundary=True")
        except Exception as exc:
            with self.lock:
                self.initialized = False
                self.loading = False
                self.error = f"{exc}\n{traceback.format_exc(limit=2)}"
            print(f"[ASREngine] init failed: {exc}")

    def _prepare_runtime_model_dir(self, model: Path, tokens: Path) -> Path:
        with _ASR_RUNTIME_CACHE_LOCK:
            model_hash = hashlib.sha256(model.read_bytes()).hexdigest()[:16]
            cache_root = self._ascii_cache_root() / "asr_models"
            runtime_dir = cache_root / model_hash
            runtime_model = runtime_dir / "model.int8.onnx"
            runtime_tokens = runtime_dir / "tokens.txt"
            try:
                if runtime_model.is_file() and runtime_tokens.is_file():
                    if runtime_model.stat().st_size == model.stat().st_size and runtime_tokens.stat().st_size == tokens.stat().st_size:
                        return runtime_dir
                runtime_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(model, runtime_model)
                shutil.copy2(tokens, runtime_tokens)
                return runtime_dir
            except Exception:
                return self.model_dir

    def _ascii_cache_root(self) -> Path:
        candidates = []
        drive = self.model_dir.drive or Path.cwd().drive
        if drive:
            candidates.append(Path(drive + "\\") / "Translater_ASRCache")
        candidates.append(Path("C:/Translater_ASRCache"))
        candidates.append(Path(tempfile_dir()) / "Translater_ASRCache")
        for candidate in candidates:
            try:
                str(candidate).encode("ascii")
                candidate.mkdir(parents=True, exist_ok=True)
                return candidate
            except Exception:
                continue
        return self.model_dir.parent / ".asr_cache"

    def _run_recognizer(self, rec, audio_np: np.ndarray, sample_rate: int) -> str:
        stream = rec.create_stream()
        stream.accept_waveform(sample_rate, audio_np.astype("float32"))
        rec.decode_stream(stream)
        return (stream.result.text or "").strip()

    def _run_recognizer_with_tokens(self, rec, audio_np: np.ndarray, sample_rate: int) -> dict:
        stream = rec.create_stream()
        stream.accept_waveform(sample_rate, audio_np.astype("float32"))
        rec.decode_stream(stream)
        result = stream.result
        tokens = list(result.tokens or [])
        timestamps = list(result.timestamps or [])
        rows = []
        for index, token in enumerate(tokens):
            start = timestamps[index] if index < len(timestamps) else None
            end = timestamps[index + 1] if index + 1 < len(timestamps) else None
            if start is not None and end is None:
                end = float(start) + 0.08
            rows.append(
                {
                    "token": token,
                    "start_ms": None if start is None else int(round(float(start) * 1000)),
                    "end_ms": None if end is None else int(round(float(end) * 1000)),
                }
            )
        return {"text": (result.text or "").strip(), "tokens": rows}

    @staticmethod
    def _zh_ratio(text: str) -> float:
        zh = sum(1 for ch in text or "" if "\u4e00" <= ch <= "\u9fff")
        en = sum(1 for ch in text or "" if ch.isascii() and ch.isalpha())
        total = zh + en
        return zh / total if total else 0.5

    @staticmethod
    def _en_ratio(text: str) -> float:
        zh = sum(1 for ch in text or "" if "\u4e00" <= ch <= "\u9fff")
        en = sum(1 for ch in text or "" if ch.isascii() and ch.isalpha())
        total = zh + en
        return en / total if total else 0.0

    def recognize(self, audio_np, sample_rate=16000):
        if not self.initialized:
            raise RuntimeError("ASREngine not initialized")
        if not self.phonetic_ime:
            raise RuntimeError("phonetic IME not initialized")

        audio = np.asarray(audio_np, dtype=np.float32)
        with ThreadPoolExecutor(max_workers=4) as pool:
            zh_future = pool.submit(self.boundary_zh.run_endpoint_segments, audio, sample_rate) if self.boundary_zh else None
            en_future = pool.submit(self.boundary_en.run_endpoint_segments, audio, sample_rate) if self.boundary_en else None
            route_future = pool.submit(self._run_recognizer_with_tokens, self.recognizer, audio, sample_rate) if self.recognizer else None
            english_future = pool.submit(self._run_recognizer_with_tokens, self.recognizer_en, audio, sample_rate) if self.recognizer_en else None
            zh_endpoint_segments = zh_future.result() if zh_future else []
            zh_boundary = [row for segment in zh_endpoint_segments for row in segment.get("tokens", [])]
            en_endpoint_segments = en_future.result() if en_future else []
            en_boundary = [row for segment in en_endpoint_segments for row in segment.get("tokens", [])]
            route_result = route_future.result() if route_future else {"text": "", "tokens": []}
            english_result = english_future.result() if english_future else {"text": "", "tokens": []}

        route_text = str(route_result.get("text") or "").strip()
        english_text = self.english_normalizer.normalize(str(english_result.get("text") or "")).strip()

        if english_text and self._en_ratio(route_text) >= 0.85:
            corrected = self.phonetic_ime.correct_text(
                english_text,
                audio,
                sample_rate,
                mode="en",
                boundary_rows=en_boundary or [],
            )
            return self._restore_english_endpoint_sentences(corrected or english_text, en_endpoint_segments or [])

        base = route_text
        if base:
            base = self._merge_phonetic_terms(
                base,
                self.phonetic_ime.extract_phonetic_terms(audio, sample_rate, mode="mixed"),
            )
            base = self._restore_pause_spaces(base, route_result.get("tokens") or [])
        else:
            base = self.phonetic_ime.decode(
                audio,
                sample_rate,
                mode="mixed",
                boundary_rows=zh_boundary or [],
            )
        return self._restore_chinese_endpoint_sentences(base, zh_endpoint_segments or [])

    def recognize_selected(self, audio_np, language: str, sample_rate: int = 16000):
        """Run only the selected offline route for low-latency finalization."""
        if not self.initialized:
            raise RuntimeError("ASREngine not initialized")
        if not self.phonetic_ime:
            raise RuntimeError("phonetic IME not initialized")
        audio = np.asarray(audio_np, dtype=np.float32)

        if language == "en" and self.recognizer_en is not None:
            result = self._run_recognizer_with_tokens(
                self.recognizer_en,
                audio,
                sample_rate,
            )
            english_text = self.english_normalizer.normalize(
                str(result.get("text") or "")
            ).strip()
            if not english_text:
                return ""
            if _english_known_ratio(english_text) >= 0.72:
                return english_text
            corrected = self.phonetic_ime.correct_text(
                english_text,
                audio,
                sample_rate,
                mode="en",
                boundary_rows=[],
            )
            return (corrected or english_text).strip()

        if language == "zh" and self.recognizer is not None:
            result = self._run_recognizer_with_tokens(
                self.recognizer,
                audio,
                sample_rate,
            )
            text = str(result.get("text") or "").strip()
            if not text:
                return ""
            return self._restore_pause_spaces(
                text,
                result.get("tokens") or [],
            )

        return self.recognize(audio, sample_rate)

    def recognize_fast_auto(self, audio_np, sample_rate: int = 16000):
        """Fast dual-route pass that returns a trusted text/language pair."""
        if not self.initialized:
            raise RuntimeError("ASREngine not initialized")
        audio = np.asarray(audio_np, dtype=np.float32)
        with ThreadPoolExecutor(max_workers=2) as pool:
            zh_future = (
                pool.submit(self._run_recognizer_with_tokens, self.recognizer, audio, sample_rate)
                if self.recognizer else None
            )
            en_future = (
                pool.submit(self._run_recognizer_with_tokens, self.recognizer_en, audio, sample_rate)
                if self.recognizer_en else None
            )
            zh_result = zh_future.result() if zh_future else {"text": "", "tokens": []}
            en_result = en_future.result() if en_future else {"text": "", "tokens": []}

        zh_text = str(zh_result.get("text") or "").strip()
        en_text = self.english_normalizer.normalize(
            str(en_result.get("text") or "")
        ).strip()
        zh_compact = re.sub(r"\s+", "", zh_text)
        cjk = sum(1 for ch in zh_compact if "\u4e00" <= ch <= "\u9fff")
        en_words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", en_text)
        en_known = _english_known_ratio(en_text)

        if zh_text and (cjk >= 2 or (not en_words and cjk > 0)):
            return (
                self._restore_pause_spaces(
                    zh_text,
                    zh_result.get("tokens") or [],
                ),
                "zh",
            )
        if en_text and en_words and (en_known >= 0.45 or cjk < 2):
            return en_text, "en"
        if zh_text:
            return (
                self._restore_pause_spaces(
                    zh_text,
                    zh_result.get("tokens") or [],
                ),
                "zh",
            )
        return en_text, "en" if en_text else ""

    def recognize_fast(self, audio_np, language: str, sample_rate: int = 16000):
        """Selected-language route without expensive phonetic correction."""
        if not self.initialized:
            raise RuntimeError("ASREngine not initialized")
        audio = np.asarray(audio_np, dtype=np.float32)
        if language == "en" and self.recognizer_en is not None:
            result = self._run_recognizer_with_tokens(
                self.recognizer_en,
                audio,
                sample_rate,
            )
            return self.english_normalizer.normalize(
                str(result.get("text") or "")
            ).strip()
        if language == "zh" and self.recognizer is not None:
            result = self._run_recognizer_with_tokens(
                self.recognizer,
                audio,
                sample_rate,
            )
            text = str(result.get("text") or "").strip()
            return self._restore_pause_spaces(
                text,
                result.get("tokens") or [],
            ) if text else ""
        return self.recognize(audio, sample_rate)

    @staticmethod
    def _dynamic_pause_threshold(chars_since_break: int, high_ms: int, small_ms: int, start_chars: int = 12, full_chars: int = 30) -> int | None:
        if chars_since_break < start_chars:
            return None
        high_ms = max(int(high_ms), int(small_ms))
        small_ms = max(1, int(small_ms))
        if chars_since_break >= full_chars:
            return small_ms
        ratio = (chars_since_break - start_chars) / max(1, full_chars - start_chars)
        return int(round(high_ms - (high_ms - small_ms) * ratio))

    @staticmethod
    def _restore_pause_spaces(text: str, token_rows: list[dict]) -> str:
        """Insert display spaces at spoken pause boundaries without changing words."""
        compact = "".join(ch for ch in text or "" if not ch.isspace())
        if not compact or len(compact) != len(text or ""):
            return (text or "").strip()

        rows = [
            row for row in token_rows
            if row.get("token") and row.get("start_ms") is not None and row.get("end_ms") is not None
        ]
        if len(rows) < 2:
            return compact

        end_gaps = [max(0, int(cur["start_ms"]) - int(prev["end_ms"])) for prev, cur in zip(rows, rows[1:])]
        start_gaps = [max(0, int(cur["start_ms"]) - int(prev["start_ms"])) for prev, cur in zip(rows, rows[1:])]
        use_start_gap = bool(start_gaps) and max(end_gaps or [0]) == 0
        high_pause_ms = 680 if not use_start_gap else 520
        small_pause_ms = 220

        out: list[str] = []
        pos = 0
        chars_since_break = 0
        for index, row in enumerate(rows):
            token = str(row.get("token") or "").strip()
            if not token:
                continue
            take = compact[pos:pos + len(token)]
            if take:
                out.append(take)
                pos += len(take)
                chars_since_break += len(take)
            if index + 1 >= len(rows):
                continue
            nxt = rows[index + 1]
            gap = max(0, int(nxt["start_ms"]) - int(row["start_ms"] if use_start_gap else row["end_ms"]))
            pause_ms = ASREngine._dynamic_pause_threshold(chars_since_break, high_pause_ms, small_pause_ms)
            if pause_ms is not None and gap >= pause_ms:
                out.append("  ")
                chars_since_break = 0
        if pos < len(compact):
            out.append(compact[pos:])
        return "".join(out).strip()

    @staticmethod
    def _clean_boundary_token(token: str) -> str:
        token = str(token or "").strip()
        if not token or re.fullmatch(r"<0x[0-9A-Fa-f]{2}>", token):
            return ""
        return token.replace("\u2581", " ").strip()

    @staticmethod
    def _boundary_pause_events(
        boundary_rows: list[dict],
        small_ms: int = 220,
        high_ms: int = 650,
        start_chars: int = 12,
        full_chars: int = 30,
    ) -> list[dict]:
        timed = [
            (index, row, ASREngine._clean_boundary_token(str(row.get("token") or "")))
            for index, row in enumerate(boundary_rows)
            if ASREngine._clean_boundary_token(str(row.get("token") or ""))
            and row.get("start_ms") is not None
            and row.get("end_ms") is not None
        ]
        if len(timed) < 2:
            return []
        events: list[dict] = []
        chars_since_break = 0
        clean_index = 0
        for prev, cur in zip(timed, timed[1:]):
            _, prev_row, token = prev
            _, cur_row, cur_token = cur
            chars_since_break += max(1, len(re.sub(r"\s+", "", token)))
            end_gap = max(0, int(cur_row["start_ms"]) - int(prev_row["end_ms"]))
            start_gap = max(0, int(cur_row["start_ms"]) - int(prev_row["start_ms"]))
            gap = end_gap if end_gap > 0 else start_gap
            threshold = ASREngine._dynamic_pause_threshold(chars_since_break, high_ms, small_ms, start_chars, full_chars)
            if threshold is not None and gap >= threshold:
                events.append(
                    {
                        "time_ms": int(cur_row["start_ms"]),
                        "gap_ms": gap,
                        "boundary_token_index": clean_index + 1,
                        "token_after": cur_token,
                    }
                )
                chars_since_break = 0
            clean_index += 1
        return events

    @staticmethod
    def _map_boundary_index_to_route_index(boundary_tokens: list[str], route_tokens: list[str], boundary_index: int) -> int | None:
        if boundary_index <= 0:
            return None
        matcher = difflib.SequenceMatcher(None, boundary_tokens, route_tokens, autojunk=False)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if i1 <= boundary_index < i2:
                if tag == "equal":
                    return j1 + (boundary_index - i1)
                if tag == "replace":
                    span = max(1, i2 - i1)
                    ratio = (boundary_index - i1) / span
                    return min(j2, j1 + int(round(ratio * max(1, j2 - j1))))
                if tag == "delete":
                    return j1
            if boundary_index == i2:
                return j2
        return min(len(route_tokens), boundary_index)

    @staticmethod
    def _restore_boundary_spaces(text: str, token_rows: list[dict], boundary_rows: list[dict]) -> str:
        compact = "".join(ch for ch in text or "" if not ch.isspace())
        if not compact:
            return ""
        events = ASREngine._boundary_pause_events(boundary_rows)
        rows = [
            row for row in token_rows
            if row.get("token") and row.get("start_ms") is not None and row.get("end_ms") is not None
        ]
        if not events or len(rows) < 2:
            return compact
        boundary_tokens = [
            ASREngine._clean_boundary_token(str(row.get("token") or ""))
            for row in boundary_rows
            if ASREngine._clean_boundary_token(str(row.get("token") or ""))
            and row.get("start_ms") is not None
            and row.get("end_ms") is not None
        ]
        route_tokens = [str(row.get("token") or "").strip() for row in rows]
        cut_starts: set[int] = set()
        for event in events:
            best = ASREngine._map_boundary_index_to_route_index(
                boundary_tokens,
                route_tokens,
                int(event.get("boundary_token_index") or 0),
            )
            if best is None:
                event_ms = int(event["time_ms"])
                best_distance = None
                for index, row in enumerate(rows):
                    distance = abs(int(row["start_ms"]) - event_ms)
                    if best_distance is None or distance < best_distance:
                        best = index
                        best_distance = distance
            if best is not None and best > 0:
                cut_starts.add(best)

        out: list[str] = []
        pos = 0
        for index, row in enumerate(rows):
            token = str(row.get("token") or "").strip()
            if index in cut_starts and out and not out[-1].endswith("  "):
                out.append("  ")
            take = compact[pos:pos + len(token)]
            if take:
                out.append(take)
                pos += len(take)
        if pos < len(compact):
            out.append(compact[pos:])
        return "".join(out).strip()

    @staticmethod
    def _zh_chars(text: str) -> list[str]:
        return [ch for ch in text or "" if "\u4e00" <= ch <= "\u9fff"]

    @staticmethod
    def _ends_with_chinese_connector(text: str) -> bool:
        text = re.sub(r"\s+", "", text or "")
        if not text:
            return False
        blocked_suffixes = (
            "的", "地", "得", "和", "与", "或", "及", "以及", "还有",
            "但是", "因为", "所以", "如果", "那么", "然后", "而且", "并且",
            "在", "对", "给", "从", "向", "把", "被", "关于", "对于",
            "一个", "这个", "那个", "这些", "那些", "第", "每", "各",
            "进行", "通过", "需要", "可以", "应该", "不是", "就是",
        )
        return any(text.endswith(item) for item in blocked_suffixes)

    @staticmethod
    def _starts_new_chinese_sentence(text: str) -> bool:
        text = re.sub(r"\s+", "", text or "")
        if not text:
            return False
        starters = (
            "我", "我们", "你", "你们", "他", "他们", "她", "她们", "大家",
            "这个", "那个", "这些", "那些", "首先", "然后", "接下来", "另外",
            "所以", "但是", "不过", "如果", "因为", "今天", "现在", "刚才",
        )
        return any(text.startswith(item) for item in starters)

    @staticmethod
    def _has_complete_chinese_clause(text: str) -> bool:
        text = re.sub(r"\s+", "", text or "")
        if len(ASREngine._zh_chars(text)) < 8:
            return False
        if ASREngine._ends_with_chinese_connector(text):
            return False
        predicates = (
            "是", "有", "在", "做", "说", "讲", "看", "听", "用", "把", "被",
            "需要", "可以", "应该", "喜欢", "觉得", "认为", "变成", "进行",
            "完成", "开始", "结束", "学习", "工作", "翻译", "识别",
        )
        return any(word in text for word in predicates)

    @staticmethod
    def _split_long_chinese_sentence(text: str, target_chars: int = 24, hard_chars: int = 34) -> list[str]:
        compact = re.sub(r"\s+", "", text or "")
        if len(ASREngine._zh_chars(compact)) <= hard_chars:
            return [compact] if compact else []
        soft_suffixes = ("啊", "呢", "吧", "吗", "嘛", "了", "的", "是", "对", "好")
        pieces: list[str] = []
        current = compact
        while len(ASREngine._zh_chars(current)) > hard_chars:
            search_start = max(10, target_chars - 8)
            search_end = min(len(current) - 4, hard_chars)
            cut = -1
            for index in range(search_end, search_start - 1, -1):
                left = current[:index]
                if left.endswith(soft_suffixes) and not ASREngine._ends_with_chinese_connector(left):
                    cut = index
                    break
            if cut < 0:
                for index in range(target_chars, search_start - 1, -1):
                    left = current[:index]
                    if not ASREngine._ends_with_chinese_connector(left):
                        cut = index
                        break
            if cut < 0:
                cut = min(hard_chars, len(current))
            pieces.append(current[:cut])
            current = current[cut:]
        if current:
            if pieces and len(ASREngine._zh_chars(current)) < 6:
                pieces[-1] += current
            else:
                pieces.append(current)
        return [p for p in pieces if p]

    @staticmethod
    def _merge_chinese_endpoint_segments(segments: list[dict]) -> list[str]:
        if not segments:
            return []
        merged: list[str] = []
        buffer: list[str] = []
        long_endpoint_pause_ms = 850
        target_chars = 22
        hard_chars = 34

        for index, segment in enumerate(segments):
            text = re.sub(r"\s+", "", str(segment.get("text") or ""))
            if not text:
                continue
            buffer.append(text)
            current = "".join(buffer)
            zh_len = len(ASREngine._zh_chars(current))
            if ASREngine._ends_with_chinese_connector(current):
                continue

            next_text = str(segments[index + 1].get("text") or "") if index + 1 < len(segments) else ""
            trailing_pause_ms = int(segment.get("trailing_pause_ms") or 0)
            is_last = index + 1 >= len(segments)
            should_flush = False
            if is_last:
                should_flush = True
            elif zh_len >= hard_chars:
                should_flush = True
            elif zh_len >= target_chars and trailing_pause_ms >= 450:
                should_flush = True
            elif trailing_pause_ms >= long_endpoint_pause_ms and ASREngine._has_complete_chinese_clause(current):
                should_flush = True
            elif ASREngine._has_complete_chinese_clause(current) and ASREngine._starts_new_chinese_sentence(next_text):
                should_flush = True

            if should_flush:
                merged.extend(ASREngine._split_long_chinese_sentence(current, target_chars=target_chars, hard_chars=hard_chars))
                buffer = []

        if buffer:
            tail = "".join(buffer)
            if tail:
                merged.extend(ASREngine._split_long_chinese_sentence(tail, target_chars=target_chars, hard_chars=hard_chars))
        return merged

    @staticmethod
    def _restore_chinese_endpoint_sentences(text: str, endpoint_segments: list[dict]) -> str:
        source = (text or "").strip()
        compact = re.sub(r"\s+", "", source)
        if not compact:
            return ""
        merged = ASREngine._merge_chinese_endpoint_segments(endpoint_segments)
        if len(merged) < 2:
            return source

        out: list[str] = []
        pos = 0
        for segment in merged:
            seg_len = len(re.sub(r"\s+", "", segment))
            if seg_len <= 0:
                continue
            start = pos
            seen = 0
            while pos < len(source) and seen < seg_len:
                if not source[pos].isspace():
                    seen += 1
                pos += 1
            take = source[start:pos].strip()
            if take:
                out.append(take)
        if pos < len(source):
            tail = source[pos:].strip()
            if out and len(re.sub(r"\s+", "", tail)) < 6:
                out[-1] = (out[-1] + tail).strip()
            else:
                out.append(tail)
        return "  ".join(part for part in out if part).strip()

    @staticmethod
    def _restore_english_boundary_spaces(text: str, boundary_rows: list[dict]) -> str:
        words = (text or "").strip().split()
        if len(words) < 2:
            return (text or "").strip()

        clean_rows = []
        word_index = -1
        for row in boundary_rows:
            raw = str(row.get("token") or "")
            token = ASREngine._clean_boundary_token(raw)
            if not token or row.get("start_ms") is None:
                continue
            if raw.startswith((" ", "\u2581")) or word_index < 0:
                word_index += 1
            clean_rows.append((row, max(0, word_index)))
        if len(clean_rows) < 2:
            return " ".join(words)

        word_starts: list[tuple[int, int]] = []
        seen_words: set[int] = set()
        for row, idx in clean_rows:
            if idx in seen_words:
                continue
            seen_words.add(idx)
            word_starts.append((idx, int(row["start_ms"])))
        if len(word_starts) < 2:
            return " ".join(words)

        gaps = [
            (cur_idx, max(0, cur_ms - prev_ms))
            for (prev_idx, prev_ms), (cur_idx, cur_ms) in zip(word_starts, word_starts[1:])
        ]
        positive = [gap for _, gap in gaps if gap > 0]
        if not positive:
            return " ".join(words)
        median_gap = statistics.median(positive)
        p75_gap = float(np.percentile(positive, 75))
        p95_gap = float(np.percentile(positive, 95))
        iqr_gap = p75_gap - float(np.percentile(positive, 25))
        medium_threshold = max(p95_gap, p75_gap + iqr_gap * 1.5, median_gap * 3.0)

        cut_word_indices: set[int] = set()
        for idx, gap in gaps:
            if gap >= medium_threshold:
                cut = max(1, min(len(words) - 1, int(idx)))
                cut_word_indices.add(cut)
        if not cut_word_indices:
            return " ".join(words)

        chunks: list[list[str]] = []
        start = 0
        for cut in sorted(cut_word_indices):
            if cut <= start:
                continue
            chunks.append(words[start:cut])
            start = cut
        chunks.append(words[start:])

        merged: list[list[str]] = []
        for chunk in chunks:
            if not chunk:
                continue
            compact_len = len("".join(chunk))
            if merged and compact_len < 24:
                merged[-1].extend(chunk)
            else:
                merged.append(chunk)
        if len(merged) >= 2 and len("".join(merged[0])) < 24:
            merged[1] = merged[0] + merged[1]
            merged = merged[1:]
        return "  ".join(" ".join(chunk) for chunk in merged).strip()

    @staticmethod
    def _english_words(text: str) -> list[str]:
        return re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", (text or "").lower())

    @staticmethod
    def _ends_with_english_connector(text: str) -> bool:
        words = ASREngine._english_words(text)
        if not words:
            return False
        blocked = {
            "in", "of", "to", "and", "or", "but", "the", "a", "an", "that",
            "for", "from", "with", "without", "by", "at", "on", "into", "onto",
            "as", "than", "if", "when", "while", "because", "although", "though",
            "through", "over", "under", "between", "among", "about", "before",
            "after", "so", "nor", "yet", "which", "who", "whom", "whose",
        }
        return words[-1] in blocked

    @staticmethod
    def _starts_new_english_sentence(text: str) -> bool:
        words = ASREngine._english_words(text)
        if not words:
            return False
        if words[0] in {"i", "we", "you", "he", "she", "they", "it", "this", "that", "these", "those", "there"}:
            return True
        if len(words) >= 2 and words[0] in {"now", "then", "next", "finally", "also", "so", "but", "and"}:
            return True
        return len(words) >= 3 and words[1] in ASREngine._ENGLISH_VERBS

    _ENGLISH_VERBS = {
        "am", "is", "are", "was", "were", "be", "been", "being",
        "do", "does", "did", "have", "has", "had",
        "can", "could", "will", "would", "shall", "should", "may", "might", "must",
        "go", "goes", "went", "gone", "make", "makes", "made", "take", "takes", "took",
        "get", "gets", "got", "see", "sees", "saw", "say", "says", "said",
        "think", "thinks", "thought", "know", "knows", "knew", "want", "wants", "wanted",
        "need", "needs", "needed", "like", "likes", "liked", "use", "uses", "used",
        "open", "opened", "recognize", "recognized", "start", "starts", "started",
        "finish", "finished", "work", "works", "worked", "learn", "learns", "learned",
        "teach", "teaches", "taught", "speak", "speaks", "spoke", "translate", "translates",
        "translated", "mean", "means", "meant", "look", "looks", "looked",
    }

    @staticmethod
    def _has_complete_english_clause(text: str) -> bool:
        words = ASREngine._english_words(text)
        if len(words) < 5:
            return False
        subjects = {
            "i", "we", "you", "he", "she", "they", "it", "this", "that", "these", "those",
            "there", "people", "students", "teachers", "class", "computer", "system",
        }
        subject_pos = None
        for index, word in enumerate(words[:8]):
            if word in subjects or (index == 0 and word not in ASREngine._ENGLISH_VERBS):
                subject_pos = index
                break
        if subject_pos is None:
            return False
        verb_pos = None
        for index in range(subject_pos + 1, min(len(words), subject_pos + 9)):
            word = words[index]
            if word in ASREngine._ENGLISH_VERBS or word.endswith(("ed", "ing")):
                verb_pos = index
                break
        if verb_pos is None:
            return False
        tail_words = len(words) - verb_pos - 1
        return tail_words >= 2

    @staticmethod
    def _merge_english_endpoint_segments(segments: list[dict]) -> list[str]:
        if not segments:
            return []
        merged: list[str] = []
        buffer: list[str] = []
        buffer_duration = 0
        long_endpoint_pause_ms = 1250

        for index, segment in enumerate(segments):
            text = " ".join(str(segment.get("text") or "").split())
            if not text:
                continue
            buffer.append(text)
            buffer_duration += int(segment.get("duration_ms") or 0)
            current = " ".join(buffer).strip()
            if ASREngine._ends_with_english_connector(current):
                continue

            next_text = str(segments[index + 1].get("text") or "") if index + 1 < len(segments) else ""
            is_last = index + 1 >= len(segments)
            should_flush = False
            trailing_pause_ms = int(segment.get("trailing_pause_ms") or 0)
            if is_last:
                should_flush = True
            elif trailing_pause_ms >= long_endpoint_pause_ms and ASREngine._has_complete_english_clause(current):
                should_flush = True
            elif ASREngine._has_complete_english_clause(current) and ASREngine._starts_new_english_sentence(next_text):
                should_flush = True
            elif buffer_duration >= 10500 and ASREngine._has_complete_english_clause(current):
                should_flush = True

            if should_flush:
                merged.append(current)
                buffer = []
                buffer_duration = 0

        if buffer:
            tail = " ".join(buffer).strip()
            if tail:
                if merged and len(ASREngine._english_words(tail)) < 4:
                    merged[-1] = f"{merged[-1]} {tail}".strip()
                else:
                    merged.append(tail)
        return merged

    @staticmethod
    def _restore_english_endpoint_sentences(text: str, endpoint_segments: list[dict]) -> str:
        words = (text or "").strip().split()
        if len(words) < 2:
            return (text or "").strip()
        merged = ASREngine._merge_english_endpoint_segments(endpoint_segments)
        if len(merged) < 2:
            return " ".join(words)

        cut_word_indices: list[int] = []
        consumed = 0
        for segment in merged[:-1]:
            consumed += len(ASREngine._english_words(segment))
            if 0 < consumed < len(words):
                cut_word_indices.append(consumed)
        if not cut_word_indices:
            return " ".join(words)

        out: list[str] = []
        start = 0
        for cut in cut_word_indices:
            cut = max(start + 1, min(len(words), cut))
            out.append(" ".join(words[start:cut]))
            start = cut
        if start < len(words):
            out.append(" ".join(words[start:]))
        return "  ".join(part for part in out if part).strip()

    @staticmethod
    def _restore_english_pause_spaces(text: str, token_rows: list[dict]) -> str:
        words = (text or "").strip().split()
        if len(words) < 2:
            return (text or "").strip()
        rows = [
            row for row in token_rows
            if row.get("token") and row.get("start_ms") is not None and row.get("end_ms") is not None
        ]
        if len(rows) < 2:
            return " ".join(words)

        gaps = [max(0, int(cur["start_ms"]) - int(prev["end_ms"])) for prev, cur in zip(rows, rows[1:])]
        positive = [gap for gap in gaps if gap > 0]
        if not positive:
            return " ".join(words)
        median_gap = statistics.median(positive)
        high_pause_ms = max(320, int(median_gap * 1.8))
        small_pause_ms = min(high_pause_ms, max(220, int(median_gap * 1.1)))

        out: list[str] = []
        limit = min(len(words), len(rows))
        chars_since_break = 0
        for index in range(limit):
            word = words[index]
            out.append(word)
            chars_since_break += len(re.sub(r"\s+", "", word))
            if index + 1 >= limit:
                continue
            pause_ms = ASREngine._dynamic_pause_threshold(chars_since_break, high_pause_ms, small_pause_ms)
            should_cut = pause_ms is not None and gaps[index] >= pause_ms
            sep = "  " if should_cut else " "
            out.append(sep)
            if should_cut:
                chars_since_break = 0
        if len(words) > limit:
            if out and not out[-1].isspace():
                out.append(" ")
            out.append(" ".join(words[limit:]))
        return "".join(out).strip()

    @staticmethod
    def _merge_phonetic_terms(text: str, terms: list[tuple[str, str]]) -> str:
        out = text or ""
        for _, term in terms:
            if not term or term in out or len(term) < 4:
                continue
            best_start = -1
            best_len = 0
            best_score = 0.0
            length = len(term)
            for start in range(0, max(0, len(out) - length) + 1):
                window = out[start:start + length]
                score = difflib.SequenceMatcher(None, window, term).ratio()
                if score > best_score:
                    best_score = score
                    best_start = start
                    best_len = length
            if best_start >= 0 and best_score >= 0.35:
                out = out[:best_start] + term + out[best_start + best_len:]
        return out

    def correct(self, text, final=False, audio=None, part_audios=None, mode="zh"):
        return (text or "").strip()

    def snapshot(self):
        with self.lock:
            return {
                "initialized": self.initialized,
                "loading": self.loading,
                "error": self.error,
                "punctuatorEnabled": False,
            }

    def close(self) -> None:
        with self.lock:
            bridge = self.phonetic_ime
            self.phonetic_ime = None
            self.recognizer = None
            self.recognizer_en = None
            self.boundary_zh = None
            self.boundary_en = None
            self.initialized = False
            self.loading = False
        if bridge:
            try:
                bridge.close()
            except Exception:
                pass


class ASRFallbackEngine:
    """Two complete ASR engines. Each engine uses the phonetic IME path."""

    def __init__(self, model_dir, en_model_dir=None, hotword_path=None, master_path=None):
        self.engines = [
            ASREngine(model_dir, en_model_dir=en_model_dir, hotword_path=hotword_path, master_path=master_path),
            ASREngine(model_dir, en_model_dir=en_model_dir, hotword_path=hotword_path, master_path=master_path),
        ]
        self.active_index = 0
        self.fail_counts = [0, 0]
        self.lock = threading.RLock()

    @property
    def initialized(self):
        return any(engine.initialized for engine in self.engines)

    @property
    def ready_count(self):
        return sum(1 for engine in self.engines if engine.initialized)

    @property
    def total_count(self):
        return len(self.engines)

    @property
    def fully_initialized(self):
        return self.ready_count == self.total_count

    @property
    def loading(self):
        return any(engine.loading for engine in self.engines)

    @property
    def error(self):
        return "\n".join(engine.error for engine in self.engines if engine.error)

    def init_async(self):
        for engine in self.engines:
            engine.init_async()

    def _healthy_indices(self):
        return [idx for idx, engine in enumerate(self.engines) if engine.initialized]

    def _select_primary(self):
        with self.lock:
            healthy = self._healthy_indices()
            if not healthy:
                return self.active_index
            if self.active_index not in healthy:
                self.active_index = healthy[0]
            primary = self.active_index
            if len(healthy) > 1:
                for candidate in healthy:
                    if candidate != primary:
                        self.active_index = candidate
                        break
            return primary

    def _mark_success(self, idx: int):
        with self.lock:
            self.fail_counts[idx] = 0
            print(f"[ASRFallback] engine {idx + 1} success")

    def _mark_failure(self, idx: int, exc):
        with self.lock:
            self.fail_counts[idx] += 1
            print(f"[ASRFallback] engine {idx + 1} failed {self.fail_counts[idx]} times: {exc}")

    def recognize(self, audio_np, sample_rate=16000):
        primary = self._select_primary()
        attempts = [primary] + [idx for idx in self._healthy_indices() if idx != primary]
        if not attempts:
            raise RuntimeError("ASR fallback engines not initialized")
        last_exc = None
        for idx in attempts:
            try:
                text = self.engines[idx].recognize(audio_np, sample_rate=sample_rate)
                self._mark_success(idx)
                return text
            except Exception as exc:
                last_exc = exc
                self._mark_failure(idx, exc)
        raise RuntimeError(str(last_exc) if last_exc else "ASR failed")

    def recognize_selected(self, audio_np, language: str, sample_rate=16000):
        primary = self._select_primary()
        attempts = [primary] + [idx for idx in self._healthy_indices() if idx != primary]
        if not attempts:
            raise RuntimeError("ASR fallback engines not initialized")
        last_exc = None
        for idx in attempts:
            try:
                text = self.engines[idx].recognize_selected(
                    audio_np,
                    language,
                    sample_rate=sample_rate,
                )
                self._mark_success(idx)
                return text
            except Exception as exc:
                last_exc = exc
                self._mark_failure(idx, exc)
        raise RuntimeError(str(last_exc) if last_exc else "ASR failed")

    def _role_order(self, role_index: int) -> list[int]:
        healthy = self._healthy_indices()
        if role_index not in healthy:
            return healthy
        return [role_index] + [idx for idx in healthy if idx != role_index]

    def recognize_fast(self, audio_np, language: str, sample_rate=16000):
        attempts = self._role_order(0)
        if not attempts:
            raise RuntimeError("ASR fallback engines not initialized")
        last_exc = None
        for idx in attempts:
            try:
                method = getattr(self.engines[idx], "recognize_fast", None)
                if not callable(method):
                    method = self.engines[idx].recognize_selected
                text = method(audio_np, language, sample_rate=sample_rate)
                self._mark_success(idx)
                return text
            except Exception as exc:
                last_exc = exc
                self._mark_failure(idx, exc)
        raise RuntimeError(str(last_exc) if last_exc else "ASR failed")

    def recognize_fast_auto(self, audio_np, sample_rate=16000):
        attempts = self._role_order(0)
        if not attempts:
            raise RuntimeError("ASR fallback engines not initialized")
        last_exc = None
        for idx in attempts:
            try:
                text, language = self.engines[idx].recognize_fast_auto(
                    audio_np,
                    sample_rate=sample_rate,
                )
                self._mark_success(idx)
                return text, language
            except Exception as exc:
                last_exc = exc
                self._mark_failure(idx, exc)
        raise RuntimeError(str(last_exc) if last_exc else "ASR failed")

    def recognize_detailed(self, audio_np, language: str, sample_rate=16000):
        attempts = self._role_order(1)
        if not attempts:
            raise RuntimeError("ASR fallback engines not initialized")
        last_exc = None
        for idx in attempts:
            try:
                text = self.engines[idx].recognize_selected(
                    audio_np,
                    language,
                    sample_rate=sample_rate,
                )
                self._mark_success(idx)
                return text
            except Exception as exc:
                last_exc = exc
                self._mark_failure(idx, exc)
        raise RuntimeError(str(last_exc) if last_exc else "ASR failed")

    def correct(self, *args, **kwargs):
        return self.engines[self._select_primary()].correct(*args, **kwargs)

    def snapshot(self):
        return {
            "initialized": self.initialized,
            "loading": self.loading,
            "activeIndex": self.active_index,
            "mode": "round_robin_fallback",
            "engines": [engine.snapshot() for engine in self.engines],
        }

    def close(self) -> None:
        for engine in self.engines:
            try:
                engine.close()
            except Exception:
                pass


class VoiceRecorder:
    """Microphone recorder with simple VAD and sentence callbacks."""

    def __init__(self, device_index, sample_rate=16000, asr_engine=None,
                 scd_detector=None, noise_reducer=None,
                 on_sentence_callback=None, on_context_reset=None,
                 on_asr_event_callback=None,
                 on_activity_callback=None, noise_level=5.0, mic_gain=1.6,
                 auto_audio_tune=False, suppress_until=0.0,
                 neural_denoise_enabled=False):
        self.device_index = device_index
        self.sample_rate = sample_rate
        self.asr_engine = asr_engine
        self.scd_detector = scd_detector
        self.noise_reducer = noise_reducer
        self.neural_denoise_enabled = bool(neural_denoise_enabled)
        self.on_sentence_callback = on_sentence_callback
        self.on_asr_event_callback = on_asr_event_callback
        self.on_context_reset = on_context_reset
        self.on_activity_callback = on_activity_callback

        self.frame_ms = 32
        self.chunk_size = int(sample_rate * self.frame_ms / 1000)
        self.vad_threshold_fixed = 0.008
        self.noise_floor = 0.001
        self.noise_alpha = 0.95
        self.noise_floor_scale = max(0.0, min(10.0, float(noise_level)))
        self.mic_gain = max(0.5, min(4.0, float(mic_gain)))
        self.auto_audio_tune = bool(auto_audio_tune)
        self.suppress_until = float(suppress_until or 0.0)
        self.min_audio_sec = 0.35
        self.min_stream_audio_sec = 0.75
        self.min_voice_confirm_ms = 320
        self.min_voice_confirm_frames = max(2, int(self.min_voice_confirm_ms / self.frame_ms))
        self.min_effective_voice_ratio = 0.35
        self.min_effective_voice_frames = max(2, int(260 / self.frame_ms))
        self.min_speechiness = 0.28
        self.max_audio_sec = 9.5
        self.max_wait_audio_sec = 12.0
        self.long_sentence_pause_ms = 950
        self.min_text_len = 1
        self.silence_duration = 0.95
        self.stream_sentence_pause_ms = 950
        self.english_stream_sentence_pause_ms = 1250
        self.fast_sentence_pause_ms = 650
        self.short_pause_ms = 120
        self.pre_roll_ms = 300
        self.pre_roll_frames = max(1, int(self.pre_roll_ms / self.frame_ms))
        self.boundary_overlap_ms = 900
        self.offline_correction_delay_sec = 0.9

        self.audio_buf = []
        self.pre_roll_buf = []
        self.silence_frames = 0
        self.speech_frames = 0
        self.voice_confirm_frames = 0
        self.effective_voice_frames = 0
        self.is_speaking = False
        self.running = False
        self.thread = None
        self.asr_thread = None
        self.stream = None
        self.input_channels = 1
        self._total_frames = 0
        self.noise_warmup_frames = 12
        self.pending_scd = False
        self.last_scd_time = 0.0
        self.scd_interval = 2.0
        self._last_auto_tune = 0.0
        self._last_level_emit = 0.0
        self._audio_callback_count = 0
        self._auto_noise_samples = []
        self._auto_speech_samples = []
        self.asr_queue = queue.Queue()
        self.asr_sequence = 0
        self.live_stream = None
        self.live_stream_last_emit = 0.0
        self.live_stream_preview = ""
        self.live_stream_text_updated_at = 0.0
        self.endpoint_hold_ms = 200
        self._pending_live_endpoint_at = 0.0
        self._last_emitted_asr_text = ""
        print(
            f"[VoiceRecorder] VAD frame={self.frame_ms}ms, pre_roll={self.pre_roll_ms}ms, "
            f"confirm={self.min_voice_confirm_ms}ms, gain={self.mic_gain:.1f}x"
        )

    def start(self):
        if self.running:
            return
        self.running = True
        self._init_live_stream()
        self.asr_thread = threading.Thread(target=self._asr_worker_loop, daemon=True)
        self.asr_thread.start()
        self.thread = threading.Thread(target=self._record_loop, daemon=True)
        self.thread.start()
        print("[VoiceRecorder] started")

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=2.0)
        if self.asr_thread:
            self.asr_thread.join(timeout=3.0)
        if self.stream:
            self.stream.stop()
            self.stream.close()
            self.stream = None
        self.live_stream = None
        print("[VoiceRecorder] stopped")

    def _init_live_stream(self) -> None:
        try:
            if adaptive_segmentation_enabled():
                self.live_stream = DualLanguageLiveStreamingEndpointSession(
                    sample_rate=self.sample_rate
                )
            else:
                self.live_stream = LiveStreamingEndpointSession(
                    "zh", sample_rate=self.sample_rate
                )
            self.live_stream_last_emit = 0.0
            self.live_stream_preview = ""
            self.live_stream_text_updated_at = 0.0
            self._pending_live_endpoint_at = 0.0
            print("[VoiceRecorder] live streaming endpoint ready")
        except Exception as exc:
            self.live_stream = None
            print(f"[VoiceRecorder] live streaming endpoint disabled: {exc}")

    def _record_loop(self):
        try:
            import sounddevice as sd
            try:
                info = sd.query_devices(self.device_index, "input")
                self.input_channels = 2 if int(info.get("max_input_channels", 1)) >= 2 else 1
            except Exception:
                self.input_channels = 1
            with sd.InputStream(
                device=self.device_index,
                samplerate=self.sample_rate,
                channels=self.input_channels,
                dtype="float32",
                blocksize=self.chunk_size,
                callback=self._audio_callback,
            ) as stream:
                self.stream = stream
                print(
                    f"[Audio] stream opened: device={self.device_index}, "
                    f"rate={self.sample_rate}, channels={self.input_channels}"
                )
                while self.running:
                    sd.sleep(int(self.frame_ms))
        except Exception as exc:
            print(f"[VoiceRecorder] record loop failed: {exc}")
            self.running = False

    def _audio_callback(self, indata, frames, time_info, status):
        if not self.running:
            return
        self._audio_callback_count += 1
        audio = indata.mean(axis=1).copy() if indata.ndim > 1 and indata.shape[1] >= 2 else indata[:, 0].copy()
        audio = self._apply_input_gain(audio)
        if self._audio_callback_count == 1:
            print(
                f"[Audio] first input block: frames={frames}, "
                f"peak={float(np.max(np.abs(audio))):.6f}"
            )
        self._emit_input_level(audio)
        if self.noise_reducer:
            stream_process = getattr(self.noise_reducer, "process", None)
            if callable(stream_process):
                try:
                    audio = stream_process(audio)
                except Exception:
                    pass
        self._handle_audio_block(audio, time.time())

    def _emit_input_level(self, audio) -> None:
        if not self.on_activity_callback:
            return
        now = time.monotonic()
        if now - self._last_level_emit < 0.08:
            return
        self._last_level_emit = now
        values = np.asarray(audio, dtype=np.float32)
        peak = float(np.max(np.abs(values))) if values.size else 0.0
        rms = float(np.sqrt(np.mean(values ** 2) + 1e-12)) if values.size else 0.0
        self.on_activity_callback(
            {"state": "level", "peak": peak, "rms": rms}
        )

    def _apply_input_gain(self, audio):
        gain = max(0.5, min(4.0, float(getattr(self, "mic_gain", 1.0))))
        audio = np.asarray(audio, dtype=np.float32)
        if abs(gain - 1.0) < 1e-3:
            return audio
        return np.tanh(audio * gain).astype(np.float32, copy=False)

    def _get_vad_threshold(self):
        return max(self.vad_threshold_fixed, self.noise_floor * self.noise_floor_scale)

    def _boundary_overlap_frames(self) -> int:
        return max(1, int(self.boundary_overlap_ms / self.frame_ms))

    def _speechiness_score(self, audio_block: np.ndarray) -> float:
        audio = np.asarray(audio_block, dtype=np.float32)
        if audio.size < 32:
            return 0.0
        audio = audio - float(np.mean(audio))
        rms = float(np.sqrt(np.mean(audio ** 2) + 1e-10))
        if rms < max(self._get_vad_threshold() * 0.65, 0.004):
            return 0.0
        zero_crossing = float(np.mean(np.abs(np.diff(np.signbit(audio)))))
        spectrum = np.abs(np.fft.rfft(audio * np.hanning(len(audio)))) ** 2
        if spectrum.size < 4:
            return 0.0
        freqs = np.fft.rfftfreq(len(audio), 1.0 / self.sample_rate)
        total = float(np.sum(spectrum) + 1e-12)
        voice_band = float(np.sum(spectrum[(freqs >= 90) & (freqs <= 3400)]) / total)
        low_band = float(np.sum(spectrum[freqs < 80]) / total)
        high_band = float(np.sum(spectrum[freqs > 4200]) / total)
        # Human speech usually concentrates in 90-3400 Hz and has moderate
        # zero-crossing. Chair squeaks/bumps tend to be very low, very high,
        # or impulsive broadband.
        score = voice_band
        if zero_crossing < 0.015 or zero_crossing > 0.38:
            score *= 0.55
        if low_band > 0.62 or high_band > 0.42:
            score *= 0.45
        return max(0.0, min(1.0, score))

    def _segment_speechiness_score(self, audio_np: np.ndarray) -> float:
        audio = np.asarray(audio_np, dtype=np.float32)
        frame = self.chunk_size
        if audio.size < frame:
            return self._speechiness_score(audio)
        scores: list[tuple[float, float]] = []
        for start in range(0, len(audio) - frame + 1, frame):
            block = audio[start:start + frame]
            rms = float(np.sqrt(np.mean(block ** 2) + 1e-10))
            if rms >= self._get_vad_threshold():
                scores.append((rms, self._speechiness_score(block)))
        if not scores:
            return 0.0
        scores.sort(reverse=True, key=lambda item: item[0])
        top = [score for _, score in scores[: max(3, len(scores) // 3)]]
        return float(statistics.median(top)) if top else 0.0

    def _update_noise_floor(self, rms):
        if not self.is_speaking:
            self.noise_floor = self.noise_alpha * self.noise_floor + (1 - self.noise_alpha) * rms

    def _auto_tune_audio(self, rms: float, current_time: float) -> None:
        if not self.auto_audio_tune:
            return
        if self.is_speaking:
            self._auto_speech_samples.append(float(rms))
            self._auto_speech_samples = self._auto_speech_samples[-80:]
        else:
            self._auto_noise_samples.append(float(rms))
            self._auto_noise_samples = self._auto_noise_samples[-80:]
        if current_time - self._last_auto_tune < 1.0:
            return
        self._last_auto_tune = current_time

        noise = statistics.median(self._auto_noise_samples) if self._auto_noise_samples else self.noise_floor
        speech = statistics.median(self._auto_speech_samples[-40:]) if self._auto_speech_samples else 0.0

        if noise > 0:
            target_scale = 2.2 if speech and speech / max(noise, 1e-6) < 4.0 else 3.0
            current = float(self.noise_floor_scale)
            self.noise_floor_scale = max(0.8, min(6.5, current * 0.75 + target_scale * 0.25))

        if speech > 0:
            target_peak = 0.18
            target_gain = max(0.8, min(3.5, self.mic_gain * target_peak / max(speech, 1e-5)))
            if speech < 0.06:
                target_gain = min(3.5, max(target_gain, self.mic_gain + 0.2))
            elif speech > 0.28:
                target_gain = max(0.8, min(target_gain, self.mic_gain - 0.2))
            self.mic_gain = max(0.8, min(3.5, self.mic_gain * 0.85 + target_gain * 0.15))

    def _emit_activity(self, state: str, rms: float, threshold: float, confirmed: bool | None = None):
        if not self.on_activity_callback:
            return
        try:
            self.on_activity_callback({
                "state": state,
                "rms": float(rms),
                "threshold": float(threshold),
                "speech_seconds": float(self.speech_frames * self.frame_ms / 1000.0),
                "noise_level": float(self.noise_floor_scale),
                "mic_gain": float(self.mic_gain),
                "auto_audio_tune": bool(self.auto_audio_tune),
                "voice_confirmed": bool(self.is_speaking if confirmed is None else confirmed),
            })
        except Exception:
            pass

    def _emit_partial_text(self, text: str) -> None:
        if not self.on_activity_callback:
            return
        text = (text or "").strip()
        if not text:
            return
        now = time.time()
        if text == self.live_stream_preview and now - self.live_stream_last_emit < 0.25:
            return
        if now - self.live_stream_last_emit < 0.12:
            return
        self.live_stream_preview = text
        self.live_stream_last_emit = now
        self.live_stream_text_updated_at = now
        try:
            self.on_activity_callback({"state": "partial", "text": text})
        except Exception:
            pass

    def _feed_live_stream(self, audio_block: np.ndarray) -> bool:
        if self.live_stream is None or not self.is_speaking:
            return False
        try:
            result = self.live_stream.accept(audio_block, self.sample_rate)
        except Exception as exc:
            print(f"[VoiceRecorder] live stream failed: {exc}")
            self.live_stream = None
            return False
        text = str(result.get("text") or "").strip()
        if text:
            self._emit_partial_text(text)
        if self._pending_live_endpoint_at:
            if time.time() >= self._pending_live_endpoint_at:
                self._pending_live_endpoint_at = 0.0
                self._on_sentence_end(time.time())
                return True
            return False
        if result.get("endpoint"):
            sentence_duration = len(self.audio_buf) * self.chunk_size / self.sample_rate
            trailing_pause_ms = int(result.get("trailing_pause_ms") or 0)
            if (
                sentence_duration >= self.min_stream_audio_sec
                and self._endpoint_text_is_usable(
                    text,
                    sentence_duration,
                    trailing_pause_ms,
                )
            ):
                if self.endpoint_hold_ms > 0:
                    self._pending_live_endpoint_at = (
                        time.time() + self.endpoint_hold_ms / 1000.0
                    )
                    return False
                self._on_sentence_end(time.time())
                return True
        if self._should_submit_stable_partial():
            self._on_sentence_end(time.time())
            return True
        return False

    def _endpoint_text_is_usable(
        self,
        text: str,
        sentence_duration: float = 0.0,
        trailing_pause_ms: int = 0,
    ) -> bool:
        text = (text or "").strip()
        if not text:
            return False
        if self._live_stream_is_english():
            words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text)
            if len(words) < 5:
                return False
            if trailing_pause_ms >= 500:
                return True
            if sentence_duration >= 4.2 and trailing_pause_ms >= 400:
                return self._stable_english_partial_is_complete(text)
            if sentence_duration >= 6.0:
                return self._stable_english_partial_is_complete(text)
            return False
        zh = [ch for ch in text if "\u4e00" <= ch <= "\u9fff"]
        en = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text)
        if len(zh) < 4 and len(en) < 4:
            return False
        if sentence_duration < 3.2:
            return False
        compact = re.sub(r"\s+", "", text)
        incomplete_tails = (
            "会", "能", "要", "将", "长", "短", "翻", "和", "与", "或", "的", "地", "得",
            "因为", "如果", "但是", "然后", "在", "对", "给", "从", "向",
            "把", "被", "进行", "通过", "需要", "可以", "应该", "不是", "就是",
        )
        if trailing_pause_ms >= 650 and not any(
            compact.endswith(item) for item in incomplete_tails
        ):
            return True
        if sentence_duration >= 4.2 and trailing_pause_ms >= 300:
            return self._stable_chinese_partial_is_complete(text)
        if sentence_duration >= 6.0:
            return self._stable_chinese_partial_is_complete(text)
        return False

    def _should_submit_stable_partial(self) -> bool:
        text = (self.live_stream_preview or "").strip()
        if not text or not self.audio_buf:
            return False
        duration = len(self.audio_buf) * self.chunk_size / self.sample_rate
        if duration < self.min_stream_audio_sec:
            return False
        stable_ms = 1200 if self._live_stream_is_english() else 550
        if (time.time() - self.live_stream_text_updated_at) * 1000 < stable_ms:
            return False
        if self._live_stream_is_english():
            return self._stable_english_partial_is_complete(text)
        return self._stable_chinese_partial_is_complete(text)

    @staticmethod
    def _stable_english_partial_is_complete(text: str) -> bool:
        words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text.lower())
        if len(words) < 5:
            return False
        blocked = {
            "in", "of", "to", "and", "or", "but", "the", "a", "an", "that",
            "for", "from", "with", "by", "at", "on", "into", "as", "if",
            "when", "while", "because", "although", "which", "who", "whose",
        }
        if words[-1] in blocked:
            return False
        verbs = {
            "am", "is", "are", "was", "were", "be", "been", "being", "do", "does",
            "did", "have", "has", "had", "can", "could", "will", "would", "should",
            "may", "might", "must", "go", "goes", "went", "make", "made", "take",
            "took", "get", "got", "see", "saw", "say", "said", "think", "know",
            "want", "need", "like", "use", "open", "opened", "born", "given",
        }
        return any(word in verbs or word.endswith(("ed", "ing")) for word in words[1:])

    @staticmethod
    def _stable_chinese_partial_is_complete(text: str) -> bool:
        compact = re.sub(r"\s+", "", text or "")
        zh_len = len([ch for ch in compact if "\u4e00" <= ch <= "\u9fff"])
        if zh_len < 8:
            return False
        blocked = (
            "的", "地", "得", "和", "与", "或", "以及", "还有", "但是", "因为",
            "所以", "如果", "那么", "然后", "在", "对", "给", "从", "向", "把",
            "被", "关于", "对于", "一个", "这个", "那个", "进行", "通过", "需要",
            "可以", "应该", "不是", "就是", "会", "能", "要", "将", "长", "短", "翻",
        )
        if any(compact.endswith(item) for item in blocked):
            return False
        predicates = (
            "是", "有", "在", "做", "说", "讲", "看", "听", "用", "需要", "可以",
            "应该", "喜欢", "觉得", "认为", "变成", "进行", "完成", "开始", "结束",
            "学习", "工作", "翻译", "识别", "检查", "判断", "处理",
        )
        return any(word in compact for word in predicates)

    def _handle_audio_block(self, audio_block, current_time):
        audio_block = np.asarray(audio_block, dtype=np.float32)
        rms = float(np.sqrt(np.mean(audio_block ** 2) + 1e-10))
        self._total_frames += 1
        self._auto_tune_audio(rms, current_time)

        if self._total_frames < self.noise_warmup_frames:
            self._update_noise_floor(rms)
            if not self.is_speaking:
                self.pre_roll_buf.append(audio_block)
                if len(self.pre_roll_buf) > self.pre_roll_frames:
                    self.pre_roll_buf.pop(0)
                return

        threshold = self._get_vad_threshold()
        strong_threshold = max(threshold * 1.35, self.noise_floor * max(self.noise_floor_scale + 1.2, 3.2))
        speechiness = self._speechiness_score(audio_block)
        is_voice_energy = rms > threshold
        is_strong_voice = rms > strong_threshold and speechiness >= self.min_speechiness
        if is_voice_energy:
            if not self.is_speaking:
                self.voice_confirm_frames = self.voice_confirm_frames + 1 if is_strong_voice else max(0, self.voice_confirm_frames - 1)
                self.pre_roll_buf.append(audio_block)
                if len(self.pre_roll_buf) > self.pre_roll_frames:
                    self.pre_roll_buf.pop(0)
                if self.voice_confirm_frames < self.min_voice_confirm_frames:
                    self._emit_activity("listening", rms, threshold, confirmed=False)
                    return
                self.is_speaking = True
                self.audio_buf = list(self.pre_roll_buf)
                self.speech_frames = len(self.audio_buf)
                self.effective_voice_frames = self.voice_confirm_frames
                self._emit_activity("listening", rms, threshold, confirmed=True)
            self.silence_frames = 0
            self.audio_buf.append(audio_block)
            self.speech_frames += 1
            if is_strong_voice:
                self.effective_voice_frames += 1
            self.pre_roll_buf = []
            self._emit_activity("speaking", rms, threshold)
            if self._feed_live_stream(audio_block):
                return

            duration = self.speech_frames * self.frame_ms / 1000.0
            if duration >= self.max_wait_audio_sec:
                self._on_sentence_end(current_time)
            return

        self._update_noise_floor(rms)
        if not self.is_speaking:
            self.voice_confirm_frames = max(0, self.voice_confirm_frames - 1)
        if self.is_speaking:
            self.silence_frames += 1
            silence_ms = self.silence_frames * self.frame_ms
            self.audio_buf.append(audio_block)
            if self._feed_live_stream(audio_block):
                return
            sentence_duration = len(self.audio_buf) * self.chunk_size / self.sample_rate
            if self._should_stream_submit(sentence_duration, silence_ms):
                self._on_sentence_end(current_time)
        else:
            self.pre_roll_buf.append(audio_block)
            if len(self.pre_roll_buf) > self.pre_roll_frames:
                self.pre_roll_buf.pop(0)

    def _should_stream_submit(self, sentence_duration: float, silence_ms: int) -> bool:
        """Fallback only; streaming endpoint is the primary utterance boundary."""
        if sentence_duration < self.min_stream_audio_sec:
            return False
        fallback_pause_ms = self.english_stream_sentence_pause_ms if self._live_stream_is_english() else self.stream_sentence_pause_ms
        if silence_ms >= fallback_pause_ms:
            return True
        if sentence_duration >= self.max_audio_sec and silence_ms >= self.fast_sentence_pause_ms:
            return True
        return sentence_duration >= self.max_wait_audio_sec

    def _live_stream_is_english(self) -> bool:
        return bool(self.live_stream is not None and getattr(self.live_stream, "lang", "") == "en")

    def _on_sentence_end(self, end_time):
        if not self.audio_buf:
            self._reset_sentence()
            return
        audio_np = np.concatenate(self.audio_buf).astype(np.float32)
        duration = len(audio_np) / self.sample_rate
        if duration < self.min_audio_sec:
            self._reset_sentence()
            return
        if not self._has_enough_effective_voice(audio_np, duration):
            print(
                "[VoiceRecorder] dropped low-confidence non-speech segment "
                f"duration={duration:.2f}s effective={self.effective_voice_frames}/{max(1, self.speech_frames)}"
            )
            self._reset_sentence()
            return
        streaming_text = (self.live_stream_preview or "").strip()
        language = str(getattr(self.live_stream, "lang", "") or "")
        self._enqueue_asr_job(
            audio_np,
            duration,
            self.pending_scd,
            streaming_text=streaming_text,
            language=language,
        )
        self.pending_scd = False
        self.pre_roll_buf = list(self.audio_buf[-self._boundary_overlap_frames():])
        if self.live_stream is not None:
            self.live_stream.reset()
            self.live_stream_preview = ""
            self.live_stream_text_updated_at = 0.0
        self._reset_sentence()

    def _has_enough_effective_voice(self, audio_np: np.ndarray, duration: float) -> bool:
        total_frames = max(1, int(self.speech_frames))
        ratio = float(self.effective_voice_frames) / total_frames
        if self.effective_voice_frames < self.min_effective_voice_frames:
            return False
        if ratio < self.min_effective_voice_ratio and duration < 1.6:
            return False
        peak = float(np.max(np.abs(audio_np))) if audio_np.size else 0.0
        rms = float(np.sqrt(np.mean(audio_np ** 2) + 1e-10)) if audio_np.size else 0.0
        threshold = self._get_vad_threshold()
        if peak < max(threshold * 1.8, 0.018) and rms < max(threshold * 1.15, 0.010):
            return False
        if self._segment_speechiness_score(audio_np) < self.min_speechiness * 0.75:
            return False
        return True

    def _enqueue_asr_job(
        self,
        audio_np: np.ndarray,
        duration: float,
        is_new_speaker: bool,
        streaming_text: str = "",
        language: str = "",
    ) -> None:
        self.asr_sequence += 1
        suppress_display = time.time() < float(getattr(self, "suppress_until", 0.0))
        job = {
            "seq": self.asr_sequence,
            "audio": audio_np,
            "duration": duration,
            "is_new_speaker": is_new_speaker,
            "apply_neural_denoise": bool(self.neural_denoise_enabled and self.noise_reducer is not None),
            "boundary_overlap": bool(self._last_emitted_asr_text),
            "suppress_display": suppress_display,
            "streaming_text": str(streaming_text or "").strip(),
            "language": str(language or ""),
        }
        try:
            self.asr_queue.put_nowait(job)
            print(f"[VoiceRecorder] queued ASR segment #{self.asr_sequence}, qsize={self.asr_queue.qsize()}")
        except Exception as exc:
            print(f"[VoiceRecorder] ASR queue enqueue failed for segment #{self.asr_sequence}: {exc}")

    @staticmethod
    def _split_asr_callback_text(text: str) -> list[str]:
        text = (text or "").strip()
        if not text:
            return []
        parts = [part.strip() for part in re.split(r"\s{2,}", text) if part.strip()]
        return parts or [text]

    def _asr_worker_loop(self) -> None:
        while self.running or not self.asr_queue.empty():
            try:
                job = self.asr_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            seq = job.get("seq")
            audio_np = job.get("audio")
            duration = float(job.get("duration") or 0.0)
            is_new_speaker = bool(job.get("is_new_speaker"))
            suppress_display = bool(job.get("suppress_display"))
            language = str(job.get("language") or "")
            try:
                if suppress_display:
                    print(f"[VoiceRecorder] ASR segment #{seq} suppressed during warmup")
                    continue
                if job.get("apply_neural_denoise") and self.noise_reducer:
                    process_segment = getattr(self.noise_reducer, "process_segment", None)
                    if callable(process_segment):
                        try:
                            audio_np = process_segment(audio_np, self.sample_rate)
                        except Exception as exc:
                            print(f"[VoiceRecorder] neural denoise failed for segment #{seq}: {exc}")
                if self.asr_engine:
                    recognize_fast_auto = getattr(
                        self.asr_engine,
                        "recognize_fast_auto",
                        None,
                    )
                    if callable(recognize_fast_auto):
                        try:
                            fast_text, fast_language = recognize_fast_auto(
                                audio_np,
                                self.sample_rate,
                            )
                        except Exception as exc:
                            print(
                                f"[VoiceRecorder] fast ASR failed for segment #{seq}: {exc}"
                            )
                            fast_text, fast_language = "", ""
                        if job.get("boundary_overlap"):
                            fast_text = remove_repeated_boundary_text(
                                self._last_emitted_asr_text,
                                fast_text,
                            )
                        fast_text = str(fast_text or "").strip()
                        if fast_text:
                            language = str(fast_language or language)
                            if self.on_asr_event_callback:
                                self.on_asr_event_callback({
                                    "kind": "provisional",
                                    "utterance_id": seq,
                                    "text": fast_text,
                                    "duration": duration,
                                    "language": language,
                                    "is_new_speaker": is_new_speaker,
                                })
                            time.sleep(
                                max(0.0, float(self.offline_correction_delay_sec))
                            )
                    recognize_selected = getattr(
                        self.asr_engine,
                        "recognize_selected",
                        None,
                    )
                    if language and callable(recognize_selected):
                        original_text = recognize_selected(
                            audio_np,
                            language,
                            self.sample_rate,
                        )
                    else:
                        original_text = self.asr_engine.recognize(
                            audio_np,
                            self.sample_rate,
                        )
                else:
                    original_text = ""
                if job.get("boundary_overlap"):
                    original_text = remove_repeated_boundary_text(
                        self._last_emitted_asr_text,
                        original_text,
                    )
                if self.on_asr_event_callback:
                    if original_text.strip():
                        self.on_asr_event_callback({
                            "kind": "final",
                            "utterance_id": seq,
                            "text": original_text,
                            "duration": duration,
                            "language": language,
                            "is_new_speaker": is_new_speaker,
                        })
                        self._last_emitted_asr_text = original_text
                    else:
                        print(f"[VoiceRecorder] ASR segment #{seq} empty, skipped")
                    continue
                parts = self._split_asr_callback_text(original_text)
                if parts and self.on_sentence_callback:
                    for index, part in enumerate(parts):
                        if len(part.strip()) >= self.min_text_len:
                            self.on_sentence_callback(part, part, audio_np, duration, is_new_speaker and index == 0)
                    self._last_emitted_asr_text = " ".join(parts)
                else:
                    print(f"[VoiceRecorder] ASR segment #{seq} empty, skipped")
            except Exception as exc:
                print(f"[VoiceRecorder] ASR segment #{seq} failed: {exc}")
            finally:
                self.asr_queue.task_done()

    def _reset_sentence(self):
        if self.on_activity_callback:
            try:
                self.on_activity_callback({"state": "idle"})
            except Exception:
                pass
        self.audio_buf = []
        self.silence_frames = 0
        self.speech_frames = 0
        self.voice_confirm_frames = 0
        self.effective_voice_frames = 0
        self.is_speaking = False
        self._pending_live_endpoint_at = 0.0


if __name__ == "__main__":
    print("asr_engine module loaded")
