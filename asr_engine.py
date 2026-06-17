"""ASR runtime wired to the phonetic IME experiment pipeline."""
from __future__ import annotations

import hashlib
import os
import difflib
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

_ASR_RUNTIME_CACHE_LOCK = threading.RLock()


def tempfile_dir() -> str:
    return os.environ.get("TEMP") or os.environ.get("TMP") or str(Path.home())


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
            self.phonetic_ime = PhoneticIMEBridge.shared()
            self.phonetic_ime.init()

            with self.lock:
                self.initialized = True
                self.loading = False
                self.error = ""
            route_mode = "dual" if self.recognizer_en else "single"
            print(f"[ASREngine] initialized: route={route_mode}, phonetic_ime=True")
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
        with ThreadPoolExecutor(max_workers=2) as pool:
            route_future = pool.submit(self._run_recognizer_with_tokens, self.recognizer, audio, sample_rate) if self.recognizer else None
            english_future = pool.submit(self._run_recognizer, self.recognizer_en, audio, sample_rate) if self.recognizer_en else None

            route_result = route_future.result() if route_future else {"text": "", "tokens": []}
            route_text = str(route_result.get("text") or "").strip()
            english_text = ""
            if english_future is not None:
                english_text = self.english_normalizer.normalize(english_future.result()).strip()

        if english_text and self._en_ratio(route_text) >= 0.85:
            return english_text
        phonetic_text = self.phonetic_ime.decode(audio, sample_rate, mode="mixed")
        base_text = route_text
        if not base_text:
            return phonetic_text or route_text
        merged = self._merge_phonetic_terms(base_text, self.phonetic_ime.extract_phonetic_terms(audio, sample_rate, mode="mixed"))
        return self._restore_pause_spaces(merged, route_result.get("tokens") or [])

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
        pause_ms = 680 if not use_start_gap else 520

        out: list[str] = []
        pos = 0
        for index, row in enumerate(rows):
            token = str(row.get("token") or "").strip()
            if not token:
                continue
            take = compact[pos:pos + len(token)]
            if take:
                out.append(take)
                pos += len(take)
            if index + 1 >= len(rows):
                continue
            nxt = rows[index + 1]
            gap = max(0, int(nxt["start_ms"]) - int(row["start_ms"] if use_start_gap else row["end_ms"]))
            if gap >= pause_ms:
                out.append(" ")
        if pos < len(compact):
            out.append(compact[pos:])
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


class VoiceRecorder:
    """Microphone recorder with simple VAD and sentence callbacks."""

    def __init__(self, device_index, sample_rate=16000, asr_engine=None,
                 scd_detector=None, noise_reducer=None,
                 on_sentence_callback=None, on_context_reset=None,
                 on_activity_callback=None, noise_level=5.0, mic_gain=1.6,
                 auto_audio_tune=False):
        self.device_index = device_index
        self.sample_rate = sample_rate
        self.asr_engine = asr_engine
        self.scd_detector = scd_detector
        self.noise_reducer = noise_reducer
        self.on_sentence_callback = on_sentence_callback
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
        self.min_audio_sec = 0.45
        self.max_audio_sec = 8.0
        self.max_wait_audio_sec = 18.0
        self.long_sentence_pause_ms = 320
        self.min_text_len = 1
        self.silence_duration = 0.65
        self.short_pause_ms = 180
        self.pre_roll_ms = 300
        self.pre_roll_frames = max(1, int(self.pre_roll_ms / self.frame_ms))

        self.audio_buf = []
        self.pre_roll_buf = []
        self.silence_frames = 0
        self.speech_frames = 0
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
        self._auto_noise_samples = []
        self._auto_speech_samples = []
        self.asr_queue = queue.Queue()
        self.asr_sequence = 0
        print(f"[VoiceRecorder] VAD frame={self.frame_ms}ms, pre_roll={self.pre_roll_ms}ms, gain={self.mic_gain:.1f}x")

    def start(self):
        if self.running:
            return
        self.running = True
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
        print("[VoiceRecorder] stopped")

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
                while self.running:
                    sd.sleep(int(self.frame_ms))
        except Exception as exc:
            print(f"[VoiceRecorder] record loop failed: {exc}")
            self.running = False

    def _audio_callback(self, indata, frames, time_info, status):
        if not self.running:
            return
        audio = indata.mean(axis=1).copy() if indata.ndim > 1 and indata.shape[1] >= 2 else indata[:, 0].copy()
        audio = self._apply_input_gain(audio)
        if self.noise_reducer:
            try:
                audio = self.noise_reducer.process(audio)
            except Exception:
                pass
        self._handle_audio_block(audio, time.time())

    def _apply_input_gain(self, audio):
        gain = max(0.5, min(4.0, float(getattr(self, "mic_gain", 1.0))))
        audio = np.asarray(audio, dtype=np.float32)
        if abs(gain - 1.0) < 1e-3:
            return audio
        return np.tanh(audio * gain).astype(np.float32, copy=False)

    def _get_vad_threshold(self):
        return max(self.vad_threshold_fixed, self.noise_floor * self.noise_floor_scale)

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

    def _emit_activity(self, state: str, rms: float, threshold: float):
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
            })
        except Exception:
            pass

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
        if rms > threshold:
            if not self.is_speaking:
                self.is_speaking = True
                self.audio_buf = list(self.pre_roll_buf)
                self.speech_frames = len(self.audio_buf)
                self._emit_activity("listening", rms, threshold)
            self.silence_frames = 0
            self.audio_buf.append(audio_block)
            self.speech_frames += 1
            self.pre_roll_buf = []
            self._emit_activity("speaking", rms, threshold)

            duration = self.speech_frames * self.frame_ms / 1000.0
            if duration >= self.max_wait_audio_sec:
                self._on_sentence_end(current_time)
            return

        self._update_noise_floor(rms)
        if self.is_speaking:
            self.silence_frames += 1
            silence_ms = self.silence_frames * self.frame_ms
            self.audio_buf.append(audio_block)
            sentence_duration = len(self.audio_buf) * self.chunk_size / self.sample_rate
            if sentence_duration >= self.max_audio_sec and silence_ms >= self.long_sentence_pause_ms:
                self._on_sentence_end(current_time)
            elif silence_ms / 1000.0 >= self.silence_duration:
                self._on_sentence_end(current_time)
        else:
            self.pre_roll_buf.append(audio_block)
            if len(self.pre_roll_buf) > self.pre_roll_frames:
                self.pre_roll_buf.pop(0)

    def _on_sentence_end(self, end_time):
        if not self.audio_buf:
            self._reset_sentence()
            return
        audio_np = np.concatenate(self.audio_buf).astype(np.float32)
        duration = len(audio_np) / self.sample_rate
        if duration < self.min_audio_sec:
            self._reset_sentence()
            return
        self._enqueue_asr_job(audio_np, duration, self.pending_scd)
        self.pending_scd = False
        self.pre_roll_buf = list(self.audio_buf[-max(1, int(self.short_pause_ms / self.frame_ms)):])
        self._reset_sentence()

    def _enqueue_asr_job(self, audio_np: np.ndarray, duration: float, is_new_speaker: bool) -> None:
        self.asr_sequence += 1
        job = {
            "seq": self.asr_sequence,
            "audio": audio_np,
            "duration": duration,
            "is_new_speaker": is_new_speaker,
        }
        try:
            self.asr_queue.put_nowait(job)
            print(f"[VoiceRecorder] queued ASR segment #{self.asr_sequence}, qsize={self.asr_queue.qsize()}")
        except Exception as exc:
            print(f"[VoiceRecorder] ASR queue enqueue failed for segment #{self.asr_sequence}: {exc}")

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
            try:
                if self.asr_engine:
                    original_text = self.asr_engine.recognize(audio_np, self.sample_rate)
                else:
                    original_text = ""
                if len((original_text or "").strip()) >= self.min_text_len and self.on_sentence_callback:
                    self.on_sentence_callback(original_text, original_text, audio_np, duration, is_new_speaker)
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
        self.is_speaking = False


if __name__ == "__main__":
    print("asr_engine module loaded")
