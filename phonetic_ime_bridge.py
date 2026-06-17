from __future__ import annotations

import sys
import os
import subprocess
import threading
import re
import statistics
from pathlib import Path

import jieba
import numpy as np
from pypinyin import Style, pinyin

from app_paths import APP_DIR, MODELS_DIR
from asr_postprocess import DictValidator


PHONETIC_ROOT = APP_DIR / "runtime" / "phonetic_ime"
PHONETIC_SCRIPTS = PHONETIC_ROOT / "scripts"
PHONETIC_MODEL = PHONETIC_ROOT / "models" / "sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20"
if not PHONETIC_MODEL.exists():
    PHONETIC_MODEL = MODELS_DIR / "sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20"

if str(PHONETIC_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(PHONETIC_SCRIPTS))


class PhoneticIMEBridge:
    """Thin runtime bridge to the proven phonetic_ime experiment.

    This bridge mirrors the phonetic_ime experiment: audio is decoded into
    phonetic-layer tokens, pause boundaries build a Rime query, and the trained
    wangcai_master_strict_trained schema returns text.
    """

    _shared_instance: "PhoneticIMEBridge | None" = None
    _shared_lock = threading.RLock()

    @classmethod
    def shared(cls) -> "PhoneticIMEBridge":
        with cls._shared_lock:
            if cls._shared_instance is None:
                cls._shared_instance = cls()
            return cls._shared_instance

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self._ready = False
        self._adapter = None
        self._phonetic_recognizer = None
        self._rime_proc = None
        self._dict_validator = DictValidator()
        self._rime_codes: set[str] | None = None

    def available(self) -> bool:
        required = [
            PHONETIC_MODEL / "tokens.txt",
            PHONETIC_MODEL / "encoder-epoch-13-avg-2-chunk-16-left-64.int8.onnx",
            PHONETIC_MODEL / "decoder-epoch-13-avg-2-chunk-16-left-64.onnx",
            PHONETIC_MODEL / "joiner-epoch-13-avg-2-chunk-16-left-64.int8.onnx",
            PHONETIC_ROOT / "runtime" / "probe" / "rime_server.exe",
        ]
        return all(path.exists() for path in required)

    def init(self) -> None:
        if self._ready:
            return
        if not self.available():
            raise FileNotFoundError("phonetic_ime runtime is incomplete")
        import audio_phonetic_rime_probe as rime_probe
        import english_hallelujah_decode as en_decode
        import export_phonetic_layer

        root = PHONETIC_ROOT
        export_phonetic_layer.ROOT = root
        export_phonetic_layer.DEFAULT_MODEL = PHONETIC_MODEL

        rime_probe.ROOT = root
        rime_probe.DEFAULT_MODEL = PHONETIC_MODEL
        rime_probe.SERVER = root / "runtime" / "probe" / "rime_server.exe"
        rime_probe.USER_DIR = root / "runtime" / "rime_user"
        rime_probe.SHARED_DIR = root / "runtime" / "rime_shared"
        rime_probe.STAGING_DIR = rime_probe.USER_DIR / "build"

        en_decode.ROOT = root
        en_decode.HALLELUJAH_PY = root / "external" / "Hallelujah-Windows-master" / "python"
        en_decode.HALLELUJAH_IM = en_decode.HALLELUJAH_PY / "input_methods" / "hallelujah"
        en_decode.HALLELUJAH_DB = en_decode.HALLELUJAH_IM / "dict" / "words_with_frequency_and_translation_and_ipa.sqlite3"
        en_decode.HALLELUJAH_NGRAM_DB = root / "external" / "hallelujahIM-master" / "dictionary" / "words_with_frequency_and_translation_and_ipa.sqlite3"
        en_decode.HALLELUJAH_FUZZY = en_decode.HALLELUJAH_IM / "dict" / "fuzzy_soundex_encoded_words.json"
        en_decode.OBSERVED_EN_VARIANTS = root / "data" / "english_observed_variants.tsv"
        en_decode.EXACT_EN_UTTERANCES = root / "data" / "english_exact_utterances.tsv"
        en_decode.TRAINING_DIR = root / "data" / "training_sentences"
        en_decode.BUILTIN_EN_TRANSCRIPT = PHONETIC_MODEL / "test_wavs" / "en_trans.txt"
        en_decode.DEFAULT_MODEL = PHONETIC_MODEL
        self._adapter = en_decode.HallelujahAdapter()
        self._phonetic_recognizer = export_phonetic_layer.make_recognizer(PHONETIC_MODEL)
        self._rime_proc = self._start_rime_server(rime_probe, "wangcai_master_strict_trained")
        self._ready = True

    def close(self) -> None:
        with self.lock:
            proc = self._rime_proc
            self._rime_proc = None
            if proc and proc.poll() is None:
                try:
                    if proc.stdin:
                        proc.stdin.write("__quit__\n")
                        proc.stdin.flush()
                    proc.wait(timeout=3)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass

    def _start_rime_server(self, rime_probe, schema: str):
        startupinfo = None
        creationflags = 0
        if os.name == "nt":
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            startupinfo.wShowWindow = subprocess.SW_HIDE
            creationflags = subprocess.CREATE_NO_WINDOW
        return subprocess.Popen(
            [
                str(rime_probe.SERVER),
                str(rime_probe.USER_DIR),
                str(rime_probe.SHARED_DIR),
                str(rime_probe.STAGING_DIR),
                schema,
            ],
            cwd=str(PHONETIC_ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            env={"PATH": rime_probe.env_path()},
            startupinfo=startupinfo,
            creationflags=creationflags,
        )

    def _decode_rime_sentences(self, rime_probe, sentences: list[str]) -> list[tuple[str, str]]:
        if not sentences:
            return []
        if not self._rime_proc or self._rime_proc.poll() is not None:
            self._rime_proc = self._start_rime_server(rime_probe, "wangcai_master_strict_trained")
        proc = self._rime_proc
        assert proc and proc.stdin and proc.stdout
        decoded: list[tuple[str, str]] = []
        for query in sentences:
            proc.stdin.write(query + "\n")
            proc.stdin.flush()
            decoded.append((query, proc.stdout.readline().rstrip("\n")))
        return decoded

    def _load_rime_codes(self) -> set[str]:
        if self._rime_codes is not None:
            return self._rime_codes
        codes: set[str] = set()
        dict_path = PHONETIC_ROOT / "runtime" / "rime_shared" / "wangcai_master_strict_trained.dict.yaml"
        if not dict_path.exists():
            dict_path = PHONETIC_ROOT / "schemas" / "wangcai_master_strict_trained.dict.yaml"
        try:
            with dict_path.open("r", encoding="utf-8", errors="ignore") as fh:
                for raw in fh:
                    if "\t" not in raw or raw.startswith("#") or raw.startswith("---") or raw.startswith("..."):
                        continue
                    parts = raw.rstrip("\n").split("\t")
                    if len(parts) >= 2 and parts[1]:
                        codes.add(parts[1].replace(" ", "").lower())
        except Exception:
            codes = set()
        self._rime_codes = codes
        return codes

    @staticmethod
    def _detone_code(code: str) -> str:
        return re.sub(r"\d", "", code or "")

    def _prefer_exact_tone_or_detone(self, code: str) -> str:
        clean = (code or "").replace(" ", "").lower()
        if not clean or not re.search(r"\d", clean):
            return clean
        return clean if clean in self._load_rime_codes() else self._detone_code(clean)

    def _phonetic_group_to_query_parts(self, group: list[str]) -> list[str]:
        syllables = [str(item or "").replace(" ", "").lower() for item in group if item]
        if len(syllables) <= 4:
            return [self._prefer_exact_tone_or_detone("".join(syllables))] if syllables else []

        codes = self._load_rime_codes()
        dp: list[list[str] | None] = [None] * (len(syllables) + 1)
        dp[len(syllables)] = []
        for i in range(len(syllables) - 1, -1, -1):
            best: list[str] | None = None
            for length in range(min(4, len(syllables) - i), 0, -1):
                candidate = "".join(syllables[i:i + length])
                chosen = ""
                if candidate in codes:
                    chosen = candidate
                else:
                    detoned = self._detone_code(candidate)
                    if length >= 4 and detoned in codes:
                        chosen = detoned
                    elif length == 1:
                        chosen = self._prefer_exact_tone_or_detone(candidate)
                tail = dp[i + length]
                if chosen and tail is not None:
                    best = [chosen] + tail
                    break
            dp[i] = best
        return dp[0] or [self._prefer_exact_tone_or_detone("".join(syllables))]

    def extract_phonetic_terms(self, audio_np: np.ndarray, sample_rate: int = 16000, mode: str = "mixed") -> list[tuple[str, str]]:
        self.init()
        import audio_phonetic_rime_probe as rime_probe

        with self.lock:
            data = self._export_phonetic_from_memory(audio_np, sample_rate)
            profile = rime_probe.PROFILES.get(mode, rime_probe.PROFILES["mixed"])
            queries = self._sentence_queries_from_phonetic_rows(data["units"], profile)
            terms = sorted(
                {
                    part
                    for query in queries
                    for part in query.split("'")
                    if len(part) >= 8 and not re.search(r"\d", part)
                },
                key=len,
                reverse=True,
            )
            decoded = self._decode_rime_sentences(rime_probe, terms)
            return [(query, text) for query, text in decoded if text]

    @staticmethod
    def _text_token_to_code(token: str) -> str:
        token = (token or "").strip()
        if not token:
            return ""
        token = token.replace("@@ ", "").replace("@@", "")
        if re.fullmatch(r"[A-Za-z0-9+#.-]+", token):
            return token.lower()
        if re.fullmatch(r"[\u4e00-\u9fff]+", token):
            parts: list[str] = []
            for item in pinyin(
                token,
                style=Style.TONE3,
                heteronym=False,
                neutral_tone_with_five=False,
                errors=lambda value: [value],
            ):
                if item:
                    parts.append(str(item[0]).replace("u:", "v").lower())
            return "".join(parts)
        return ""

    @staticmethod
    def _is_lockable_ascii(text: str) -> bool:
        if not re.fullmatch(r"[A-Za-z0-9+#.-]+", text or ""):
            return False
        return any(ch.isupper() for ch in text) or len(text) >= 3

    def _lockable_words(self, text: str) -> list[tuple[str, str]]:
        locks: list[tuple[str, str]] = []
        i = 0
        max_len = 12
        while i < len(text):
            ch = text[i]
            if ch.isspace():
                i += 1
                continue
            ascii_match = re.match(r"[A-Za-z0-9+#.-]+", text[i:])
            if ascii_match:
                word = ascii_match.group(0)
                if self._is_lockable_ascii(word):
                    code = self._text_token_to_code(word)
                    if code:
                        locks.append((word, code))
                i += len(word)
                continue
            best = ""
            if "\u4e00" <= ch <= "\u9fff":
                for length in range(min(max_len, len(text) - i), 1, -1):
                    candidate = text[i:i + length]
                    if not re.fullmatch(r"[\u4e00-\u9fff]+", candidate):
                        continue
                    if self._dict_validator.contains(candidate):
                        entry = self._dict_validator._dict.get(candidate, {})
                        freq = entry.get("freq", 0) if isinstance(entry, dict) else 0
                        if len(candidate) >= 3 or int(freq or 0) >= 2000:
                            best = candidate
                            break
                if best:
                    code = self._text_token_to_code(best)
                    if code:
                        locks.append((best, code))
                    i += len(best)
                    continue
            i += 1
        return locks

    def _decoded_units(self, text: str) -> list[dict]:
        units: list[dict] = []
        i = 0
        while i < len(text):
            ch = text[i]
            ascii_match = re.match(r"[A-Za-z0-9+#.-]+", text[i:])
            if ascii_match:
                word = ascii_match.group(0)
                units.append({"start": i, "end": i + len(word), "code": word.lower()})
                i += len(word)
                continue
            code = self._text_token_to_code(ch)
            if code:
                units.append({"start": i, "end": i + 1, "code": code})
            i += 1
        return units

    def _restore_locked_words(self, decoded: str, locks: list[tuple[str, str]]) -> str:
        if not decoded or not locks:
            return decoded
        out = decoded
        for word, code in locks:
            if not word or not code or word in out:
                continue
            units = self._decoded_units(out)
            replaced = False
            for start_idx in range(len(units)):
                merged = ""
                for end_idx in range(start_idx, min(len(units), start_idx + len(code) + 1)):
                    merged += units[end_idx]["code"]
                    if merged == code:
                        start = units[start_idx]["start"]
                        end = units[end_idx]["end"]
                        out = out[:start] + word + out[end:]
                        replaced = True
                        break
                    if len(merged) >= len(code):
                        break
                if replaced:
                    break
        return out

    @staticmethod
    def _clean_text_token(token: str) -> str:
        return (token or "").strip().replace("@@ ", "").replace("@@", "")

    @staticmethod
    def _is_chinese_text(text: str) -> bool:
        return bool(text) and bool(re.fullmatch(r"[\u4e00-\u9fff]+", text))

    @staticmethod
    def _is_ascii_text(text: str) -> bool:
        return bool(text) and bool(re.fullmatch(r"[A-Za-z0-9+#.-]+", text))

    def _dict_contains(self, text: str) -> bool:
        return bool(text) and self._dict_validator.contains(text)

    def _split_chinese_block(self, text: str) -> list[str]:
        if not text or len(text) <= 1 or self._dict_contains(text):
            return [text] if text else []

        jieba_parts = [part for part in jieba.cut(text, HMM=False) if part]
        if (
            len(jieba_parts) > 1
            and all(len(part) == 1 or self._dict_contains(part) for part in jieba_parts)
            and not any(len(part) == 1 and i > 0 and len(jieba_parts[i - 1]) >= 3 for i, part in enumerate(jieba_parts))
        ):
            return jieba_parts

        max_len = min(12, len(text))
        dp: list[tuple[int, int, int, list[str]] | None] = [None] * (len(text) + 1)
        dp[len(text)] = (0, 0, 0, [])
        for i in range(len(text) - 1, -1, -1):
            best: tuple[int, int, int, list[str]] | None = None
            for length in range(min(max_len, len(text) - i), 0, -1):
                part = text[i:i + length]
                if length > 1 and not self._dict_contains(part):
                    continue
                tail = dp[i + length]
                if tail is None:
                    continue
                tail_unknown, tail_count, tail_neg_len, tail_parts = tail
                unknown = tail_unknown + (1 if length == 1 and not self._dict_contains(part) else 0)
                score = (unknown, tail_count + 1, tail_neg_len - length, [part] + tail_parts)
                if best is None or score[:3] < best[:3]:
                    best = score
            dp[i] = best

        if dp[0] is not None:
            return dp[0][3]

        if jieba_parts and all(len(part) == 1 or self._dict_contains(part) for part in jieba_parts):
            return jieba_parts
        return list(text)

    def _split_text_block_for_rime(self, text: str) -> list[str]:
        parts: list[str] = []
        i = 0
        while i < len(text):
            ascii_match = re.match(r"[A-Za-z0-9+#.-]+", text[i:])
            if ascii_match:
                parts.append(ascii_match.group(0))
                i += len(ascii_match.group(0))
                continue
            if "\u4e00" <= text[i] <= "\u9fff":
                j = i + 1
                while j < len(text) and "\u4e00" <= text[j] <= "\u9fff":
                    j += 1
                parts.extend(self._split_chinese_block(text[i:j]))
                i = j
                continue
            i += 1
        return parts

    @staticmethod
    def _effective_gaps(rows: list[dict], profile) -> tuple[list[int], bool, int]:
        if len(rows) < 2:
            return [], False, profile.small_pause_ms
        end_gaps = [max(0, int(cur["start_ms"]) - int(prev["end_ms"])) for prev, cur in zip(rows, rows[1:])]
        start_gaps = [max(0, int(cur["start_ms"]) - int(prev["start_ms"])) for prev, cur in zip(rows, rows[1:])]
        use_start_gap = bool(start_gaps) and max(end_gaps or [0]) == 0
        gaps = start_gaps if use_start_gap else end_gaps
        small_pause_ms = profile.small_pause_ms
        if use_start_gap and len(rows) >= 18 and gaps:
            small_pause_ms = max(160, int(statistics.median(gaps) * 1.5))
        elif len(rows) >= 18 and gaps and not any(gap >= profile.small_pause_ms for gap in gaps):
            small_pause_ms = max(160, int(statistics.median(gaps) * 1.5))
        return gaps, use_start_gap, small_pause_ms

    def _sentence_queries_from_text_rows(self, rows: list[dict], profile) -> list[str]:
        if not rows:
            return []
        _, use_start_gap, small_pause_ms = self._effective_gaps(rows, profile)
        sentences: list[list[str]] = [[]]
        current_group = self._clean_text_token(str(rows[0]["token"]))
        for prev, cur in zip(rows, rows[1:]):
            token = self._clean_text_token(str(cur["token"]))
            boundary_gap = max(0, int(cur["start_ms"]) - int(prev["end_ms"]))
            gap = max(0, int(cur["start_ms"]) - int(prev["start_ms"] if use_start_gap else prev["end_ms"]))
            if boundary_gap >= profile.sentence_pause_ms:
                if current_group:
                    sentences[-1].extend(self._split_text_block_for_rime(current_group))
                sentences.append([])
                current_group = token
            elif gap >= small_pause_ms:
                if current_group:
                    sentences[-1].extend(self._split_text_block_for_rime(current_group))
                current_group = token
            else:
                current_group += token
        if current_group:
            sentences[-1].extend(self._split_text_block_for_rime(current_group))

        queries: list[str] = []
        for groups in sentences:
            codes = [self._text_token_to_code(group) for group in groups]
            query = "'".join(code for code in codes if code)
            if query:
                queries.append(query)
        return queries

    def _sentence_queries_from_phonetic_rows(self, rows: list[dict], profile) -> list[str]:
        timed = [
            {
                "token": str(row.get("token") or "").strip().lower(),
                "start_ms": int(row.get("start_ms")),
                "end_ms": int(row.get("end_ms")),
            }
            for row in rows
            if row.get("token") and row.get("start_ms") is not None and row.get("end_ms") is not None
        ]
        if not timed:
            return []
        _, use_start_gap, small_pause_ms = self._effective_gaps(timed, profile)
        sentences: list[list[str]] = [[]]
        current_group = [timed[0]["token"]]
        for prev, cur in zip(timed, timed[1:]):
            token = cur["token"]
            boundary_gap = max(0, int(cur["start_ms"]) - int(prev["end_ms"]))
            gap = max(0, int(cur["start_ms"]) - int(prev["start_ms"] if use_start_gap else prev["end_ms"]))
            if boundary_gap >= profile.sentence_pause_ms:
                if current_group:
                    sentences[-1].extend(self._phonetic_group_to_query_parts(current_group))
                sentences.append([])
                current_group = [token]
            elif gap >= small_pause_ms:
                if current_group:
                    sentences[-1].extend(self._phonetic_group_to_query_parts(current_group))
                current_group = [token]
            else:
                current_group.append(token)
        if current_group:
            sentences[-1].extend(self._phonetic_group_to_query_parts(current_group))
        return ["'".join(group for group in groups if group) for groups in sentences if groups]

    def decode_paraformer_tokens(self, token_rows: list[dict], mode: str = "mixed") -> str:
        self.init()
        import audio_phonetic_rime_probe as rime_probe

        rows: list[dict] = []
        source_text_parts: list[str] = []
        for row in token_rows:
            token = self._clean_text_token(str(row.get("token") or ""))
            source_text_parts.append(token)
            code = self._text_token_to_code(token)
            start = row.get("start_ms")
            end = row.get("end_ms")
            if code and start is not None:
                if end is None:
                    end = int(start) + 80
                rows.append({"token": token, "start_ms": int(start), "end_ms": int(end)})
        if not rows:
            return ""
        locks = self._lockable_words("".join(source_text_parts))

        profile = rime_probe.PROFILES.get(mode, rime_probe.PROFILES["mixed"])
        with self.lock:
            sentences = self._sentence_queries_from_text_rows(rows, profile)
            decoded = self._decode_rime_sentences(rime_probe, sentences)
            if any(not text for _, text in decoded):
                fallback_sentences = [re.sub(r"\d", "", sentence) for sentence in sentences]
                fallback_decoded = self._decode_rime_sentences(rime_probe, fallback_sentences)
                decoded = [
                    original if original[1] else fallback
                    for original, fallback in zip(decoded, fallback_decoded)
                ]
            text = " ".join(text for _, text in decoded if text).strip()
            return self._restore_locked_words(text, locks)

    def _export_phonetic_from_memory(self, audio_np: np.ndarray, sample_rate: int) -> dict:
        import export_phonetic_layer

        rec = self._phonetic_recognizer
        if rec is None:
            raise RuntimeError("phonetic recognizer is not initialized")
        audio = np.asarray(audio_np, dtype=np.float32)
        if sample_rate != 16000:
            audio = export_phonetic_layer.librosa.resample(audio, orig_sr=sample_rate, target_sr=16000)
            sample_rate = 16000
        stream = rec.create_stream()
        stream.accept_waveform(sample_rate, audio)
        stream.input_finished()
        while rec.is_ready(stream):
            rec.decode_stream(stream)
        tokens = list(rec.tokens(stream) or [])
        timestamps = list(rec.timestamps(stream) or [])
        units = export_phonetic_layer.normalize_units(tokens, timestamps)
        return {
            "audio": "<memory>",
            "model": str(PHONETIC_MODEL),
            "raw": rec.get_result(stream),
            "raw_tokens": tokens,
            "raw_timestamps": timestamps,
            "units": units,
        }

    @staticmethod
    def _is_pure_english(rows: list[dict]) -> bool:
        valid = [row for row in rows if row.get("token")]
        if not valid:
            return False
        en = sum(1 for row in valid if str(row.get("lang")) == "en")
        return en == len(valid)

    @staticmethod
    def _english_rows(rows: list[dict]) -> list[dict]:
        return [row for row in rows if str(row.get("lang")) == "en"]

    def decode(self, audio_np: np.ndarray, sample_rate: int = 16000, mode: str = "mixed") -> str:
        self.init()
        import audio_phonetic_rime_probe as rime_probe
        import english_hallelujah_decode as en_decode

        with self.lock:
            data = self._export_phonetic_from_memory(audio_np, sample_rate)
            units = rime_probe.rows_to_units(data["units"])
            if self._is_pure_english(data["units"]):
                english_rows = self._english_rows(data["units"])
                whole_query = " ".join(en_decode.rows_to_codes(english_rows))
                exact_text = en_decode.decode_exact_query(whole_query, self._adapter)
                if exact_text:
                    return exact_text.strip()
                sentences = rime_probe.segment_english_units(rime_probe.rows_to_units(english_rows), rime_probe.PROFILES["en"])
                if not sentences:
                    sentences = [whole_query]
                return en_decode.decode_queries(sentences, self._adapter).strip()
            profile = rime_probe.PROFILES.get(mode, rime_probe.PROFILES["mixed"])
            sentences = self._sentence_queries_from_phonetic_rows(data["units"], profile)
            decoded = self._decode_rime_sentences(rime_probe, sentences)
            if any(not text for _, text in decoded):
                fallback_sentences = rime_probe.segment_units(rime_probe.detone_units(units), profile)
                fallback_decoded = self._decode_rime_sentences(rime_probe, fallback_sentences)
                decoded = [
                    original if original[1] else fallback
                    for original, fallback in zip(decoded, fallback_decoded)
                ]
            return " ".join(text for _, text in decoded if text).strip()

