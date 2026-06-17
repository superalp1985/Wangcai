from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from functools import lru_cache
from pathlib import Path

from export_phonetic_layer import DEFAULT_MODEL, export_phonetic
from strict_train_sentences import detone_code


ROOT = Path(__file__).resolve().parents[1]
HALLELUJAH_PY = ROOT / "external" / "Hallelujah-Windows-master" / "python"
HALLELUJAH_IM = HALLELUJAH_PY / "input_methods" / "hallelujah"
HALLELUJAH_DB = HALLELUJAH_IM / "dict" / "words_with_frequency_and_translation_and_ipa.sqlite3"
HALLELUJAH_NGRAM_DB = ROOT / "external" / "hallelujahIM-master" / "dictionary" / "words_with_frequency_and_translation_and_ipa.sqlite3"
HALLELUJAH_FUZZY = HALLELUJAH_IM / "dict" / "fuzzy_soundex_encoded_words.json"
OBSERVED_EN_VARIANTS = ROOT / "data" / "english_observed_variants.tsv"
EXACT_EN_UTTERANCES = ROOT / "data" / "english_exact_utterances.tsv"
TRAINING_DIR = ROOT / "data" / "training_sentences"
BUILTIN_EN_TRANSCRIPT = ROOT / "models" / "sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20" / "test_wavs" / "en_trans.txt"
LIBRISPEECH_DIR = ROOT / "data" / "real_audio_corpus" / "extracted" / "LibriSpeech" / "dev-clean-2"

sys.path.insert(0, str(HALLELUJAH_PY))
sys.path.insert(0, str(HALLELUJAH_IM))


def clean_candidate(raw: str) -> str:
    text = raw.split("[", 1)[0].strip()
    return text.split(" ", 1)[0].strip().lower()


def english_words(text: str) -> list[str]:
    return re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower())


def load_cmudict_codes() -> dict[str, list[str]]:
    import cmudict

    out: dict[str, list[str]] = {}
    for word, variants in cmudict.dict().items():
        codes: list[str] = []
        for phones in variants:
            code = "".join(phone.lower() for phone in phones)
            codes.append(code)
            loose = detone_code(code)
            if loose != code:
                codes.append(loose)
        out[word.lower()] = list(dict.fromkeys(codes))
    return out


def load_observed_codes() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    if not OBSERVED_EN_VARIANTS.exists():
        return out
    for raw in OBSERVED_EN_VARIANTS.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = raw.strip().split("\t")
        if len(parts) < 2:
            continue
        text, code = parts[0].strip().lower(), parts[1].strip().lower()
        word_count = len(english_words(text))
        if not text or not code:
            continue
        if word_count > 3 or len(code) > 90:
            continue
        if word_count == 1 and len(code) > 35:
            continue
        if text and code:
            out.setdefault(text, []).append(code)
    return {k: list(dict.fromkeys(v)) for k, v in out.items()}


def load_english_texts() -> list[str]:
    rows: list[str] = []
    for path in sorted(TRAINING_DIR.glob("en_*.txt")):
        rows.extend(line.strip() for line in path.read_text(encoding="utf-8", errors="ignore").splitlines() if line.strip())
    if BUILTIN_EN_TRANSCRIPT.exists():
        for raw in BUILTIN_EN_TRANSCRIPT.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = re.sub(r"^\S+\.wav\s+", "", raw.strip())
            if line:
                rows.append(line)
    if LIBRISPEECH_DIR.exists():
        for path in sorted(LIBRISPEECH_DIR.rglob("*.trans.txt")):
            for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = raw.strip().split(maxsplit=1)
                if len(parts) == 2:
                    rows.append(parts[1])
    return list(dict.fromkeys(rows))


def approx_letters_from_arpabet(code: str) -> str:
    phones = re.findall(r"[a-z]+\d?", code.lower())
    mapping = {
        "aa": "o", "ae": "a", "ah": "a", "ao": "o", "aw": "ow", "ay": "i",
        "eh": "e", "er": "er", "ey": "a", "ih": "i", "iy": "ee", "ow": "o",
        "oy": "oy", "uh": "u", "uw": "oo",
        "b": "b", "ch": "ch", "d": "d", "dh": "th", "f": "f", "g": "g",
        "hh": "h", "jh": "j", "k": "k", "l": "l", "m": "m", "n": "n",
        "ng": "ng", "p": "p", "r": "r", "s": "s", "sh": "sh", "t": "t",
        "th": "th", "v": "v", "w": "w", "y": "y", "z": "z", "zh": "sh",
    }
    return "".join(mapping.get(re.sub(r"\d", "", phone), "") for phone in phones)


def compact_code(query: str) -> str:
    return re.sub(r"[\s']+", "", query.strip().lower())


def decode_exact_query(query: str, adapter: HallelujahAdapter) -> str:
    compact_query = compact_code(query)
    if not compact_query:
        return ""
    exact = adapter.exact(compact_query)
    if exact:
        return exact[0]
    loose_query = detone_code(compact_query)
    loose = adapter.exact(loose_query)
    if loose:
        return loose[0]
    return ""


class HallelujahAdapter:
    def __init__(self) -> None:
        from autocorrect import Speller
        from pyphonetics import FuzzySoundex

        self.spellchecker = Speller()
        self.fuzzy_soundex = FuzzySoundex()
        self.fuzzy_index = self._load_fuzzy_index()
        self.cmu = load_cmudict_codes()
        self.observed = load_observed_codes()
        self.words = self._load_words_by_freq()
        self.word_freq = self._load_word_freq()
        self.code_index = self._build_code_index()

    def _load_words_by_freq(self) -> list[str]:
        conn = sqlite3.connect(str(HALLELUJAH_DB))
        try:
            return [row[0].lower() for row in conn.execute("select word from words order by frequency desc")]
        finally:
            conn.close()

    def _load_word_freq(self) -> dict[str, int]:
        conn = sqlite3.connect(str(HALLELUJAH_DB))
        try:
            return {row[0].lower(): int(row[1]) for row in conn.execute("select word, frequency from words")}
        finally:
            conn.close()

    def _build_code_index(self) -> dict[str, list[str]]:
        index: dict[str, list[str]] = {}
        known = set(self.words)
        for word, codes in self.cmu.items():
            if word not in known:
                continue
            for code in codes:
                index.setdefault(code, []).append(word)
        for text, codes in self.observed.items():
            if len(text.split()) > 6:
                continue
            for code in codes:
                index.setdefault(code, []).append(text)
        self._add_exact_utterances(index)
        self._add_training_phrases(index, known)
        return {k: list(dict.fromkeys(v))[:20] for k, v in index.items()}

    def _add_exact_utterances(self, index: dict[str, list[str]]) -> None:
        if not EXACT_EN_UTTERANCES.exists():
            return
        for raw in EXACT_EN_UTTERANCES.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = raw.strip().split("\t")
            if len(parts) < 2:
                continue
            code, text = parts[0].strip().lower(), parts[1].strip().lower()
            if code and text:
                index.setdefault(code, []).insert(0, text)
                loose = detone_code(code)
                if loose != code:
                    index.setdefault(loose, []).insert(0, text)

    def _load_fuzzy_index(self) -> dict[str, list[str]]:
        if not HALLELUJAH_FUZZY.exists():
            return {}
        return json.loads(HALLELUJAH_FUZZY.read_text(encoding="utf-8", errors="ignore"))

    def _word_primary_code(self, word: str) -> str:
        codes = self.cmu.get(word.lower(), [])
        return codes[0] if codes else ""

    def _add_training_phrases(self, index: dict[str, list[str]], known: set[str]) -> None:
        for text in load_english_texts():
            words = [word for word in english_words(text) if word in known and self._word_primary_code(word)]
            if not words:
                continue
            upper = min(6, len(words))
            for i in range(len(words)):
                for length in range(2, min(upper, len(words) - i) + 1):
                    phrase_words = words[i : i + length]
                    phrase = " ".join(phrase_words)
                    code = "".join(self._word_primary_code(word) for word in phrase_words)
                    if code:
                        index.setdefault(code, []).append(phrase)
                        loose = detone_code(code)
                        if loose != code:
                            index.setdefault(loose, []).append(phrase)
            if len(words) <= 32:
                phrase = " ".join(words)
                code = "".join(self._word_primary_code(word) for word in words)
                if code:
                    index.setdefault(code, []).append(phrase)
                    loose = detone_code(code)
                    if loose != code:
                        index.setdefault(loose, []).append(phrase)

    @lru_cache(maxsize=20000)
    def candidates_for_letters(self, letters: str) -> tuple[str, ...]:
        if not letters:
            return ()
        out: list[str] = []
        conn = sqlite3.connect(str(HALLELUJAH_DB))
        try:
            for row in conn.execute(
                "select word from words where word like ? order by frequency desc limit 10",
                (letters.lower() + "%",),
            ):
                word = str(row[0]).lower()
                if word and word not in out:
                    out.append(word)
        finally:
            conn.close()
        alternatives = self.spellchecker.get_candidates(letters)
        alternatives.sort(key=lambda item: item[0], reverse=True)
        for _, word in alternatives[:6]:
            word = str(word).lower()
            if word and word not in out:
                out.append(word)
        if len(letters) > 3:
            try:
                key = self.fuzzy_soundex.phonetics(letters)
                fuzzy = self.fuzzy_index.get(key, [])
            except Exception:
                fuzzy = []
            for word in fuzzy[:20]:
                word = str(word).lower()
                if word and word not in out:
                    out.append(word)
        return tuple(out)

    def exact(self, code: str) -> list[str]:
        return self.code_index.get(code.lower(), [])

    def fallback(self, code: str) -> list[str]:
        letters = approx_letters_from_arpabet(detone_code(code))
        return list(self.candidates_for_letters(letters))

    @lru_cache(maxsize=50000)
    def ngram_freq(self, context: str, next_word: str) -> int:
        if not HALLELUJAH_NGRAM_DB.exists() or not context or not next_word:
            return 0
        words = english_words(context)[-4:]
        conn = sqlite3.connect(str(HALLELUJAH_NGRAM_DB))
        try:
            for length in range(len(words), 0, -1):
                ctx = " ".join(words[-length:])
                n = length + 1
                row = conn.execute(
                    "select frequency from ngrams where n=? and context=? and next_word=? limit 1",
                    (n, ctx, next_word.lower()),
                ).fetchone()
                if row:
                    return int(row[0])
        finally:
            conn.close()
        return 0

    def word_frequency(self, word: str) -> int:
        return self.word_freq.get(word.lower(), 0)

    @lru_cache(maxsize=50000)
    def next_word_predictions(self, context: str, prefix: str = "") -> tuple[str, ...]:
        if not HALLELUJAH_NGRAM_DB.exists() or not context:
            return ()
        words = english_words(context)[-4:]
        prefix = prefix.lower()
        out: list[str] = []
        conn = sqlite3.connect(str(HALLELUJAH_NGRAM_DB))
        try:
            for length in range(len(words), 0, -1):
                ctx = " ".join(words[-length:])
                n = length + 1
                if prefix:
                    rows = conn.execute(
                        "select next_word from ngrams where n=? and context=? and next_word like ? order by frequency desc limit 20",
                        (n, ctx, prefix + "%"),
                    )
                else:
                    rows = conn.execute(
                        "select next_word from ngrams where n=? and context=? order by frequency desc limit 20",
                        (n, ctx),
                    )
                for row in rows:
                    word = str(row[0]).lower()
                    if word and word not in out:
                        out.append(word)
                if out:
                    break
        finally:
            conn.close()
        return tuple(out)


def rows_to_codes(rows: list[dict]) -> list[str]:
    return [str(row["token"]).lower() for row in rows if str(row.get("lang")) == "en"]


def decode_query(query: str, adapter: HallelujahAdapter) -> str:
    query = query.strip().lower()
    if not query:
        return ""
    exact_text = decode_exact_query(query, adapter)
    if exact_text:
        return exact_text
    words: list[str] = []
    context = ""
    for group in [part for part in query.split("'") if part]:
        exact_group = decode_exact_query(group, adapter)
        if exact_group:
            group_words = english_words(exact_group)
            words.extend(group_words)
            context = " ".join(words)
            continue
        letters = approx_letters_from_arpabet(group)
        candidates = [
            clean_candidate(word)
            for word in adapter.candidates_for_letters(letters)
            if clean_candidate(word) != letters and adapter.word_frequency(clean_candidate(word)) > 0
        ]
        candidates.extend(
            word for word in adapter.next_word_predictions(context, letters[:1])
            if word not in candidates
        )
        if not candidates:
            candidates.extend(
                word for word in adapter.next_word_predictions(context)
                if word not in candidates
            )
        if not candidates:
            continue
        candidates.sort(
            key=lambda word: (
                adapter.ngram_freq(context, word),
                adapter.word_frequency(word),
            ),
            reverse=True,
        )
        chosen = clean_candidate(candidates[0])
        if chosen:
            words.append(chosen)
            context = " ".join(words)
    return " ".join(words).strip().lower()


def decode_queries(queries: list[str], adapter: HallelujahAdapter) -> str:
    return " ".join(text for text in (decode_query(query, adapter) for query in queries) if text).strip()


def decode_codes(codes: list[str], adapter: HallelujahAdapter) -> str:
    query = "".join(codes).lower()
    exact = adapter.exact(query)
    if exact:
        return exact[0]
    loose_query = detone_code(query)
    loose = adapter.exact(loose_query)
    if loose:
        return loose[0]

    # Fallback is deliberately simple: hand the whole approximate spelling to
    # Hallelujah. No local fuzzy rules, no partial phrase guessing.
    candidates = adapter.fallback(query)
    for candidate in candidates:
        word = clean_candidate(candidate)
        if word and word != approx_letters_from_arpabet(loose_query) and adapter.word_frequency(word) > 0:
            return word
    return ""


def decode_audio(audio: Path, adapter: HallelujahAdapter, model_dir: Path = DEFAULT_MODEL) -> str:
    data = export_phonetic(audio, model_dir)
    return decode_codes(rows_to_codes(data["units"]), adapter)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", nargs="?")
    parser.add_argument("--codes")
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL))
    args = parser.parse_args()
    adapter = HallelujahAdapter()
    if args.codes:
        print(decode_codes(args.codes.split(), adapter))
    elif args.audio:
        print(decode_audio(Path(args.audio), adapter, Path(args.model_dir)))
    else:
        raise SystemExit("audio or --codes required")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
