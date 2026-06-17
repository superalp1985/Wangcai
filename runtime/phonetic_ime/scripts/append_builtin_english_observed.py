from __future__ import annotations

from collections import Counter
from pathlib import Path

from build_english_observed_variants import (
    align,
    english_words,
    load_cmudict,
    phone_tokens_for_words,
    span_observed_code,
)
from export_phonetic_layer import DEFAULT_MODEL, export_phonetic
from strict_train_sentences import detone_code


ROOT = Path(__file__).resolve().parents[1]
WAV_DIR = ROOT / "models" / "sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20" / "test_wavs"
TRANS = WAV_DIR / "en_trans.txt"
OUT = ROOT / "data" / "english_observed_variants.tsv"
MAX_NGRAM = 8


def observed_tokens(audio: Path) -> list[str]:
    data = export_phonetic(audio, DEFAULT_MODEL)
    return [str(row["token"]).upper() for row in data["units"] if str(row.get("lang")) == "en"]


def load_rows() -> list[tuple[Path, str]]:
    rows: list[tuple[Path, str]] = []
    for raw in TRANS.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line:
            continue
        name, text = line.split(maxsplit=1)
        audio = WAV_DIR / name
        if not audio.exists() and name[0].isdigit():
            audio = WAV_DIR / f"en_{name}"
        rows.append((audio, text))
    return rows


def build_rows() -> list[str]:
    cmu = load_cmudict()
    counts: Counter[tuple[str, str]] = Counter()
    for audio, text in load_rows():
        words = english_words(text)
        canon, word_spans = phone_tokens_for_words(words, cmu)
        observed = observed_tokens(audio)
        if not canon or not observed:
            continue
        mapping = align(canon, observed)
        full_text = " ".join(words)
        full_code = "".join(phone.lower() for phone in observed)
        counts[(full_text, full_code)] += 100
        counts[(full_text, detone_code(full_code))] += 100
        for i in range(len(words)):
            for length in range(1, min(MAX_NGRAM, len(words) - i) + 1):
                start = word_spans[i][0]
                end = word_spans[i + length - 1][1]
                if start == end:
                    continue
                phrase = " ".join(words[i : i + length])
                code = span_observed_code(observed, mapping, (start, end))
                if code:
                    counts[(phrase, code)] += 20
                    counts[(phrase, detone_code(code))] += 20
    lines = []
    for (text, code), count in counts.items():
        lines.append(f"{text}\t{code}\t{1785000000 + count}")
    return lines


def main() -> int:
    existing = OUT.read_text(encoding="utf-8", errors="ignore").splitlines() if OUT.exists() else []
    merged = []
    seen: set[tuple[str, str]] = set()
    for line in existing + build_rows():
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        key = (parts[0], parts[1])
        if key in seen:
            continue
        seen.add(key)
        merged.append(line)
    OUT.write_text("\n".join(merged) + "\n", encoding="utf-8")
    print(f"written={len(merged)} out={OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
