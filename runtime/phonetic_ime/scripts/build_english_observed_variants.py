from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

from export_phonetic_layer import DEFAULT_MODEL, export_phonetic
from strict_train_sentences import detone_code, english_words


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS = ROOT / "data" / "real_audio_corpus" / "extracted" / "LibriSpeech" / "dev-clean-2"
OUT = ROOT / "data" / "english_observed_variants.tsv"
MAX_NGRAM = 6


def load_cmudict() -> dict[str, list[list[str]]]:
    try:
        import cmudict
    except Exception as exc:
        raise RuntimeError("cmudict is required") from exc
    return {word.lower(): phones for word, phones in cmudict.dict().items() if phones}


def load_transcripts(corpus: Path) -> dict[str, str]:
    rows: dict[str, str] = {}
    for path in corpus.rglob("*.trans.txt"):
        for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.strip()
            if not line:
                continue
            parts = line.split(maxsplit=1)
            if len(parts) == 2:
                rows[parts[0]] = parts[1]
    return rows


def phone_tokens_for_words(words: list[str], cmu: dict[str, list[list[str]]]) -> tuple[list[str], list[tuple[int, int]]]:
    phones: list[str] = []
    spans: list[tuple[int, int]] = []
    for word in words:
        variants = cmu.get(word.lower())
        if not variants:
            spans.append((len(phones), len(phones)))
            continue
        start = len(phones)
        phones.extend(variants[0])
        spans.append((start, len(phones)))
    return phones, spans


def observed_phone_tokens(audio: Path, model_dir: Path) -> list[str]:
    data = export_phonetic(audio, model_dir)
    units = [str(row["token"]).upper() for row in data["units"] if str(row.get("lang")) == "en"]
    all_units = [str(row["token"]) for row in data["units"]]
    if not all_units or len(units) / len(all_units) < 0.8:
        return []
    return units


def align(canon: list[str], observed: list[str]) -> list[list[int]]:
    """Return observed indices aligned to each canonical phone index."""
    c = [detone_code(x.upper()) for x in canon]
    o = [detone_code(x.upper()) for x in observed]
    n, m = len(c), len(o)
    gap = -1
    sub = -1
    match = 2
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    bt = [[""] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = dp[i - 1][0] + gap
        bt[i][0] = "U"
    for j in range(1, m + 1):
        dp[0][j] = dp[0][j - 1] + gap
        bt[0][j] = "L"
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            diag_score = match if c[i - 1] == o[j - 1] else sub
            choices = [
                (dp[i - 1][j - 1] + diag_score, "D"),
                (dp[i - 1][j] + gap, "U"),
                (dp[i][j - 1] + gap, "L"),
            ]
            dp[i][j], bt[i][j] = max(choices, key=lambda item: item[0])
    mapping: list[list[int]] = [[] for _ in canon]
    i, j = n, m
    pending_insertions: list[int] = []
    while i > 0 or j > 0:
        move = bt[i][j]
        if move == "D":
            if i > 0 and j > 0:
                mapping[i - 1].append(j - 1)
                if pending_insertions:
                    mapping[i - 1].extend(reversed(pending_insertions))
                    pending_insertions.clear()
            i -= 1
            j -= 1
        elif move == "U":
            if pending_insertions and i > 0:
                mapping[i - 1].extend(reversed(pending_insertions))
                pending_insertions.clear()
            i -= 1
        else:
            pending_insertions.append(j - 1)
            j -= 1
    for item in mapping:
        item.sort()
    return mapping


def span_observed_code(
    observed: list[str],
    mapping: list[list[int]],
    phone_span: tuple[int, int],
) -> str:
    start, end = phone_span
    indices: list[int] = []
    for phone_index in range(start, end):
        if 0 <= phone_index < len(mapping):
            indices.extend(mapping[phone_index])
    if not indices:
        return ""
    lo, hi = min(indices), max(indices)
    segment = observed[lo : hi + 1]
    if len(segment) > max(1, (end - start) * 2 + 3):
        return ""
    return "".join(phone.lower() for phone in segment)


def build_entries(corpus: Path, model_dir: Path, limit: int) -> Counter[tuple[str, str]]:
    cmu = load_cmudict()
    transcripts = load_transcripts(corpus)
    audio_paths = sorted(corpus.rglob("*.flac"))
    counts: Counter[tuple[str, str]] = Counter()
    done = 0
    for audio in audio_paths:
        utt_id = audio.stem
        text = transcripts.get(utt_id)
        if not text:
            continue
        words = english_words(text)
        if not words or len(words) > 40:
            continue
        canon, word_spans = phone_tokens_for_words(words, cmu)
        if not canon:
            continue
        observed = observed_phone_tokens(audio, model_dir)
        if not observed:
            continue
        if len(observed) < len(canon) * 0.55 or len(observed) > len(canon) * 1.65:
            continue
        mapping = align(canon, observed)
        full_code = "".join(phone.lower() for phone in observed)
        counts[(" ".join(words), full_code)] += 1
        counts[(" ".join(words), detone_code(full_code))] += 1
        for i in range(len(words)):
            for length in range(1, min(MAX_NGRAM, len(words) - i) + 1):
                start = word_spans[i][0]
                end = word_spans[i + length - 1][1]
                if start == end:
                    continue
                phrase = " ".join(words[i : i + length])
                code = span_observed_code(observed, mapping, (start, end))
                if code:
                    counts[(phrase, code)] += 1
                    loose = detone_code(code)
                    if loose != code:
                        counts[(phrase, loose)] += 1
        done += 1
        if done % 25 == 0:
            print(f"processed={done} variants={len(counts)}", flush=True)
        if limit and done >= limit:
            break
    return counts


def write_entries(counts: Counter[tuple[str, str]], out: Path, min_count: int) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    rows: list[str] = []
    for (text, code), count in counts.most_common():
        if count < min_count:
            continue
        weight = 1_780_000_000 + min(count, 1000)
        rows.append(f"{text}\t{code}\t{weight}")
    out.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
    print(f"written={len(rows)} out={out}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL))
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--min-count", type=int, default=1)
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()

    counts = build_entries(Path(args.corpus), Path(args.model_dir), args.limit)
    write_entries(counts, Path(args.out), args.min_count)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
