from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from itertools import product
from pathlib import Path

from lookup_text_to_units import ACCENTED_VOWELS, lookup_units


ROOT = Path(__file__).resolve().parents[1]
TRANSLATER = Path(r"E:\translater")
MASTER_DICT = TRANSLATER / "master_dict.json"
TRAINED_OUT = ROOT / "schemas" / "wangcai_master_strict_trained.dict.yaml"
EVAL_OUT = ROOT / "data" / "strict_training_eval.tsv"
SERVER = ROOT / "runtime" / "probe" / "rime_server.exe"
DEPLOYER = ROOT / "runtime" / "librime" / "dist" / "bin" / "rime_deployer.exe"
USER_DIR = ROOT / "runtime" / "rime_user"
SHARED_DIR = ROOT / "runtime" / "rime_shared"
STAGING_DIR = USER_DIR / "build"
EN_TRANSCRIPT = ROOT / "models" / "sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20" / "test_wavs" / "en_trans.txt"
OBSERVED_EN_VARIANTS = ROOT / "data" / "english_observed_variants.tsv"
MAX_EN_NGRAM = 6

sys.path.insert(0, str(TRANSLATER))

TONE_MARKS = {
    "ā": ("a", "1"),
    "á": ("a", "2"),
    "ǎ": ("a", "3"),
    "à": ("a", "4"),
    "ē": ("e", "1"),
    "é": ("e", "2"),
    "ě": ("e", "3"),
    "è": ("e", "4"),
    "ī": ("i", "1"),
    "í": ("i", "2"),
    "ǐ": ("i", "3"),
    "ì": ("i", "4"),
    "ō": ("o", "1"),
    "ó": ("o", "2"),
    "ǒ": ("o", "3"),
    "ò": ("o", "4"),
    "ū": ("u", "1"),
    "ú": ("u", "2"),
    "ǔ": ("u", "3"),
    "ù": ("u", "4"),
    "ǖ": ("v", "1"),
    "ǘ": ("v", "2"),
    "ǚ": ("v", "3"),
    "ǜ": ("v", "4"),
    "ü": ("v", ""),
}


def normalize_pinyin_syllable(raw: str) -> str:
    syllable = raw.strip().replace("ɡ", "g").replace("ɑ", "a")
    if not syllable:
        return ""
    if re.fullmatch(r"[A-Za-z0-9_]+", syllable):
        return syllable.lower()
    tone = ""
    letters: list[str] = []
    for ch in syllable:
        mapped = TONE_MARKS.get(ch)
        if not mapped:
            mapped = ACCENTED_VOWELS.get(ch)
        if mapped:
            letters.append(mapped[0])
            tone = mapped[1] or tone
        elif ch.isascii() and (ch.isalpha() or ch.isdigit()):
            letters.append(ch.lower())
    return "".join(letters) + tone


def pinyin_to_code(pinyin: str) -> str:
    parts = [normalize_pinyin_syllable(part) for part in re.split(r"\s+", pinyin.strip())]
    return " ".join(part for part in parts if part)


def safe_text(text: str) -> bool:
    if not text or "\t" in text or "\r" in text or "\n" in text:
        return False
    return not any(ord(ch) < 32 for ch in text)


def weight_from_entry(entry: object, _hot: set[str] | None = None) -> int:
    if isinstance(entry, dict):
        try:
            return max(1, int(entry.get("freq", 1)))
        except Exception:
            return 1
    return 1


def word_weight_adjustment(word: str) -> int:
    if word.isascii():
        if any(ch.isupper() for ch in word):
            return 2_000_000_000
        return 500
    if len(word) >= 4:
        return 200
    return 0


def read_sentences(paths: list[Path], limit: int = 0) -> list[str]:
    rows: list[str] = []
    seen: set[str] = set()
    for path in paths:
        for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            sent = raw.strip()
            if not sent or sent.startswith("#") or sent in seen:
                continue
            seen.add(sent)
            rows.append(sent)
            if limit and len(rows) >= limit:
                return rows
    return rows


def env_path() -> str:
    return ";".join(
        [
            str(ROOT / "runtime" / "probe"),
            str(ROOT / "runtime" / "librime" / "dist" / "lib"),
            str(ROOT / "runtime" / "rime-deps" / "bin"),
        ]
    )


def sentence_weight(index: int) -> int:
    return 2_100_000_000 - index


def detone_code(code: str) -> str:
    return re.sub(r"\d", "", code)


def compact_code(code: str) -> str:
    return re.sub(r"\s+", "", code.strip())


def code_variants(code: str) -> list[str]:
    variants: list[str] = []
    for item in (code, compact_code(code)):
        if item and item not in variants:
            variants.append(item)
        loose = detone_code(item)
        if loose and loose not in variants:
            variants.append(loose)
    return variants


def safe_sentence_text(text: str) -> bool:
    return safe_text(text) and "\t" not in text and len(text) <= 120


def english_words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text.lower())


def is_english_sentence(text: str) -> bool:
    words = english_words(text)
    if not words:
        return False
    alpha = sum(ch.isalpha() for ch in text)
    ascii_alpha = sum(ch.isascii() and ch.isalpha() for ch in text)
    return alpha > 0 and ascii_alpha / alpha > 0.9


def read_builtin_english_transcripts() -> list[str]:
    if not EN_TRANSCRIPT.exists():
        return []
    rows: list[str] = []
    for raw in EN_TRANSCRIPT.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line:
            continue
        line = re.sub(r"^\S+\.wav\s+", "", line)
        if line:
            rows.append(line)
    return rows


def load_cmudict() -> dict[str, list[list[str]]]:
    try:
        import cmudict
    except Exception as exc:
        raise RuntimeError("cmudict is required for English ARPAbet training") from exc
    raw = cmudict.dict()
    return {word.lower(): phones for word, phones in raw.items() if phones}


def phones_to_code(items: list[str]) -> str:
    return "".join(phone.lower() for phone in items)


def phone_word_codes(word: str, phones: dict[str, list[list[str]]]) -> list[str]:
    variants = phones.get(word.lower())
    if not variants:
        return []
    codes: list[str] = []
    for items in variants:
        primary = phones_to_code(items)
        codes.append(primary)
        loose = detone_code(primary)
        if loose != primary:
            codes.append(loose)
    return list(dict.fromkeys(codes))


def read_observed_english_entries() -> list[tuple[str, str, int]]:
    if not OBSERVED_EN_VARIANTS.exists():
        return []
    rows: list[tuple[str, str, int]] = []
    for raw in OBSERVED_EN_VARIANTS.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        text, code, weight = parts[0].strip(), parts[1].strip(), parts[2].strip()
        if safe_sentence_text(text) and code:
            try:
                rows.append((text, code, int(weight)))
            except ValueError:
                continue
    return rows


def english_ngram_entries(sentences: list[str]) -> list[tuple[str, str, int]]:
    phones = load_cmudict()
    entries: dict[tuple[str, str], int] = {}
    english_rows = [sent for sent in sentences + read_builtin_english_transcripts() if is_english_sentence(sent)]
    for sent_index, sent in enumerate(english_rows):
        words = english_words(sent)
        code_options = [phone_word_codes(word, phones) for word in words]
        usable = [(word, codes) for word, codes in zip(words, code_options) if codes]
        for i, (word, codes) in enumerate(usable):
            for variant_index, code in enumerate(codes):
                entries[(word, code)] = max(entries.get((word, code), 0), 1_900_000_000 - i - variant_index * 10_000)
        for i in range(len(usable)):
            max_len = min(MAX_EN_NGRAM, len(usable) - i)
            for length in range(2, max_len + 1):
                span = usable[i:i + length]
                text = " ".join(word for word, _ in span)
                weight = 1_850_000_000 - sent_index * 100 - i * 10 - length
                variants = list(product(*(codes[:3] for _, codes in span)))[:16]
                for variant_index, variant in enumerate(variants):
                    joined_code = "".join(variant)
                    split_code = "'".join(variant)
                    adjusted = weight - variant_index * 1000
                    entries[(text, joined_code)] = max(entries.get((text, joined_code), 0), adjusted)
                    entries[(text, split_code)] = max(entries.get((text, split_code), 0), adjusted - 1)
        if usable and len(usable) <= 32:
            text = " ".join(word for word, _ in usable)
            joined_code = "".join(codes[0] for _, codes in usable)
            split_code = "'".join(codes[0] for _, codes in usable)
            weight = 2_050_000_000 - sent_index
            entries[(text, joined_code)] = max(entries.get((text, joined_code), 0), weight)
            entries[(text, split_code)] = max(entries.get((text, split_code), 0), weight - 1)
            loose_joined = detone_code(joined_code)
            loose_split = detone_code(split_code)
            if loose_joined != joined_code:
                entries[(text, loose_joined)] = max(entries.get((text, loose_joined), 0), weight - 10_000)
            if loose_split != split_code:
                entries[(text, loose_split)] = max(entries.get((text, loose_split), 0), weight - 10_001)
    for text, code, weight in read_observed_english_entries():
        entries[(text, code)] = max(entries.get((text, code), 0), weight)
    return [(text, code, weight) for (text, code), weight in entries.items()]


def build_dict(sentences: list[str]) -> tuple[int, int]:
    data = json.loads(MASTER_DICT.read_text(encoding="utf-8"))
    TRAINED_OUT.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    sentence_entries = 0
    with TRAINED_OUT.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("---\n")
        fh.write("name: wangcai_master_strict_trained\n")
        fh.write('version: "0.1"\n')
        fh.write("sort: by_weight\n")
        fh.write("use_preset_vocabulary: false\n")
        fh.write("...\n")
        for word, entry in data.items():
            if not safe_text(word):
                continue
            code = pinyin_to_code(str(entry.get("pinyin", "")))
            if not code:
                continue
            weight = weight_from_entry(entry, set()) + word_weight_adjustment(word)
            for variant_index, variant in enumerate(code_variants(code)):
                fh.write(f"{word}\t{variant}\t{max(1, weight - variant_index * 100)}\n")
                written += 1
        from asr_postprocess import DictValidator

        validator = DictValidator(str(TRANSLATER / "master_dict.json"))
        for i, sent in enumerate(sentences):
            if not safe_sentence_text(sent):
                continue
            units = " ".join(lookup_units(sent, validator)).strip()
            if not units:
                continue
            fh.write(f"{sent}\t{units}\t{sentence_weight(i)}\n")
            loose_units = detone_code(units)
            if loose_units and loose_units != units:
                fh.write(f"{sent}\t{loose_units}\t{sentence_weight(i) - 10_000}\n")
            sentence_entries += 1
            written += 1
        for text, code, weight in english_ngram_entries(sentences):
            if safe_sentence_text(text) and code:
                fh.write(f"{text}\t{code}\t{weight}\n")
                sentence_entries += 1
                written += 1
    return written, sentence_entries


def deploy_schema() -> None:
    schema = "wangcai_master_strict_trained"
    SHARED_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "schemas" / f"{schema}.dict.yaml", SHARED_DIR / f"{schema}.dict.yaml")
    shutil.copy2(ROOT / "schemas" / f"{schema}.schema.yaml", SHARED_DIR / f"{schema}.schema.yaml")
    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    for item in STAGING_DIR.glob(f"{schema}.*"):
        item.unlink()
    subprocess.run(
        [
            str(DEPLOYER),
            "--compile",
            str(SHARED_DIR / f"{schema}.schema.yaml"),
            str(USER_DIR),
            str(SHARED_DIR),
            str(STAGING_DIR),
        ],
        cwd=str(ROOT),
        text=True,
        encoding="utf-8",
        errors="replace",
        env={"PATH": env_path()},
        check=True,
    )


def decode_rows(rows: list[tuple[str, str]]) -> list[tuple[str, str, str]]:
    proc = subprocess.Popen(
        [str(SERVER), str(USER_DIR), str(SHARED_DIR), str(STAGING_DIR), "wangcai_master_strict_trained"],
        cwd=str(ROOT),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={"PATH": env_path()},
    )
    assert proc.stdin and proc.stdout
    out: list[tuple[str, str, str]] = []
    for units, expected in rows:
        proc.stdin.write(units + "\n")
        proc.stdin.flush()
        decoded = proc.stdout.readline().rstrip("\n")
        out.append((units, expected, decoded))
    proc.stdin.write("__quit__\n")
    proc.stdin.flush()
    proc.wait(timeout=10)
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("sentences", nargs="+")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--skip-deploy", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()

    inputs = [Path(item) for item in args.sentences]
    sentences = read_sentences(inputs, args.limit)
    written, sentence_entries = build_dict(sentences)
    print(f"written={written} sentence_entries={sentence_entries} out={TRAINED_OUT}")
    if not args.skip_deploy:
        deploy_schema()
    if args.skip_eval:
        return 0

    from asr_postprocess import DictValidator

    validator = DictValidator(str(TRANSLATER / "master_dict.json"))
    rows = [(" ".join(lookup_units(sent, validator)).strip(), sent) for sent in sentences if safe_sentence_text(sent)]
    rows = [(u, e) for u, e in rows if u]
    EVAL_OUT.write_text("\n".join(f"{u}\t{e}" for u, e in rows) + "\n", encoding="utf-8")
    decoded = decode_rows(rows)
    misses = [(u, e, d) for u, e, d in decoded if e != d]
    for units, expected, got in misses[:50]:
        print(f"MISS\t{units}\t{expected}\t{got}")
    print(f"TOTAL={len(decoded)} OK={len(decoded) - len(misses)} MISS={len(misses)} eval={EVAL_OUT}")
    return 1 if misses else 0


if __name__ == "__main__":
    raise SystemExit(main())
