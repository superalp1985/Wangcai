from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

TRANSLATER = Path(r"E:\translater")
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TRANSLATER))
sys.path.insert(0, str(SCRIPT_DIR))

from asr_postprocess import DictValidator  # noqa: E402
from pypinyin import Style, pinyin  # noqa: E402

MAX_WORD_LEN = 12
ACCENTED_VOWELS = {
    "ā": ("a", "1"), "á": ("a", "2"), "ǎ": ("a", "3"), "à": ("a", "4"),
    "ē": ("e", "1"), "é": ("e", "2"), "ě": ("e", "3"), "è": ("e", "4"),
    "ī": ("i", "1"), "í": ("i", "2"), "ǐ": ("i", "3"), "ì": ("i", "4"),
    "ō": ("o", "1"), "ó": ("o", "2"), "ǒ": ("o", "3"), "ò": ("o", "4"),
    "ū": ("u", "1"), "ú": ("u", "2"), "ǔ": ("u", "3"), "ù": ("u", "4"),
    "ǖ": ("v", "1"), "ǘ": ("v", "2"), "ǚ": ("v", "3"), "ǜ": ("v", "4"),
    "ü": ("v", ""), "Ü": ("v", ""),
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


def normalize_pinyin_token(raw: str) -> str:
    token = raw.strip().replace("ɡ", "g").replace("ɑ", "a")
    if not token:
        return ""
    if re.fullmatch(r"[A-Za-z0-9_]+", token):
        return token.lower()
    tone = ""
    letters: list[str] = []
    for ch in token:
        mapped = TONE_MARKS.get(ch)
        if not mapped:
            mapped = ACCENTED_VOWELS.get(ch)
        if mapped:
            letters.append(mapped[0])
            tone = mapped[1] or tone
        elif ch.isascii() and (ch.isalpha() or ch.isdigit()):
            letters.append(ch.lower())
    return "".join(letters) + tone


def normalize_pinyin_for_units(pinyin: str) -> list[str]:
    return [normalize_pinyin_token(part) for part in re.split(r"\s+", pinyin or "") if normalize_pinyin_token(part)]


def cjk_to_code(text: str) -> str:
    syllables = pinyin(
        text,
        style=Style.TONE3,
        neutral_tone_with_five=False,
        heteronym=False,
        errors=lambda item: [item],
    )
    parts = [normalize_pinyin_token(item[0]) for item in syllables if item]
    return "".join(part for part in parts if part)


def word_to_code(word: str, validator: DictValidator) -> str:
    if re.search(r"[\u4e00-\u9fff]", word):
        return cjk_to_code(word)
    py = validator.get_pinyin(word)
    if py:
        return "".join(normalize_pinyin_for_units(py))
    parts: list[str] = []
    for ch in word:
        if ch.isascii():
            parts.append(ch.lower())
            continue
        py = validator.get_pinyin(ch)
        if py:
            parts.extend(normalize_pinyin_for_units(py))
        else:
            parts.append(ch)
    return "".join(parts)


def longest_known_word(text: str, start: int, validator: DictValidator) -> str:
    max_len = min(MAX_WORD_LEN, len(text) - start)
    candidates: list[str] = []
    for length in range(max_len, 0, -1):
        candidate = text[start:start + length]
        if any(ch.isspace() for ch in candidate):
            continue
        if validator.contains(candidate):
            candidates.append(candidate)
    for candidate in candidates:
        next_pos = start + len(candidate)
        if next_pos >= len(text) or text[next_pos].isspace():
            return candidate
        next_word = ""
        for length in range(min(MAX_WORD_LEN, len(text) - next_pos), 1, -1):
            probe = text[next_pos:next_pos + length]
            if any(ch.isspace() for ch in probe):
                continue
            if validator.contains(probe):
                next_word = probe
                break
        if next_word or len(candidate) == 1:
            return candidate
    return candidates[0] if candidates else ""


def lookup_units(text: str, validator: DictValidator) -> list[str]:
    groups: list[str] = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch.isspace():
            i += 1
            continue
        word = longest_known_word(text, i, validator)
        if word:
            i += len(word)
        elif ch.isascii():
            m = re.match(r"[A-Za-z0-9+#.-]+", text[i:])
            word = m.group(0) if m else ch
            i += len(word)
        else:
            word = ch
            i += 1
        groups.append(word_to_code(word, validator))
    return ["'".join(group for group in groups if group)]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("text", nargs="*")
    parser.add_argument("--file")
    parser.add_argument("--dict", default=str(TRANSLATER / "master_dict.json"))
    args = parser.parse_args()
    validator = DictValidator(args.dict)
    if args.file:
        for line in Path(args.file).read_text(encoding="utf-8").splitlines():
            print(" ".join(lookup_units(line, validator)))
    else:
        print(" ".join(lookup_units(" ".join(args.text), validator)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
