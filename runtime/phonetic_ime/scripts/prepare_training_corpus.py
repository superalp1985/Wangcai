from __future__ import annotations

import argparse
import bz2
import csv
import gzip
import json
import random
import re
import tarfile
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw_corpus"
OUT_DIR = ROOT / "data" / "training_sentences"


def has_cjk(text: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", text))


def has_latin_word(text: str) -> bool:
    return bool(re.search(r"[A-Za-z]{2,}", text))


def normalize_sentence(text: str, lang: str) -> str:
    text = re.sub(r"\t.*$", "", text)
    text = text.strip().replace("\ufeff", "")
    text = (
        text.replace("&lt;", " ")
        .replace("&lt", " ")
        .replace("&gt;", " ")
        .replace("&gt", " ")
        .replace("&amp;", " and ")
        .replace("&quot;", " ")
        .replace("’", "")
        .replace("‘", "")
        .replace("'", "")
        .replace("`", "")
    )
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"\\[a-z]+", " ", text)
    text = re.sub(r"[\r\n\t]+", " ", text)
    text = re.sub(r"[“”\"《》〈〉「」『』（）()\[\]{}【】]", " ", text)
    text = re.sub(r"[，。！？、；：,.!?;:/\\|｜︱│‖·•…—–\-_=+%％#￥$@~^&*×㎡°①②③④⑤⑥⑦⑧⑨⑩]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = text.strip(" -_·•*#\"'`“”‘’[]{}()（）<>《》")
    if lang == "zh":
        text = re.sub(r"\s+", "", text)
    return text


def valid_sentence(text: str, lang: str, min_len: int, max_len: int) -> bool:
    if not (min_len <= len(text) <= max_len):
        return False
    if re.search(r"(https?|www|\.com/|\.org/|\.net/)", text, re.IGNORECASE):
        return False
    if re.search(r"(#39|&lt|&gt|&amp|&quot;|\bquot\b)", text, re.IGNORECASE):
        return False
    if re.match(r"^(['’]?s|t)\b", text, re.IGNORECASE):
        return False
    if re.match(r"^[a-z]{3,4}[\s:：]", text):
        return False
    if lang == "zh":
        if not has_cjk(text):
            return False
        if re.search(r"[\u3040-\u30ff\uac00-\ud7af]", text):
            return False
        if re.search(r"[嘅佢哋喺咗唔冇啲畀俾睇]", text):
            return False
        traditional_marks = len(re.findall(r"[國語學華臺灣會來對時個們這為與業開發車門電話說讓聽見體]", text))
        simplified_marks = len(re.findall(r"[国语学华台湾会来对时个们这为与业开发车门电话说让听见体]", text))
        if traditional_marks > simplified_marks * 2 and traditional_marks >= 3:
            return False
        cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
        return cjk >= max(4, len(text) * 0.55)
    if lang == "en":
        if has_cjk(text) or not has_latin_word(text):
            return False
        if text.count("/") >= 2:
            return False
        words = re.findall(r"[A-Za-z][A-Za-z0-9+#'.-]*", text)
        return 3 <= len(words) <= 30
    return False


def split_sentences(text: str, lang: str) -> list[str]:
    if "__eou__" in text:
        text = text.split("\t", 1)[0]
        return [part.strip() for part in text.split("__eou__") if part.strip()]
    if lang == "zh":
        parts = re.split(r"[。！？!?；;]+", text)
    else:
        parts = re.split(r"[.!?;]+", text)
    return [part.strip() for part in parts if part.strip()]


def iter_text_files(path: Path):
    if path.is_dir():
        for child in path.rglob("*"):
            if child.is_file():
                yield from iter_text_files(child)
        return
    name = path.name.lower()
    if name.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                yield line
    elif name.endswith(".bz2"):
        with bz2.open(path, "rt", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                yield line
    elif name.endswith((".txt", ".tsv", ".csv", ".sentences")):
        with path.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                yield line
    elif name.endswith(".json"):
        with path.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                yield line
    elif name.endswith(".zip"):
        with zipfile.ZipFile(path) as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                lname = member.filename.lower()
                if not lname.endswith((".txt", ".tsv", ".csv", ".json", ".jsonl")):
                    continue
                with zf.open(member) as fh:
                    for raw in fh:
                        yield raw.decode("utf-8", errors="ignore")
    elif name.endswith((".tar.gz", ".tgz", ".tar.bz2")):
        mode = "r:gz" if name.endswith((".tar.gz", ".tgz")) else "r:bz2"
        with tarfile.open(path, mode) as tf:
            for member in tf:
                if not member.isfile():
                    continue
                if not member.name.lower().endswith((".txt", ".tsv", ".csv", ".sentences")):
                    continue
                extracted = tf.extractfile(member)
                if not extracted:
                    continue
                for raw in extracted:
                    yield raw.decode("utf-8", errors="ignore")


def parse_tatoeba(line: str, lang: str) -> str | None:
    parts = line.rstrip("\n").split("\t")
    expected_lang = "cmn" if lang == "zh" else lang
    if len(parts) >= 3 and parts[1] == expected_lang:
        return parts[2]
    return None


def parse_leipzig(line: str) -> str:
    parts = line.rstrip("\n").split("\t", 1)
    return parts[1] if len(parts) == 2 and parts[0].isdigit() else line


def parse_structured_line(line: str, source_name: str) -> list[str]:
    lname = source_name.lower()
    raw = line.strip()
    if not raw:
        return []
    if lname.endswith(".csv") or "ag_news" in lname or lname == "train.csv":
        try:
            row = next(csv.reader([raw]))
        except Exception:
            return [raw]
        return [row[1]] if len(row) > 1 and row[1] else []
    if lname.endswith(".zip") or lname.endswith(".json") or lname.endswith(".jsonl"):
        try:
            obj = json.loads(raw)
        except Exception:
            return [raw]
        values: list[str] = []
        if isinstance(obj, dict):
            if "sentence" in obj and isinstance(obj.get("sentence"), str):
                return [obj["sentence"]]
            for key in ("sentence1", "sentence2", "text", "title", "content"):
                value = obj.get(key)
                if isinstance(value, str):
                    values.append(value)
        return values
    return [raw]


def collect_sentences(
    inputs: list[Path],
    lang: str,
    limit: int,
    seed: int,
    min_len: int,
    max_len: int,
) -> list[str]:
    seen: set[str] = set()
    rows: list[str] = []
    for source in inputs:
        for raw in iter_text_files(source):
            raw_text = parse_tatoeba(raw, lang) if "sentences" in source.name.lower() else None
            if "sentences" in source.name.lower() and raw_text is None:
                continue
            texts = [raw_text] if raw_text is not None else parse_structured_line(parse_leipzig(raw), source.name)
            for text in texts:
                for part in split_sentences(text, lang):
                    sent = normalize_sentence(part, lang)
                    if sent in seen or not valid_sentence(sent, lang, min_len, max_len):
                        continue
                    seen.add(sent)
                    rows.append(sent)
    random.Random(seed).shuffle(rows)
    return rows[:limit]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", choices=["zh", "en"], required=True)
    parser.add_argument("--kind", choices=["news", "dialogue"], required=True)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260616)
    parser.add_argument("--min-len", type=int, default=6)
    parser.add_argument("--max-len", type=int, default=80)
    parser.add_argument("inputs", nargs="+")
    args = parser.parse_args()

    rows = collect_sentences(
        [Path(item) for item in args.inputs],
        args.lang,
        args.limit,
        args.seed,
        args.min_len,
        args.max_len,
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{args.lang}_{args.kind}_{len(rows)}.txt"
    out.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
    print(f"wrote={len(rows)} out={out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
