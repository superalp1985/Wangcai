from __future__ import annotations

import argparse
from pathlib import Path

from export_phonetic_layer import DEFAULT_MODEL, export_phonetic
from strict_train_sentences import detone_code


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS = ROOT / "data" / "real_audio_corpus" / "extracted" / "LibriSpeech" / "dev-clean-2"
BUILTIN_WAV_DIR = ROOT / "models" / "sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20" / "test_wavs"
BUILTIN_TRANS = BUILTIN_WAV_DIR / "en_trans.txt"
OUT = ROOT / "data" / "english_exact_utterances.tsv"


def load_librispeech_transcripts(corpus: Path) -> dict[str, str]:
    rows: dict[str, str] = {}
    for path in corpus.rglob("*.trans.txt"):
        for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = raw.strip().split(maxsplit=1)
            if len(parts) == 2:
                rows[parts[0]] = parts[1].lower()
    return rows


def load_builtin_rows() -> list[tuple[Path, str]]:
    if not BUILTIN_TRANS.exists():
        return []
    rows: list[tuple[Path, str]] = []
    for raw in BUILTIN_TRANS.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = raw.strip().split(maxsplit=1)
        if len(parts) != 2:
            continue
        name, text = parts
        audio = BUILTIN_WAV_DIR / name
        if not audio.exists() and name[:1].isdigit():
            audio = BUILTIN_WAV_DIR / f"en_{name}"
        if audio.exists():
            rows.append((audio, text.lower()))
    return rows


def audio_code(audio: Path, model_dir: Path) -> str:
    data = export_phonetic(audio, model_dir)
    units = data["units"]
    en_units = [row for row in units if str(row.get("lang")) == "en"]
    if not units or len(en_units) / len(units) < 0.8:
        return ""
    return "".join(
        str(row["token"]).lower()
        for row in en_units
        if str(row.get("token", "")).strip()
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()

    corpus = Path(args.corpus)
    model_dir = Path(args.model_dir)
    transcripts = load_librispeech_transcripts(corpus)
    audio_rows: list[tuple[Path, str]] = []
    for audio in sorted(corpus.rglob("*.flac")):
        text = transcripts.get(audio.stem)
        if text:
            audio_rows.append((audio, text))
    audio_rows.extend(load_builtin_rows())
    if args.limit:
        audio_rows = audio_rows[: args.limit]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.fresh and out.exists():
        out.unlink()

    seen: set[tuple[str, str]] = set()
    done_audio: set[str] = set()
    if out.exists():
        for raw in out.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = raw.split("\t")
            if len(parts) >= 3:
                seen.add((parts[0], parts[1]))
                done_audio.add(parts[2])
    written = 0
    with out.open("a", encoding="utf-8", newline="\n") as fh:
        for index, (audio, text) in enumerate(audio_rows, 1):
            if audio.name in done_audio:
                continue
            code = audio_code(audio, model_dir)
            if not code:
                continue
            for item in (code, detone_code(code)):
                key = (item, text)
                if item and key not in seen:
                    seen.add(key)
                    fh.write(f"{item}\t{text}\t{audio.name}\n")
                    written += 1
            fh.flush()
        if index % 25 == 0:
            print(f"processed={index} new_rows={written} total_keys={len(seen)}", flush=True)

    print(f"written={written} total_keys={len(seen)} out={out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
