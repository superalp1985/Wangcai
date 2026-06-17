from __future__ import annotations

import argparse
import re
from pathlib import Path

from audio_phonetic_rime_probe import rows_to_units, segment_english_units
from english_hallelujah_decode import HallelujahAdapter, decode_exact_query, decode_queries
from export_phonetic_layer import DEFAULT_MODEL, export_phonetic
from pause_boundary_segmenter import PROFILES


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS = ROOT / "data" / "real_audio_corpus" / "extracted" / "LibriSpeech" / "dev-clean-2"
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


def normalize_words(text: str) -> list[str]:
    return re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower())


def edit_distance(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, aw in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, bw in enumerate(b, 1):
            cur[j] = min(
                prev[j] + 1,
                cur[j - 1] + 1,
                prev[j - 1] + (0 if aw == bw else 1),
            )
        prev = cur
    return prev[-1]


def decode_audio(audio: Path, model_dir: Path, adapter: HallelujahAdapter) -> tuple[str, str]:
    data = export_phonetic(audio, model_dir)
    units = rows_to_units(data["units"], only_lang="en")
    whole_query = " ".join(unit.token.strip().lower() for unit in units if unit.token.strip())
    exact_text = decode_exact_query(whole_query, adapter)
    if exact_text:
        return whole_query, exact_text
    queries = segment_english_units(units, PROFILES["en"])
    return "|".join(queries), decode_queries(queries, adapter)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL))
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--out", default=str(ROOT / "data" / "librispeech_eval.tsv"))
    args = parser.parse_args()

    corpus = Path(args.corpus)
    transcripts = load_transcripts(corpus)
    audio_paths = sorted(corpus.rglob("*.flac"))[args.offset :]
    if args.limit:
        audio_paths = audio_paths[: args.limit]
    out_rows = ["utt_id\texpected\tdecoded\twer\tedits\twords\tquery"]
    total_edits = 0
    total_words = 0
    ok = 0
    adapter = HallelujahAdapter()
    for index, audio in enumerate(audio_paths, 1):
        utt_id = audio.stem
        expected = transcripts.get(utt_id, "")
        if not expected:
            continue
        query, decoded = decode_audio(audio, Path(args.model_dir), adapter)
        ref = normalize_words(expected)
        hyp = normalize_words(decoded)
        edits = edit_distance(ref, hyp)
        words = max(1, len(ref))
        wer = edits / words
        total_edits += edits
        total_words += words
        if edits == 0:
            ok += 1
        out_rows.append(f"{utt_id}\t{expected}\t{decoded}\t{wer:.4f}\t{edits}\t{words}\t{query}")
        print(f"{index}\tWER={wer:.3f}\tREF={expected}\tHYP={decoded}", flush=True)
    Path(args.out).write_text("\n".join(out_rows) + "\n", encoding="utf-8")
    overall = total_edits / max(1, total_words)
    print(f"SUMMARY files={len(out_rows)-1} exact={ok} wer={overall:.4f} out={args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
