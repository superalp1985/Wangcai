from __future__ import annotations

import argparse
import re
from pathlib import Path

from english_hallelujah_decode import HallelujahAdapter, decode_audio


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


def words(text: str) -> list[str]:
    return re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower())


def edit_distance(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, aw in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, bw in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (aw != bw))
        prev = cur
    return prev[-1]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--out", default=str(ROOT / "data" / "librispeech_hallelujah_eval.tsv"))
    args = parser.parse_args()

    corpus = Path(args.corpus)
    transcripts = load_transcripts(corpus)
    audio_paths = sorted(corpus.rglob("*.flac"))[args.offset :]
    if args.limit:
        audio_paths = audio_paths[: args.limit]

    adapter = HallelujahAdapter()
    rows = ["utt_id\texpected\tdecoded\twer\tedits\twords"]
    total_edits = 0
    total_words = 0
    exact = 0
    tested = 0
    for index, audio in enumerate(audio_paths, 1):
        expected = transcripts.get(audio.stem)
        if not expected:
            continue
        decoded = decode_audio(audio, adapter)
        ref = words(expected)
        hyp = words(decoded)
        edits = edit_distance(ref, hyp)
        count = max(1, len(ref))
        wer = edits / count
        total_edits += edits
        total_words += count
        exact += int(edits == 0)
        tested += 1
        rows.append(f"{audio.stem}\t{expected}\t{decoded}\t{wer:.4f}\t{edits}\t{count}")
        print(f"{index}\tWER={wer:.3f}\tREF={expected}\tHYP={decoded}", flush=True)

    Path(args.out).write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"SUMMARY files={tested} exact={exact} wer={total_edits / max(1, total_words):.4f} out={args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
