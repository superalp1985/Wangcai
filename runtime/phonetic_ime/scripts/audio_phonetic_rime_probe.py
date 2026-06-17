from __future__ import annotations

import argparse
import statistics
import subprocess
from pathlib import Path

from export_phonetic_layer import DEFAULT_MODEL, export_phonetic
from pause_boundary_segmenter import PROFILES, PauseProfile, Unit, segment_units
from strict_train_sentences import detone_code

ROOT = Path(__file__).resolve().parents[1]
SERVER = ROOT / "runtime" / "probe" / "rime_server.exe"
USER_DIR = ROOT / "runtime" / "rime_user"
SHARED_DIR = ROOT / "runtime" / "rime_shared"
STAGING_DIR = USER_DIR / "build"


def env_path() -> str:
    return ";".join(
        [
            str(ROOT / "runtime" / "probe"),
            str(ROOT / "runtime" / "librime" / "dist" / "lib"),
            str(ROOT / "runtime" / "rime-deps" / "bin"),
        ]
    )


def rows_to_units(rows: list[dict], only_lang: str | None = None) -> list[Unit]:
    units: list[Unit] = []
    for row in rows:
        if only_lang and str(row.get("lang")) != only_lang:
            continue
        start = row.get("start_ms")
        end = row.get("end_ms")
        token = row.get("token")
        if token and start is not None and end is not None:
            units.append(Unit(token=str(token), start_ms=int(start), end_ms=int(end)))
    return units


def detone_units(units: list[Unit]) -> list[Unit]:
    return [Unit(token=detone_code(unit.token), start_ms=unit.start_ms, end_ms=unit.end_ms) for unit in units]


def looks_pure_english_rows(rows: list[dict]) -> bool:
    valid = [row for row in rows if row.get("token")]
    return bool(valid) and all(str(row.get("lang")) == "en" for row in valid)


def segment_english_units(units: list[Unit], profile: PauseProfile) -> list[str]:
    if not units:
        return []
    gaps = [max(0, cur.start_ms - prev.start_ms) for prev, cur in zip(units, units[1:])]
    small_pause_ms = profile.small_pause_ms
    if len(units) >= 24 and gaps and not any(gap >= profile.small_pause_ms for gap in gaps):
        median_gap = statistics.median(gaps)
        small_pause_ms = max(120, int(median_gap * 1.8))
    sentences: list[list[str]] = [[]]
    current_group = [units[0].token.strip().lower()]
    for prev, cur in zip(units, units[1:]):
        token = cur.token.strip().lower()
        gap = max(0, cur.start_ms - prev.start_ms)
        if gap >= profile.sentence_pause_ms:
            sentences[-1].append(" ".join(current_group))
            sentences.append([])
            current_group = [token]
        elif gap >= small_pause_ms:
            sentences[-1].append(" ".join(current_group))
            current_group = [token]
        else:
            current_group.append(token)
    if current_group:
        sentences[-1].append(" ".join(current_group))
    return ["'".join(groups) for groups in sentences if groups]


def decode_sentences(sentences: list[str], schema: str) -> list[tuple[str, str]]:
    proc = subprocess.Popen(
        [str(SERVER), str(USER_DIR), str(SHARED_DIR), str(STAGING_DIR), schema],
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
    decoded: list[tuple[str, str]] = []
    for query in sentences:
        proc.stdin.write(query + "\n")
        proc.stdin.flush()
        decoded.append((query, proc.stdout.readline().rstrip("\n")))
    proc.stdin.write("__quit__\n")
    proc.stdin.flush()
    proc.wait(timeout=10)
    return decoded


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio")
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL))
    parser.add_argument("--profile", choices=sorted(PROFILES), default="mixed")
    parser.add_argument("--schema", default="wangcai_master_strict_trained")
    parser.add_argument("--small-ms", type=int)
    parser.add_argument("--sentence-ms", type=int)
    parser.add_argument("--long-ms", type=int)
    parser.add_argument("--detone", action="store_true", help="force tone-less query; default keeps tones and only naturally tone-less units remain tone-less")
    args = parser.parse_args()

    base = PROFILES[args.profile]
    profile = PauseProfile(
        args.small_ms or base.small_pause_ms,
        args.sentence_ms or base.sentence_pause_ms,
        args.long_ms or base.long_pause_ms,
    )
    data = export_phonetic(Path(args.audio), Path(args.model_dir))
    units = rows_to_units(data["units"])
    if args.detone:
        units = detone_units(units)
    if looks_pure_english_rows(data["units"]):
        import english_hallelujah_decode as en_decode

        english_units = rows_to_units(data["units"], only_lang="en")
        whole_query = " ".join(unit.token.strip().lower() for unit in english_units if unit.token.strip())
        adapter = en_decode.HallelujahAdapter()
        exact_text = en_decode.decode_exact_query(whole_query, adapter)
        if exact_text:
            decoded = [(whole_query, exact_text)]
        else:
            sentences = segment_english_units(english_units, PROFILES["en"])
            decoded = [(query, en_decode.decode_query(query, adapter)) for query in sentences]
    else:
        sentences = segment_units(units, profile)
        decoded = decode_sentences(sentences, args.schema)
        if not args.detone and any(not text for _, text in decoded):
            fallback_sentences = segment_units(detone_units(units), profile)
            fallback_decoded = decode_sentences(fallback_sentences, args.schema)
            decoded = [
                original if original[1] else fallback
                for original, fallback in zip(decoded, fallback_decoded)
            ]
    print("RAW_PHONETIC=" + data["raw"])
    print("UNITS=" + " ".join(row["token"] for row in data["units"]))
    for query, text in decoded:
        print(f"RIME\t{query}\t{text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
