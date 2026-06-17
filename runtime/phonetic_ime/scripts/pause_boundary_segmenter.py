from __future__ import annotations

import argparse
import statistics
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PauseProfile:
    small_pause_ms: int
    sentence_pause_ms: int
    long_pause_ms: int


PROFILES = {
    "zh": PauseProfile(220, 650, 1100),
    "en": PauseProfile(250, 700, 1200),
    "mixed": PauseProfile(240, 680, 1150),
}


@dataclass
class Unit:
    token: str
    start_ms: int
    end_ms: int


def normalize_token(token: str) -> str:
    return "".join(ch for ch in token.strip().lower() if not ch.isspace())


def parse_units(path: Path) -> list[Unit]:
    units: list[Unit] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 3:
            raise ValueError(f"bad line: {raw!r}; expected: token start_ms end_ms")
        token, start, end = parts[0], int(float(parts[1])), int(float(parts[2]))
        units.append(Unit(token=token, start_ms=start, end_ms=end))
    units.sort(key=lambda item: (item.start_ms, item.end_ms))
    return units


def segment_units(units: list[Unit], profile: PauseProfile) -> list[str]:
    if not units:
        return []
    end_gaps = [max(0, cur.start_ms - prev.end_ms) for prev, cur in zip(units, units[1:])]
    start_gaps = [max(0, cur.start_ms - prev.start_ms) for prev, cur in zip(units, units[1:])]
    use_start_gap = bool(start_gaps) and max(end_gaps or [0]) == 0
    gaps = start_gaps if use_start_gap else end_gaps
    small_pause_ms = profile.small_pause_ms
    if use_start_gap and len(units) >= 18 and gaps:
        median_gap = statistics.median(gaps)
        small_pause_ms = max(160, int(median_gap * 1.5))
    elif len(units) >= 18 and gaps and not any(gap >= profile.small_pause_ms for gap in gaps):
        median_gap = statistics.median(gaps)
        small_pause_ms = max(160, int(median_gap * 1.5))
    sentences: list[list[str]] = [[]]
    current_group = normalize_token(units[0].token)
    for prev, cur in zip(units, units[1:]):
        token = normalize_token(cur.token)
        boundary_gap = max(0, cur.start_ms - prev.end_ms)
        gap = max(0, cur.start_ms - (prev.start_ms if use_start_gap else prev.end_ms))
        if boundary_gap >= profile.sentence_pause_ms:
            if current_group:
                sentences[-1].append(current_group)
            sentences.append([])
            current_group = token
        elif gap >= small_pause_ms:
            if current_group:
                sentences[-1].append(current_group)
            current_group = token
        else:
            current_group += token
    if current_group:
        sentences[-1].append(current_group)
    return ["'".join(groups) for groups in sentences if groups]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="token timing file: token start_ms end_ms")
    parser.add_argument("--profile", choices=sorted(PROFILES), default="mixed")
    parser.add_argument("--small-ms", type=int)
    parser.add_argument("--sentence-ms", type=int)
    parser.add_argument("--long-ms", type=int)
    args = parser.parse_args()

    base = PROFILES[args.profile]
    profile = PauseProfile(
        args.small_ms or base.small_pause_ms,
        args.sentence_ms or base.sentence_pause_ms,
        args.long_ms or base.long_pause_ms,
    )
    for sentence in segment_units(parse_units(Path(args.input)), profile):
        print(sentence)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
