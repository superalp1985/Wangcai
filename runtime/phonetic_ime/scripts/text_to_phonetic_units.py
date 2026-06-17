from __future__ import annotations

import argparse
import re
from pathlib import Path

from pypinyin import Style, pinyin


def text_to_units(text: str) -> list[str]:
    units: list[str] = []
    for part in re.findall(r"[\u4e00-\u9fff]+|[A-Za-z0-9+#.-]+", text):
        if re.fullmatch(r"[\u4e00-\u9fff]+", part):
            for item in pinyin(part, style=Style.TONE3, heteronym=False, neutral_tone_with_five=True):
                if item:
                    units.append(item[0].replace("u:", "v"))
        else:
            # Temporary fallback for current experiment: keep English literal.
            # Real ASR phoneme output should replace this with ARPAbet units.
            units.append(part.lower())
    return units


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("text", nargs="*")
    parser.add_argument("--file")
    args = parser.parse_args()
    if args.file:
        lines = Path(args.file).read_text(encoding="utf-8").splitlines()
        for line in lines:
            print(" ".join(text_to_units(line)))
    else:
        print(" ".join(text_to_units(" ".join(args.text))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
