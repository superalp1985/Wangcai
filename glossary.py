"""Local terminology storage used to improve offline meeting translation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from app_paths import GLOSSARY_PATH, ensure_data_dirs


@dataclass
class GlossaryTerm:
    source: str
    target: str
    note: str = ""


class GlossaryStore:
    def __init__(self, path: str | Path = GLOSSARY_PATH):
        ensure_data_dirs()
        self.path = Path(path)

    def load_terms(self) -> list[GlossaryTerm]:
        if not self.path.exists():
            return []
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return []
        terms = []
        for item in raw if isinstance(raw, list) else []:
            source = str(item.get("source", "")).strip()
            target = str(item.get("target", "")).strip()
            note = str(item.get("note", "")).strip()
            if source and target:
                terms.append(GlossaryTerm(source, target, note))
        return terms

    def save_terms(self, terms: list[GlossaryTerm]) -> None:
        ensure_data_dirs()
        data = [term.__dict__ for term in terms if term.source.strip() and term.target.strip()]
        self.path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def prompt_lines(self, limit: int = 60) -> list[str]:
        lines = []
        for term in self.load_terms()[:limit]:
            suffix = f" ({term.note})" if term.note else ""
            lines.append(f"- {term.source} => {term.target}{suffix}")
        return lines
