"""Prompt context trimming for local translation."""

from __future__ import annotations


class ContextManager:
    def __init__(self, max_chars: int = 1800, max_pairs: int = 4):
        self.max_chars = max_chars
        self.max_pairs = max_pairs

    def build(self, entries, target_lang: str | None = None) -> list[dict[str, str]]:
        pairs = []
        for entry in entries:
            if isinstance(entry, dict):
                src = entry.get("source_text") or entry.get("src") or ""
                tgt = entry.get("translated_text") or entry.get("tgt") or ""
                entry_target = entry.get("target_lang") or ""
            else:
                src = getattr(entry, "source_text", "")
                tgt = getattr(entry, "translated_text", "")
                entry_target = getattr(entry, "target_lang", "")
            if target_lang and entry_target and entry_target != target_lang:
                pairs = []
                continue
            if src or tgt:
                pairs.append({"source": src, "target": tgt})

        pairs = pairs[-self.max_pairs:]
        while self._estimate_chars(pairs) > self.max_chars and pairs:
            pairs.pop(0)
        return pairs

    @staticmethod
    def _estimate_chars(pairs: list[dict[str, str]]) -> int:
        return sum(len(p["source"]) + len(p["target"]) + 12 for p in pairs)
