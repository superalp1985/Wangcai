"""Conservative English ASR normalization for Wangcai.

Only deterministic, low-risk rules live here. No broad spell correction and no
phonetic guessing: ASR errors must not be amplified by the postprocessor.
"""
from __future__ import annotations

import re


class EnglishASRNormalizer:
    """Small rule/lookup normalizer for pure-English ASR output."""

    ACRONYMS = {
        "a i": "AI",
        "a p i": "API",
        "a s r": "ASR",
        "c e o": "CEO",
        "c f o": "CFO",
        "c i": "CI",
        "c d": "CD",
        "c p u": "CPU",
        "g p u": "GPU",
        "h r": "HR",
        "i o s": "iOS",
        "i t": "IT",
        "k p i": "KPI",
        "l l m": "LLM",
        "m l": "ML",
        "m v p": "MVP",
        "o k": "OK",
        "p c": "PC",
        "p r": "PR",
        "q a": "QA",
        "q p s": "QPS",
        "r o i": "ROI",
        "s d k": "SDK",
        "s l a": "SLA",
        "s q l": "SQL",
        "u i": "UI",
        "u x": "UX",
        "v p": "VP",
        "v p n": "VPN",
    }

    PHRASE_FIXES = {
        "use her interface": "user interface",
        "user interfere": "user interface",
        "delivery check list": "delivery checklist",
        "check list": "checklist",
        "data base": "database",
        "back end": "backend",
        "front end": "frontend",
        "real time": "real-time",
        "stand up meeting": "standup meeting",
        "follow up": "follow-up",
        "road map": "roadmap",
        "time line": "timeline",
        "work flow": "workflow",
    }

    CASE_TERMS = {
        "ai": "AI",
        "api": "API",
        "asr": "ASR",
        "ceo": "CEO",
        "cfo": "CFO",
        "ci": "CI",
        "cpu": "CPU",
        "gpu": "GPU",
        "hr": "HR",
        "ios": "iOS",
        "kpi": "KPI",
        "llm": "LLM",
        "ml": "ML",
        "mvp": "MVP",
        "ok": "OK",
        "pc": "PC",
        "qa": "QA",
        "qps": "QPS",
        "roi": "ROI",
        "sdk": "SDK",
        "sla": "SLA",
        "sql": "SQL",
        "ui": "UI",
        "ux": "UX",
        "vpn": "VPN",
        "github": "GitHub",
        "javascript": "JavaScript",
        "typescript": "TypeScript",
        "python": "Python",
        "react": "React",
        "redis": "Redis",
        "mongodb": "MongoDB",
        "postgresql": "PostgreSQL",
        "mysql": "MySQL",
        "windows": "Windows",
    }

    FILLER_PATTERNS = [
        r"^(?:um+|uh+|hmm+|mm+|mhm+|嗯+|啊+|呃+)[\s,.!?]*$",
        r"^(?:um+|uh+|hmm+|mm+|mhm+)[\s,]+",
    ]

    def normalize(self, text: str) -> str:
        text = text or ""
        if not text:
            return ""
        text = self._strip_quotes(text)
        text = self._drop_filler_only(text)
        if not text:
            return ""
        text = self._merge_spelled_acronyms(text)
        text = self._apply_phrase_fixes(text)
        text = self._normalize_case_terms(text)
        return text

    @staticmethod
    def _strip_quotes(text: str) -> str:
        return re.sub(r"['\"]([A-Za-z][A-Za-z-]*)['\"]", r"\1", text)

    @staticmethod
    def _normalize_spaces(text: str) -> str:
        return text

    def _drop_filler_only(self, text: str) -> str:
        for pattern in self.FILLER_PATTERNS:
            text = re.sub(pattern, "", text, flags=re.IGNORECASE).strip()
        return text

    def _merge_spelled_acronyms(self, text: str) -> str:
        for src, dst in sorted(self.ACRONYMS.items(), key=lambda item: len(item[0]), reverse=True):
            pattern = r"(?<![A-Za-z])" + r"\s+".join(map(re.escape, src.split())) + r"(?![A-Za-z])"
            text = re.sub(pattern, dst, text, flags=re.IGNORECASE)
        # Generic fallback for 2-6 isolated letters: "x y z" -> "XYZ".
        text = re.sub(
            r"(?<![A-Za-z])([A-Za-z])((?:\s+[A-Za-z](?![A-Za-z])){1,5})",
            lambda m: (m.group(1) + m.group(2)).replace(" ", "").upper(),
            text,
        )
        return text

    def _apply_phrase_fixes(self, text: str) -> str:
        for src, dst in self.PHRASE_FIXES.items():
            text = re.sub(r"(?<![A-Za-z])" + re.escape(src) + r"(?![A-Za-z])", dst, text, flags=re.IGNORECASE)
        return text

    def _normalize_case_terms(self, text: str) -> str:
        def replace(match: re.Match) -> str:
            word = match.group(0)
            return self.CASE_TERMS.get(word.lower(), word)
        return re.sub(r"\b[A-Za-z][A-Za-z0-9+#.-]*\b", replace, text)
