"""Qt workers for the optional Qwen background lane."""

from __future__ import annotations

from pathlib import Path

from qt_compat import QThread, Signal


def _fallback_summary(lines: list[str]) -> str:
    cleaned = []
    seen = set()
    for line in lines:
        line = str(line).strip()
        if not line or line in seen:
            continue
        seen.add(line)
        cleaned.append(line)
        if len(cleaned) >= 30:
            break
    body = "\n\n".join(cleaned) if cleaned else "No records."
    return (
        "# 中文摘要\n\n"
        "Qwen returned an empty answer, so Wangcai exported a conservative bilingual local summary.\n\n"
        "## 关键记录\n\n"
        f"{body}\n\n"
        "## 待办事项\n\n"
        "- 请人工复核上方关键记录。\n\n"
        "## 风险 / 问题\n\n"
        "- 模型摘要不可用，本段为本地保守兜底摘要。\n\n"
        "# English Summary\n\n"
        "Qwen returned an empty answer, so Wangcai exported a conservative bilingual local summary.\n\n"
        "## Key Records\n\n"
        f"{body}\n\n"
        "## Action Items\n\n"
        "- Review the key records above.\n\n"
        "## Risks / Questions\n\n"
        "- No model-generated risks were available.\n"
    )


class QwenLoadWorker(QThread):
    loaded = Signal(bool, str)

    def __init__(self, enhancer):
        super().__init__()
        self.enhancer = enhancer

    def run(self) -> None:
        ok = False
        message = ""
        try:
            ok = bool(self.enhancer.load(timeout_sec=120))
            message = "Qwen ready" if ok else (self.enhancer.last_error or "Qwen load failed")
        except Exception as exc:
            message = str(exc)
        self.loaded.emit(ok, message)


class QwenPatchWorker(QThread):
    finished_patch = Signal(object)
    error_occurred = Signal(str)

    def __init__(self, enhancer, entry_id: str, source_text: str, translated_text: str, target_lang: str):
        super().__init__()
        self.enhancer = enhancer
        self.entry_id = entry_id
        self.source_text = source_text
        self.translated_text = translated_text
        self.target_lang = target_lang

    def run(self) -> None:
        try:
            result = self.enhancer.suggest_patches_and_rewrite(
                self.source_text,
                self.translated_text,
                self.target_lang,
            )
            result["entry_id"] = self.entry_id
            result["original_source"] = self.source_text
            result["original_translation"] = self.translated_text
            self.finished_patch.emit(result)
        except Exception as exc:
            self.error_occurred.emit(str(exc))


class QwenSummaryWorker(QThread):
    finished_summary = Signal(str, str)
    error_occurred = Signal(str)

    def __init__(self, enhancer, lines: list[str], output_path: str | Path):
        super().__init__()
        self.enhancer = enhancer
        self.lines = lines
        self.output_path = Path(output_path)

    def run(self) -> None:
        try:
            text = self.enhancer.summarize_session(self.lines)
            if not str(text).strip():
                text = _fallback_summary(self.lines)
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            self.output_path.write_text(text, encoding="utf-8")
            self.finished_summary.emit(str(self.output_path), text)
        except Exception as exc:
            self.error_occurred.emit(str(exc))
