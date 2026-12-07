"""Robust launcher for Wangcai (llama.cpp backend, fully local)."""

from __future__ import annotations

import os
import subprocess
import sys
import time
import traceback
import ctypes
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
LOG_PATH = DATA_DIR / "startup.log"
PID_PATH = DATA_DIR / "wangcai_main.pid"


class StartupSplash:
    def __init__(self):
        self.app = None
        self.dialog = None
        self.label = None
        self.bar = None
        try:
            from PySide6.QtCore import Qt
            from PySide6.QtGui import QFont
            from PySide6.QtWidgets import QApplication, QDialog, QLabel, QProgressBar, QVBoxLayout

            self.app = QApplication.instance() or QApplication([])
            self.dialog = QDialog()
            self.dialog.setWindowTitle("旺财启动中")
            self.dialog.setWindowFlags(Qt.Dialog | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
            self.dialog.setFixedSize(480, 210)
            layout = QVBoxLayout(self.dialog)
            layout.setContentsMargins(32, 28, 32, 28)
            layout.setSpacing(16)

            title = QLabel("旺财正在启动")
            title.setAlignment(Qt.AlignCenter)
            title.setFont(QFont("Microsoft YaHei UI", 18, QFont.Bold))
            self.label = QLabel("正在准备本地模型...")
            self.label.setAlignment(Qt.AlignCenter)
            self.label.setWordWrap(True)
            self.label.setFont(QFont("Microsoft YaHei UI", 10))
            self.bar = QProgressBar()
            self.bar.setRange(0, 100)
            self.bar.setValue(8)
            self.bar.setTextVisible(False)

            layout.addStretch()
            layout.addWidget(title)
            layout.addWidget(self.label)
            layout.addWidget(self.bar)
            layout.addStretch()
            self.dialog.setStyleSheet(
                "QDialog{background:#f7f7f5;border:1px solid #d9dee7;}"
                "QLabel{color:#20242c;}"
                "QProgressBar{height:10px;border:1px solid #cfd5df;border-radius:5px;background:#eceff3;}"
                "QProgressBar::chunk{border-radius:5px;background:#f2b642;}"
            )
            self.dialog.show()
            self.app.processEvents()
        except Exception:
            self.app = None
            self.dialog = None
            self.label = None
            self.bar = None

    def step(self, text: str, value: int | None = None) -> None:
        if self.label and self.app:
            self.label.setText(text)
            if self.bar and value is not None:
                self.bar.setValue(max(0, min(100, int(value))))
            self.app.processEvents()

    def close(self) -> None:
        if self.dialog and self.app:
            self.dialog.close()
            self.app.processEvents()


def log(message: str) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(f"[{datetime.now().isoformat(timespec='seconds')}] {message}\n")


def pythonw_for_current() -> Path:
    exe = Path(sys.executable)
    if exe.name.lower() == "python.exe":
        candidate = exe.with_name("pythonw.exe")
        if candidate.exists():
            return candidate
    return exe


def hidden_startupinfo() -> subprocess.STARTUPINFO | None:
    if os.name != "nt":
        return None
    info = subprocess.STARTUPINFO()
    info.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    info.wShowWindow = subprocess.SW_HIDE
    return info


def is_wangcai_running() -> bool:
    if os.name != "nt":
        return False
    try:
        pid = int(PID_PATH.read_text(encoding="utf-8").strip())
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
        if not handle:
            PID_PATH.unlink(missing_ok=True)
            return False
        try:
            return kernel32.WaitForSingleObject(handle, 0) == 0x00000102  # WAIT_TIMEOUT
        finally:
            kernel32.CloseHandle(handle)
    except Exception:
        return False


def bring_existing_window_to_front() -> bool:
    if os.name != "nt":
        return False
    user32 = ctypes.windll.user32
    candidates: list[int] = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    def enum_proc(hwnd, _lparam):
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value or ""
        if "旺财" in title or "Wangcai" in title:
            candidates.append(int(hwnd))
        return True

    try:
        user32.EnumWindows(enum_proc, 0)
        if not candidates:
            return False
        hwnd = candidates[0]
        user32.ShowWindow(hwnd, 9)  # SW_RESTORE
        user32.SetForegroundWindow(hwnd)
        return True
    except Exception:
        return False


def verify_dependencies() -> None:
    required = ["PySide6", "requests", "numpy"]
    missing = []
    for module in required:
        try:
            __import__(module)
        except Exception as exc:
            missing.append(f"{module} ({exc})")
    if missing:
        raise RuntimeError("Missing runtime dependencies: " + ", ".join(missing))


def verify_runtime_files(splash: StartupSplash | None = None) -> None:
    sys.path.insert(0, str(ROOT))
    from app_paths import find_llama_dir, find_speech_enhancement_model, find_translation_model

    model = find_translation_model()
    llama = find_llama_dir() / "llama-server.exe"
    noise_model = find_speech_enhancement_model()
    problems = []
    if not model.exists():
        problems.append(f"翻译模型缺失: {model}")
    if not llama.exists():
        problems.append(f"llama-server 缺失: {llama}")
    if not noise_model.exists():
        problems.append(f"AI 降噪模型缺失: {noise_model}")
    if problems:
        raise RuntimeError("; ".join(problems))
    if splash:
        splash.step(f"翻译模型: {model.name}", 30)
    log(f"translation model: {model}")
    log(f"llama runtime: {llama.parent}")
    log(f"speech enhancement model: {noise_model}")


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    log("launcher start (llama backend)")
    if is_wangcai_running():
        if bring_existing_window_to_front():
            log("launcher exit: Wangcai already running")
            return 0
        PID_PATH.unlink(missing_ok=True)
        log("stale Wangcai PID removed; no visible window found")
    try:
        verify_dependencies()
        verify_runtime_files(None)

        pythonw = pythonw_for_current()
        app = ROOT / "main_window.py"
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"

        stdout = (DATA_DIR / "app_stdout.log").open("a", encoding="utf-8")
        stderr = (DATA_DIR / "app_stderr.log").open("a", encoding="utf-8")
        subprocess.Popen(
            [str(pythonw), str(app)],
            cwd=str(ROOT),
            env=env,
            stdout=stdout,
            stderr=stderr,
            creationflags=0,
            startupinfo=None,
        )
        log(f"started app with {pythonw}")
        return 0
    except Exception:
        error = traceback.format_exc()
        log(error)
        print("Startup failed, details written to", LOG_PATH)
        print(error)
        if sys.stdin and sys.stdin.isatty():
            input("Press Enter to exit...")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

