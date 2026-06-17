"""Wangcai offline meeting translator."""

from __future__ import annotations

import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

from qt_compat import (
    Qt,
    QTimer,
    QThread,
    QIcon,
    QImage,
    QPixmap,
    QFont,
    QMainWindow,
    QWidget,
    QDialog,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QCheckBox,
    QPushButton,
    QListWidget,
    QListWidgetItem,
    QTextEdit,
    QStatusBar,
    QMessageBox,
    QSplitter,
    QScrollArea,
    QGroupBox,
    QFrame,
    QSlider,
    QApplication,
    QFileDialog,
    QInputDialog,
    Signal,
)

from asr_engine import ASREngine, ASRFallbackEngine, VoiceRecorder
from async_translation_worker import AsyncTranslationWorker
from app_paths import APP_DIR, ICON_PATH, LOGO_PATH, MODELS_DIR, ensure_data_dirs
from context_manager import ContextManager
from glossary import GlossaryStore, GlossaryTerm
from local_translator import LocalTranslator, TranslationPool
from qwen_enhancer import QwenEnhancer
from qwen_workers import QwenLoadWorker, QwenPatchWorker, QwenSummaryWorker
from session_store import EntryRecord, SessionRecord, SessionStore


ensure_data_dirs()
PID_PATH = APP_DIR / "data" / "wangcai_main.pid"
MAIN_STARTUP_LOG = APP_DIR / "data" / "main_window_startup.log"


def startup_log(message: str) -> None:
    try:
        MAIN_STARTUP_LOG.parent.mkdir(parents=True, exist_ok=True)
        with MAIN_STARTUP_LOG.open("a", encoding="utf-8") as fh:
            fh.write(f"[{datetime.now().isoformat(timespec='seconds')}] {message}\n")
    except Exception:
        pass


class LoadingDialog(QDialog):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("旺财正在启动")
        self.setWindowIcon(QIcon(str(ICON_PATH)))
        self.setFixedSize(520, 300)
        self.setWindowFlags(Qt.Dialog | Qt.FramelessWindowHint)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(36, 28, 36, 28)
        layout.setSpacing(14)

        logo = QLabel()
        logo.setAlignment(Qt.AlignCenter)
        pix = QPixmap(str(LOGO_PATH))
        if not pix.isNull():
            logo.setPixmap(pix.scaled(72, 72, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        layout.addWidget(logo)

        title = QLabel("旺财")
        title.setAlignment(Qt.AlignCenter)
        title.setFont(QFont("Microsoft YaHei UI", 24, QFont.Bold))
        layout.addWidget(title)

        subtitle = QLabel("离线会议翻译工作台")
        subtitle.setAlignment(Qt.AlignCenter)
        subtitle.setFont(QFont("Microsoft YaHei UI", 11))
        layout.addWidget(subtitle)

        self.step_label = QLabel("准备启动...")
        self.step_label.setAlignment(Qt.AlignCenter)
        self.step_label.setFont(QFont("Microsoft YaHei UI", 10))
        layout.addWidget(self.step_label)
        layout.addStretch()

        self.setStyleSheet(
            """
            QDialog { background: #f7f7f5; border: 1px solid #2b2b2b; }
            QLabel { color: #202020; }
            """
        )

    def set_step(self, text: str) -> None:
        self.step_label.setText(text)
        QApplication.processEvents()


class RuntimeLoader(QThread):
    progress = Signal(str)  # type: ignore[name-defined]
    loaded = Signal(object, object, object)  # translator, asr_engine, startup_messages

    def run(self) -> None:
        startup_messages = []
        translator = TranslationPool()
        asr_engine = None
        try:
            self.progress.emit("正在加载本地翻译模型池...")
            if translator.load(progress=self.progress.emit, timeout_sec=180):
                startup_messages.append("本地翻译模型池已加载")
            else:
                startup_messages.append(translator.last_error or "本地翻译模型未就绪")

            self.progress.emit("正在加载 ASR 热备模型...")
            try:
                asr_engine = ASRFallbackEngine(
                    model_dir=str(MODELS_DIR / "sherpa-onnx-paraformer-zh-2023-09-14"),
                    en_model_dir=str(MODELS_DIR / "en"),
                )
                asr_engine.init_async()
                deadline = time.time() + 90
                while not getattr(asr_engine, "fully_initialized", asr_engine.initialized) and time.time() < deadline:
                    time.sleep(0.1)
                ready_count = getattr(asr_engine, "ready_count", 1 if asr_engine.initialized else 0)
                total_count = getattr(asr_engine, "total_count", 1)
                startup_messages.append(
                    f"ASR 热备已加载 {ready_count}/{total_count}" if asr_engine.initialized else "ASR 加载超时"
                )
            except Exception as exc:
                startup_messages.append(f"ASR 加载失败：{exc}")
        except Exception as exc:
            startup_messages.append(f"运行时加载失败：{exc}")
        self.loaded.emit(translator, asr_engine, startup_messages)


class WangcaiMainWindow(QMainWindow):
    asr_sentence_received = Signal(str, str, object, float, bool)  # type: ignore[name-defined]
    asr_activity_received = Signal(object)  # type: ignore[name-defined]

    def __init__(
        self,
        translator: LocalTranslator | None = None,
        asr_engine: ASREngine | None = None,
        startup_messages: list[str] | None = None,
    ):
        super().__init__()
        startup_log("WangcaiMainWindow.__init__ begin")
        self.store = SessionStore()
        startup_log("SessionStore ready")
        self.glossary_store = GlossaryStore()
        self.context_manager = ContextManager(max_chars=6000)
        self.translator = translator or TranslationPool()
        startup_log("TranslationPool placeholder ready")
        self.asr_engine = asr_engine
        self.startup_messages = startup_messages or []
        self.runtime_loader = None
        self.translation_health = {"zh_en": "unknown", "en_zh": "unknown"}

        self.current_session: SessionRecord | None = None
        self.current_speaker = 1
        self.is_running = False
        self.paused = False
        self.recorder = None
        self.workers: list[AsyncTranslationWorker] = []
        self.qwen_enhancer = QwenEnhancer()
        self.qwen_workers: list[QThread] = []
        self.qwen_ready = False
        self.qwen_loading = False
        self.qwen_patch_busy = False
        self.background_task_running = False
        self.summary_loading_dialog = None
        self.session_page_size = 80
        self.loaded_oldest_timestamp: str | None = None
        self.session_has_more_entries = False
        self.loading_older_entries = False
        self.entry_widgets: dict[int, dict[str, object]] = {}
        self.fullscreen_log_dialog = None
        self.fullscreen_source_layout = None
        self.fullscreen_target_layout = None
        self.fullscreen_entry_widgets: dict[int, dict[str, object]] = {}
        self.fullscreen_log_scroll = None
        self.fullscreen_pause_btn = None
        self.asr_text_buffer: list[str] = []
        self.asr_buffer_started_at = 0.0
        self.asr_buffer_new_speaker = False
        self.asr_preview_item = None
        self.asr_skeleton_blocks = 0
        self.asr_skeleton_target_blocks = 0
        self.asr_last_skeleton_update = 0.0

        self.ui_stream_timers = []
        self.noise_level = 5.0
        self.mic_gain = 1.6
        self.auto_audio_tune = True
        self.log_autoscroll = True
        self.fullscreen_log_autoscroll = True
        self.log_scroll_last_max = 0
        self.fullscreen_scroll_last_max = 0
        self.demo_prompt_hidden = False
        self.asr_flush_timer = QTimer()
        self.asr_flush_timer.setSingleShot(True)
        self.asr_flush_timer.setInterval(1800)
        self.asr_flush_timer.timeout.connect(self._flush_asr_buffer_timeout)
        self.asr_sentence_received.connect(self._handle_asr_sentence)
        self.asr_activity_received.connect(self._handle_asr_activity)

        self.setWindowTitle("旺财 - 离线会议翻译")
        self.setWindowIcon(QIcon(str(ICON_PATH)))
        self._fit_initial_window_to_screen()
        self.setup_ui()
        startup_log("setup_ui done")
        self.apply_style()
        startup_log("apply_style done")
        self._ensure_session()
        self.refresh_sessions()
        self.load_session(self.current_session.id)
        startup_log("session loaded")
        if not (self.translator.loaded and self.asr_engine and self.asr_engine.initialized):
            QTimer.singleShot(150, self._start_runtime_loader)
        else:
            QTimer.singleShot(900, self._show_startup_overview)
        QTimer.singleShot(1200, self._start_qwen_loader)
        for delay in (250, 1000, 2500):
            QTimer.singleShot(delay, self._force_visible)

    def _force_visible(self) -> None:
        self.showNormal()
        self.setWindowState(self.windowState() & ~Qt.WindowMinimized | Qt.WindowActive)
        self.raise_()
        self.activateWindow()
        startup_log(f"force_visible visible={self.isVisible()} minimized={self.isMinimized()}")

    def _start_runtime_loader(self) -> None:
        if self.runtime_loader and self.runtime_loader.isRunning():
            return
        self.status_bar.showMessage("旺财正在后台加载本地模型...")
        self.runtime_loader = RuntimeLoader()
        self.runtime_loader.progress.connect(self._on_runtime_load_progress)
        self.runtime_loader.loaded.connect(self._on_runtime_loaded)
        self.runtime_loader.start()

    def _on_runtime_load_progress(self, message: str) -> None:
        self.status_bar.showMessage(message)
        if hasattr(self, "device_status"):
            self.device_status.setText(f"正在加载...\n{message}")

    def _on_runtime_loaded(self, translator, asr_engine, startup_messages) -> None:
        old_translator = self.translator
        if old_translator is not translator:
            try:
                old_translator.stop()
            except Exception:
                pass
        self.translator = translator
        self.asr_engine = asr_engine
        self.startup_messages = list(startup_messages or [])
        self._refresh_runtime_status()
        self._show_startup_overview()

    def _start_qwen_loader(self) -> None:
        if self.qwen_ready or self.qwen_loading:
            return
        self.qwen_loading = True
        worker = QwenLoadWorker(self.qwen_enhancer)
        worker.loaded.connect(lambda ok, msg, w=worker: self._on_qwen_loaded(w, ok, msg))
        worker.finished.connect(lambda w=worker: self._cleanup_qwen_worker(w))
        self.qwen_workers.append(worker)
        worker.start()

    def _on_qwen_loaded(self, worker, ok: bool, message: str) -> None:
        self.qwen_loading = False
        self.qwen_ready = bool(ok)
        self.status_bar.showMessage(message)
        self._refresh_runtime_status()

    def _fit_initial_window_to_screen(self) -> None:
        screen = QApplication.primaryScreen()
        if not screen:
            self.resize(1180, 760)
            return
        rect = screen.availableGeometry()
        width = min(1060, max(920, rect.width() - 180))
        height = min(780, max(680, rect.height() - 100))
        self.resize(width, height)
        self.move(rect.x() + 24, rect.y() + 48)

    def setup_ui(self) -> None:
        top_bar = QFrame()
        top_bar.setObjectName("topBar")
        top_bar.setFixedHeight(66)
        top_layout = QHBoxLayout(top_bar)
        top_layout.setContentsMargins(16, 10, 16, 10)
        top_layout.setSpacing(10)

        logo = QLabel()
        pix = QPixmap(str(LOGO_PATH))
        if not pix.isNull():
            logo.setPixmap(pix.scaled(42, 42, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        top_layout.addWidget(logo)

        title_block = QVBoxLayout()
        title_block.setSpacing(0)
        title = QLabel("旺财")
        title.setFont(QFont("Microsoft YaHei UI", 17, QFont.Bold))
        title.setObjectName("appTitle")
        subtitle = QLabel("离线会议实时翻译工作台")
        subtitle.setObjectName("appSubtitle")
        title_block.addWidget(title)
        title_block.addWidget(subtitle)
        top_layout.addLayout(title_block)
        top_layout.addSpacing(10)

        self.new_session_btn = QPushButton("新会议")
        self.rename_session_btn = QPushButton("重命名")
        self.delete_session_btn = QPushButton("删除")
        self.start_btn = QPushButton("开始")
        self.pause_btn = QPushButton("暂停")
        self.reset_btn = QPushButton("会议结束")
        self.demo_btn = QPushButton("演示")
        self.export_btn = QPushButton("导出")
        self.glossary_btn = QPushButton("术语表")
        self.start_btn.setObjectName("primaryButton")
        self.demo_btn.setObjectName("accentButton")
        self.delete_session_btn.setObjectName("dangerButton")

        for btn in (
            self.new_session_btn,
            self.rename_session_btn,
            self.delete_session_btn,
            self.start_btn,
            self.pause_btn,
            self.reset_btn,
            self.demo_btn,
            self.export_btn,
            self.glossary_btn,
        ):
            btn.setFont(QFont("Microsoft YaHei UI", 10))
            top_layout.addWidget(btn)

        self.new_session_btn.clicked.connect(self.on_new_session)
        self.rename_session_btn.clicked.connect(self.on_rename_session)
        self.delete_session_btn.clicked.connect(self.on_delete_session)
        self.start_btn.clicked.connect(self.on_start)
        self.pause_btn.clicked.connect(self.on_pause)
        self.reset_btn.clicked.connect(self.on_reset)
        self.demo_btn.clicked.connect(self.on_demo)
        self.export_btn.clicked.connect(self.on_export)
        self.summary_btn = QPushButton("Summary")
        self.summary_btn.setFont(QFont("Microsoft YaHei UI", 10))
        self.summary_btn.clicked.connect(self.on_summary_export)
        top_layout.addWidget(self.summary_btn)
        self.glossary_btn.clicked.connect(self.on_glossary)

        top_layout.addStretch()
        self.model_status = QLabel("模型：未就绪")
        self.model_status.setObjectName("statusPill")
        top_layout.addWidget(self.model_status)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setHandleWidth(2)

        session_panel = QWidget()
        session_panel.setObjectName("sidePanel")
        session_panel.setMinimumWidth(190)
        session_layout = QVBoxLayout(session_panel)
        session_layout.setContentsMargins(14, 14, 10, 14)
        session_title = QLabel("会议 Session")
        session_title.setObjectName("panelTitle")
        session_layout.addWidget(session_title)
        self.session_list = QListWidget()
        self.session_list.currentItemChanged.connect(self._on_session_selected)
        session_layout.addWidget(self.session_list)
        splitter.addWidget(session_panel)

        center_panel = QWidget()
        center_panel.setObjectName("centerPanel")
        center_panel.setMinimumWidth(400)
        center_layout = QVBoxLayout(center_panel)
        center_layout.setContentsMargins(12, 14, 12, 14)
        header_row = QHBoxLayout()
        header = QLabel("实时翻译记录")
        header.setObjectName("panelTitle")
        header_badge = QLabel("本地离线处理")
        header_badge.setObjectName("subtleBadge")
        header_row.addWidget(header)
        header_row.addStretch()
        self.fullscreen_log_btn = QPushButton("全屏")
        self.fullscreen_log_btn.clicked.connect(self.show_fullscreen_log)
        header_row.addWidget(self.fullscreen_log_btn)
        header_row.addWidget(header_badge)
        center_layout.addLayout(header_row)
        self.empty_state = QFrame()
        self.empty_state.setObjectName("emptyState")
        empty_layout = QVBoxLayout(self.empty_state)
        empty_layout.setContentsMargins(22, 24, 22, 24)
        empty_layout.setSpacing(10)
        empty_title = QLabel("准备开始一场离线会议翻译")
        empty_title.setObjectName("emptyTitle")
        empty_desc = QLabel("点击“开始”使用麦克风实时翻译；点击“演示”可直接查看会议翻译效果。")
        empty_desc.setWordWrap(True)
        empty_desc.setObjectName("emptyDesc")
        empty_actions = QHBoxLayout()
        empty_demo_btn = QPushButton("运行演示")
        empty_demo_btn.setObjectName("accentButton")
        empty_demo_btn.clicked.connect(self.on_demo)
        empty_cancel_btn = QPushButton("取消")
        empty_cancel_btn.clicked.connect(self.on_cancel_demo_prompt)
        empty_actions.addWidget(empty_demo_btn)
        empty_actions.addWidget(empty_cancel_btn)
        empty_actions.addStretch()
        empty_layout.addWidget(empty_title)
        empty_layout.addWidget(empty_desc)
        empty_layout.addLayout(empty_actions)
        center_layout.addWidget(self.empty_state)
        self.entry_list = QListWidget()
        self.entry_list.hide()
        self.log_scroll = QScrollArea()
        self.log_scroll.setWidgetResizable(True)
        self.log_scroll.setObjectName("logScroll")
        self.log_canvas = QWidget()
        self.log_layout = QHBoxLayout(self.log_canvas)
        self.log_layout.setContentsMargins(0, 0, 0, 0)
        self.log_layout.setSpacing(0)
        self.source_col = QWidget()
        self.target_col = QWidget()
        self.source_col.setObjectName("logColumn")
        self.target_col.setObjectName("logColumn")
        self.source_col_layout = QVBoxLayout(self.source_col)
        self.target_col_layout = QVBoxLayout(self.target_col)
        for col_layout in (self.source_col_layout, self.target_col_layout):
            col_layout.setContentsMargins(12, 10, 12, 10)
            col_layout.setSpacing(8)
            col_layout.addStretch()
        divider = QFrame()
        divider.setObjectName("logDivider")
        divider.setFixedWidth(1)
        self.log_layout.addWidget(self.source_col, 1)
        self.log_layout.addWidget(divider)
        self.log_layout.addWidget(self.target_col, 1)
        self.log_scroll.setWidget(self.log_canvas)
        self.log_scroll.verticalScrollBar().rangeChanged.connect(self._on_log_scroll_range_changed)
        self.log_scroll.verticalScrollBar().valueChanged.connect(self._on_log_scroll_value_changed)
        center_layout.addWidget(self.log_scroll, 1)

        manual_row = QHBoxLayout()
        self.manual_input = QTextEdit()
        self.manual_input.setFixedHeight(62)
        self.manual_input.setPlaceholderText("手动输入一句话并翻译...")
        self.manual_translate_btn = QPushButton("翻译")
        self.manual_translate_btn.setObjectName("primaryButton")
        self.manual_translate_btn.setFixedWidth(82)
        self.manual_translate_btn.clicked.connect(self.on_manual_translate)
        manual_row.addWidget(self.manual_input, 1)
        manual_row.addWidget(self.manual_translate_btn)
        center_layout.addLayout(manual_row)
        splitter.addWidget(center_panel)

        right_panel = QWidget()
        right_panel.setObjectName("sidePanel")
        right_panel.setMinimumWidth(230)
        right_panel.setMaximumWidth(280)
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(10, 14, 14, 14)

        audio_group = QGroupBox("音频")
        audio_layout = QVBoxLayout(audio_group)
        audio_hint = QLabel("优先使用摄像头麦克风（自带硬件降噪）；未连接时自动切换电脑麦克风。")
        audio_hint.setWordWrap(True)
        audio_hint.setObjectName("smallHint")
        noise_row = QHBoxLayout()
        noise_title = QLabel("噪音级别")
        self.noise_level_value = QLabel(f"{self.noise_level:.1f}")
        self.noise_level_value.setMinimumWidth(34)
        self.noise_level_slider = QSlider(Qt.Horizontal)
        self.noise_level_slider.setRange(0, 100)
        self.noise_level_slider.setSingleStep(1)
        self.noise_level_slider.setPageStep(10)
        self.noise_level_slider.setValue(int(self.noise_level * 10))
        self.noise_level_slider.valueChanged.connect(self.on_noise_level_changed)
        noise_row.addWidget(noise_title)
        noise_row.addWidget(self.noise_level_slider, 1)
        noise_row.addWidget(self.noise_level_value)
        audio_layout.addLayout(noise_row)
        gain_row = QHBoxLayout()
        gain_title = QLabel("麦克风增益")
        self.mic_gain_value = QLabel(f"{self.mic_gain:.1f}x")
        self.mic_gain_value.setMinimumWidth(42)
        self.mic_gain_slider = QSlider(Qt.Horizontal)
        self.mic_gain_slider.setRange(5, 40)
        self.mic_gain_slider.setSingleStep(1)
        self.mic_gain_slider.setPageStep(5)
        self.mic_gain_slider.setValue(int(self.mic_gain * 10))
        self.mic_gain_slider.valueChanged.connect(self.on_mic_gain_changed)
        gain_row.addWidget(gain_title)
        gain_row.addWidget(self.mic_gain_slider, 1)
        gain_row.addWidget(self.mic_gain_value)
        audio_layout.addLayout(gain_row)
        self.auto_audio_tune_check = QCheckBox("自动调参")
        self.auto_audio_tune_check.setChecked(self.auto_audio_tune)
        self.auto_audio_tune_check.toggled.connect(self.on_auto_audio_tune_changed)
        audio_layout.addWidget(self.auto_audio_tune_check)
        audio_layout.addWidget(audio_hint)
        right_layout.addWidget(audio_group)

        self.device_status = QLabel("ASR：检测中\n翻译引擎：检测中")
        self.device_status.setObjectName("sideStatus")
        right_layout.addWidget(self.device_status)
        privacy = QLabel("本地离线：音频、原文、译文和术语表均保存在本机，不上传云端。")
        privacy.setWordWrap(True)
        privacy.setObjectName("privacyNotice")
        right_layout.addWidget(privacy)
        right_layout.addStretch()
        splitter.addWidget(right_panel)

        splitter.setSizes([210, 660, 240])

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(top_bar)
        layout.addWidget(splitter, 1)
        self.setCentralWidget(central)

        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.author_tag = QLabel('王大粘 <a href="https://github.com/superalp1985/">https://github.com/superalp1985/</a>')
        self.author_tag.setTextFormat(Qt.RichText)
        self.author_tag.setTextInteractionFlags(Qt.TextBrowserInteraction)
        self.author_tag.setOpenExternalLinks(True)
        self.author_tag.setObjectName("authorTag")
        self.status_bar.addPermanentWidget(self.author_tag)
        self._refresh_runtime_status()

    def _show_startup_overview(self) -> None:
        self._probe_translation_health()
        problems = []
        if not self.translator.loaded:
            problems.append(self.translator.last_error or "翻译模型未加载")
        if not (self.asr_engine and self.asr_engine.initialized):
            problems.append("ASR 未就绪")
        if problems:
            QMessageBox.warning(self, "启动检查", "以下项目需要处理：\n" + "\n".join(f"- {p}" for p in problems))
            return
        self.status_bar.showMessage("旺财就绪，可以开始会议或运行演示")

    def _probe_translation_health(self) -> None:
        if not self.translator.loaded:
            return
        probes = [
            ("zh_en", "你好世界", "en"),
            ("en_zh", "hello world", "zh"),
        ]
        for key, text, target in probes:
            if self.translation_health.get(key) != "unknown":
                continue
            try:
                out = "".join(self.translator.translate_stream(text, [], target_lang=target))
                self.translation_health[key] = "bad" if self._translation_looks_bad(out) else "ok"
            except Exception:
                self.translation_health[key] = "bad"
        self._refresh_runtime_status()

    def apply_style(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow {
                background: #f5f6f8;
                font-family: "Microsoft YaHei UI", "Segoe UI";
                color: #1f2328;
            }
            #topBar {
                background: #ffffff;
                border-bottom: 1px solid #d9dee7;
            }
            #appTitle {
                color: #16181d;
                font-size: 18pt;
                font-weight: 800;
            }
            #appSubtitle {
                color: #6b7280;
                font-size: 9.5pt;
            }
            #sidePanel, #centerPanel {
                background: #f5f6f8;
            }
            QPushButton {
                background: #ffffff;
                color: #1f2328;
                border: 1px solid #c9d0dc;
                border-radius: 5px;
                padding: 7px 12px;
                min-height: 18px;
                font-weight: 600;
            }
            QPushButton:hover {
                background: #fff7df;
                border-color: #c08a2c;
            }
            QPushButton:pressed {
                background: #25272d;
                color: #ffd166;
                border-color: #25272d;
            }
            QPushButton#primaryButton {
                background: #8f1d2c;
                color: #ffffff;
                border-color: #8f1d2c;
            }
            QPushButton#primaryButton:hover {
                background: #a52637;
                border-color: #a52637;
            }
            QPushButton#accentButton {
                background: #25272d;
                color: #ffd166;
                border-color: #25272d;
            }
            QPushButton#accentButton:hover {
                background: #30343d;
                border-color: #30343d;
            }
            QPushButton#dangerButton {
                color: #8f1d2c;
                border-color: #dfb6bd;
            }
            QPushButton:disabled {
                background: #eceff3;
                color: #9aa3b2;
                border-color: #d5dbe5;
            }
            QListWidget {
                background: #ffffff;
                border: 1px solid #d9dee7;
                border-radius: 6px;
                padding: 6px;
                font-family: "Microsoft YaHei UI";
                font-size: 10.5pt;
                outline: 0;
            }
            QListWidget::item {
                padding: 8px;
                border-radius: 5px;
            }
            QListWidget::item:selected {
                background: #25272d;
                color: #ffd166;
            }
            #logScroll {
                background: #ffffff;
                border: 1px solid #d9dee7;
                border-radius: 6px;
            }
            #logColumn {
                background: #ffffff;
            }
            #logDivider {
                background: #d9dee7;
            }
            #logLine {
                color: #20242c;
                font-size: 10.5pt;
                line-height: 1.45;
                padding: 0 2px;
            }
            #logPending {
                color: #68707f;
                font-size: 10.5pt;
                font-style: italic;
                padding: 0 2px;
            }
            #logSkeleton {
                color: #b5bdc9;
                font-size: 10.5pt;
                letter-spacing: 1px;
                padding: 0 2px;
            }
            #messageBubble {
                background: #ffffff;
                border: 1px solid #d5dbe5;
                border-left: 5px solid #8f1d2c;
                border-radius: 6px;
            }
            #splitPane {
                background: #f8fafc;
                border: 1px solid #d9dee7;
                border-radius: 6px;
            }
            #paneTitle {
                color: #68707f;
                font-size: 8.8pt;
                font-weight: 800;
            }
            #bubbleMeta {
                color: #68707f;
                font-size: 9pt;
                font-weight: 600;
            }
            #bubbleSource {
                color: #242933;
                font-size: 10.5pt;
            }
            #bubbleTranslation {
                color: #111827;
                font-size: 10.5pt;
                font-weight: 500;
            }
            #emptyState {
                background: #ffffff;
                border: 1px dashed #c8d0dc;
                border-radius: 6px;
                margin-bottom: 10px;
            }
            #emptyTitle {
                color: #16181d;
                font-size: 15pt;
                font-weight: 800;
            }
            #emptyDesc, #smallHint {
                color: #667085;
                font-size: 9.5pt;
            }
            QTextEdit {
                background: #ffffff;
                border: 1px solid #c9d0dc;
                border-radius: 6px;
                padding: 8px;
                font-family: "Microsoft YaHei UI";
                font-size: 10.5pt;
            }
            QTextEdit:focus {
                border-color: #8f1d2c;
            }
            #panelTitle {
                color: #1f2328;
                font-family: "Microsoft YaHei UI";
                font-size: 12pt;
                font-weight: 800;
                padding: 4px 0;
            }
            #subtleBadge {
                background: #fff3cf;
                color: #6e4b00;
                border: 1px solid #f1d37a;
                border-radius: 5px;
                padding: 4px 8px;
                font-size: 9pt;
                font-weight: 700;
            }
            #statusPill {
                background: #25272d;
                color: #ffd166;
                border-radius: 6px;
                padding: 7px 11px;
                font-weight: 700;
            }
            #sideStatus {
                background: #ffffff;
                border: 1px solid #d9dee7;
                border-left: 4px solid #8f1d2c;
                border-radius: 6px;
                padding: 12px;
                color: #242933;
                line-height: 1.5;
            }
            #privacyNotice {
                background: #fff9e8;
                border: 1px solid #efd27a;
                border-radius: 6px;
                padding: 10px;
                color: #503b00;
                font-size: 9.5pt;
                font-weight: 600;
            }
            QGroupBox {
                background: #ffffff;
                border: 1px solid #d9dee7;
                border-radius: 6px;
                margin-top: 10px;
                padding: 10px;
                font-weight: 700;
                color: #1f2328;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 4px;
            }
            QStatusBar {
                background: #ffffff;
                border-top: 1px solid #d9dee7;
                color: #4b5563;
            }
            QLabel#authorTag {
                color: #6b7280;
                font-size: 8.5pt;
                padding-right: 8px;
            }
            """
        )

    def _ensure_session(self) -> None:
        sessions = self.store.list_sessions()
        self.current_session = sessions[0] if sessions else self.store.create_session()

    def refresh_sessions(self) -> None:
        self.session_list.blockSignals(True)
        self.session_list.clear()
        for session in self.store.list_sessions():
            item = QListWidgetItem(f"{session.name}\n{session.updated_at} · {session.entry_count} 条")
            item.setData(Qt.UserRole, session.id)
            self.session_list.addItem(item)
            if self.current_session and session.id == self.current_session.id:
                self.session_list.setCurrentItem(item)
        self.session_list.blockSignals(False)

    def _main_chain_locked(self) -> bool:
        return bool(self.background_task_running)

    def _safe_output_name(self, name: str) -> str:
        safe = re.sub(r'[<>:"/\\|?*]+', "_", str(name or "session")).strip()
        return safe[:80] or "session"

    def _show_summary_loading(self) -> None:
        if self.summary_loading_dialog:
            self.summary_loading_dialog.raise_()
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Summary")
        dialog.setWindowModality(Qt.ApplicationModal)
        dialog.setWindowFlags(Qt.Dialog | Qt.CustomizeWindowHint | Qt.WindowTitleHint)
        dialog.setFixedSize(420, 150)
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(28, 24, 28, 24)
        title = QLabel("正在生成中英文摘要")
        title.setAlignment(Qt.AlignCenter)
        title.setFont(QFont("Microsoft YaHei UI", 14, QFont.Bold))
        detail = QLabel("请等待摘要完成，期间暂不能使用其它功能。")
        detail.setAlignment(Qt.AlignCenter)
        detail.setWordWrap(True)
        layout.addStretch()
        layout.addWidget(title)
        layout.addWidget(detail)
        layout.addStretch()
        self.summary_loading_dialog = dialog
        dialog.show()
        QApplication.processEvents()

    def _close_summary_loading(self) -> None:
        dialog = self.summary_loading_dialog
        self.summary_loading_dialog = None
        if dialog:
            dialog.close()
            dialog.deleteLater()

    def load_session(self, session_id: str) -> None:
        for session in self.store.list_sessions():
            if session.id == session_id:
                self.current_session = session
                break
        self.entry_list.clear()
        self.entry_widgets.clear()
        self._clear_log_columns()
        entries = self.store.list_entries_page(session_id, limit=self.session_page_size)
        self.loaded_oldest_timestamp = entries[0].timestamp if entries else None
        self.session_has_more_entries = len(entries) >= self.session_page_size
        self.loading_older_entries = False
        for entry in entries:
            self._add_entry_item(entry)
        self._update_empty_state()
        self.status_bar.showMessage(f"当前会议：{self.current_session.name}")

    def _update_empty_state(self) -> None:
        self.empty_state.setVisible(self.entry_list.count() == 0 and not self.demo_prompt_hidden)

    def _on_session_selected(self, current, previous) -> None:
        if not current:
            return
        if self.is_running or self._main_chain_locked():
            QMessageBox.information(self, "提示", "请先暂停或停止当前会议，再切换 session")
            self.session_list.blockSignals(True)
            if previous:
                self.session_list.setCurrentItem(previous)
            self.session_list.blockSignals(False)
            return
        self.load_session(current.data(Qt.UserRole))

    def on_new_session(self) -> None:
        if self.is_running or self._main_chain_locked():
            QMessageBox.information(self, "提示", "请先暂停或重置当前会议")
            return
        self.current_session = self.store.create_session()
        self.demo_prompt_hidden = False
        self.current_speaker = 1
        self.refresh_sessions()
        self.load_session(self.current_session.id)

    def on_rename_session(self) -> None:
        if not self.current_session:
            return
        name, ok = QInputDialog.getText(self, "重命名会议", "会议名称：", text=self.current_session.name)
        if ok and name.strip():
            self.store.rename_session(self.current_session.id, name.strip())
            self.refresh_sessions()

    def on_delete_session(self) -> None:
        if not self.current_session:
            return
        if self.is_running or self._main_chain_locked():
            QMessageBox.information(self, "提示", "请先暂停或重置当前会议")
            return
        reply = QMessageBox.question(self, "删除会议", f"确定删除“{self.current_session.name}”？")
        if reply != QMessageBox.Yes:
            return
        self.store.delete_session(self.current_session.id)
        self.current_session = None
        self._ensure_session()
        self.refresh_sessions()
        self.load_session(self.current_session.id)

    def on_noise_level_changed(self, value: int) -> None:
        self.noise_level = round(value / 10.0, 1)
        self.noise_level_value.setText(f"{self.noise_level:.1f}")
        if self.recorder:
            self.recorder.noise_floor_scale = self.noise_level
        self._refresh_runtime_status()

    def on_mic_gain_changed(self, value: int) -> None:
        self.mic_gain = round(value / 10.0, 1)
        self.mic_gain_value.setText(f"{self.mic_gain:.1f}x")
        if self.recorder:
            self.recorder.mic_gain = self.mic_gain
        self._refresh_runtime_status()

    def on_auto_audio_tune_changed(self, checked: bool) -> None:
        self.auto_audio_tune = bool(checked)
        if self.recorder:
            self.recorder.auto_audio_tune = self.auto_audio_tune
        self._refresh_runtime_status()

    def on_cancel_demo_prompt(self) -> None:
        self.demo_prompt_hidden = True
        self._update_empty_state()

    def _create_recorder(self) -> VoiceRecorder | None:
        device_index = self._select_microphone_device()
        if device_index is None:
            QMessageBox.warning(self, "麦克风不可用", "未找到可用麦克风输入设备")
            return None
        return VoiceRecorder(
            device_index=device_index,
            sample_rate=16000,
            asr_engine=self.asr_engine,
            scd_detector=None,
            noise_reducer=None,
            on_sentence_callback=self.on_asr_sentence,
            on_context_reset=self.on_context_reset,
            on_activity_callback=self.on_asr_activity,
            noise_level=self.noise_level,
            mic_gain=self.mic_gain,
            auto_audio_tune=self.auto_audio_tune,
        )

    def on_start(self) -> None:
        if self._main_chain_locked():
            QMessageBox.information(self, "Busy", "Background summary is running. Please wait.")
            return
        if not self.current_session:
            self._ensure_session()
        if not self.translator.loaded:
            QMessageBox.warning(self, "本地模型未就绪", self.translator.last_error or "翻译模型尚未加载")
            return
        if not (self.asr_engine and self.asr_engine.initialized):
            QMessageBox.warning(self, "ASR 未就绪", "ASR 模型尚未加载完成")
            return
        try:
            self.recorder = self._create_recorder()
            if not self.recorder:
                return
            self.recorder.start()
        except Exception as exc:
            QMessageBox.warning(self, "启动失败", f"启动录音失败：{exc}")
            return
        self.is_running = True
        self.paused = False
        self.status_bar.showMessage("旺财正在聆听...")
        self._refresh_runtime_status()

    def _fullscreen_control_text(self) -> str:
        if not self.is_running:
            return "开始"
        return "继续" if self.paused else "暂停"

    def on_fullscreen_control(self) -> None:
        if not self.is_running:
            self.on_start()
        else:
            self.on_pause()

    def on_pause(self) -> None:
        if not self.is_running:
            return
        if not self.paused:
            self._flush_asr_buffer(force=True)
            if self.recorder:
                self.recorder.stop()
                self.recorder = None
            self.paused = True
            self.status_bar.showMessage("已暂停录音")
        else:
            try:
                self.recorder = self._create_recorder()
                if not self.recorder:
                    return
                self.recorder.start()
            except Exception as exc:
                QMessageBox.warning(self, "恢复失败", f"恢复录音失败：{exc}")
                return
            self.paused = False
            self.status_bar.showMessage("继续聆听...")
        self._refresh_runtime_status()

    def on_reset(self) -> None:
        self._flush_asr_buffer(force=True)
        if self.recorder:
            self.recorder.stop()
            self.recorder = None
        self._safely_cancel_workers()
        self.current_speaker = 1
        self.is_running = False
        self.paused = False
        self.current_session = self.store.create_session()
        self.demo_prompt_hidden = False
        self.refresh_sessions()
        self.load_session(self.current_session.id)
        self.status_bar.showMessage("会议已结束，已进入新会议")
        self._refresh_runtime_status()

    def on_demo(self) -> None:
        if not self.translator.loaded:
            QMessageBox.warning(self, "本地模型未就绪", self.translator.last_error or "翻译模型尚未加载")
            return
        if self.is_running:
            QMessageBox.information(self, "提示", "请先暂停或停止当前会议，再运行演示")
            return
        samples = [
            "The main issue is real-time data syncing, which currently takes too long.",
            "We need to finish the security review before the public beta.",
            "The backend API is ready, and the React component library needs two more days.",
        ]
        if self.translation_health.get("zh_en") != "bad":
            samples.insert(0, "各位同事早上好，今天我们讨论产品发布计划和客户交付风险。")
        if not self.current_session:
            self._ensure_session()
        self.status_bar.showMessage("正在运行内置会议演示...")
        for text in samples:
            self._translate_and_display(text, is_manual=True)

    def on_glossary(self) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle("会议术语表")
        dialog.resize(620, 460)
        layout = QVBoxLayout(dialog)
        intro = QLabel("每行一个术语：原文 => 译文。可在末尾用 # 添加备注。")
        intro.setWordWrap(True)
        editor = QTextEdit()
        editor.setPlaceholderText("示例：\n旺财 => Wangcai\n推流 => stream publishing # 保留技术说法")
        lines = []
        for term in self.glossary_store.load_terms():
            suffix = f" # {term.note}" if term.note else ""
            lines.append(f"{term.source} => {term.target}{suffix}")
        editor.setPlainText("\n".join(lines))

        button_row = QHBoxLayout()
        save_btn = QPushButton("保存")
        cancel_btn = QPushButton("取消")
        save_btn.setObjectName("primaryButton")
        button_row.addStretch()
        button_row.addWidget(cancel_btn)
        button_row.addWidget(save_btn)
        layout.addWidget(intro)
        layout.addWidget(editor, 1)
        layout.addLayout(button_row)

        def save_terms() -> None:
            terms = []
            for raw_line in editor.toPlainText().splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                note = ""
                if "#" in line:
                    line, note = line.split("#", 1)
                    note = note.strip()
                if "=>" not in line:
                    QMessageBox.warning(dialog, "格式错误", f"请使用“原文 => 译文”格式：\n{raw_line}")
                    return
                source, target = [part.strip() for part in line.split("=>", 1)]
                if source and target:
                    terms.append(GlossaryTerm(source, target, note))
            self.glossary_store.save_terms(terms)
            self.status_bar.showMessage(f"术语表已保存：{len(terms)} 条")
            dialog.accept()

        save_btn.clicked.connect(save_terms)
        cancel_btn.clicked.connect(dialog.reject)
        dialog.exec()

    def on_export(self) -> None:
        if not self.current_session:
            return
        entries = self.store.list_entries(self.current_session.id)
        if not entries:
            QMessageBox.information(self, "提示", "当前 session 暂无记录")
            return
        path, selected = QFileDialog.getSaveFileName(
            self,
            "导出当前会议",
            f"{self.current_session.name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            "Text Files (*.txt);;JSON Files (*.json)",
        )
        if not path:
            return
        if path.lower().endswith(".json") or "JSON" in selected:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump([entry.__dict__ for entry in entries], fh, ensure_ascii=False, indent=2)
        else:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(f"# {self.current_session.name}\n\n")
                for entry in entries:
                    fh.write(
                        f"[{entry.timestamp}] {entry.speaker_hint or '说话人'}\n"
                        f"原文：{entry.source_text}\n译文：{entry.translated_text}\n\n"
                    )
        self.status_bar.showMessage(f"已导出：{path}")

    def on_summary_export(self) -> None:
        if not self.current_session:
            return
        if self.is_running:
            self._flush_asr_buffer(force=True)
            if self.recorder:
                self.recorder.stop()
                self.recorder = None
            self.is_running = False
            self.paused = False
        if self.background_task_running:
            self.status_bar.showMessage("Summary is already running.")
            return
        entries = self.store.list_entries(self.current_session.id)
        if not entries:
            QMessageBox.information(self, "Info", "Current session has no records.")
            return
        if not self.qwen_ready:
            self._start_qwen_loader()
            self.status_bar.showMessage("Qwen is still loading. Please try Summary again in a moment.")
            return
        lines = []
        for entry in entries:
            lines.append(
                f"[{entry.timestamp}] {entry.speaker_hint}\n"
                f"Source: {entry.source_text}\n"
                f"Translation: {entry.translated_text}"
            )
        safe_name = self._safe_output_name(self.current_session.name)
        default_path = APP_DIR / "outputs" / f"{safe_name}_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
        worker = QwenSummaryWorker(self.qwen_enhancer, lines, default_path)
        self.background_task_running = True
        self.start_btn.setEnabled(False)
        self.summary_btn.setEnabled(False)
        self._show_summary_loading()
        worker.finished_summary.connect(lambda path, text, w=worker: self._on_qwen_summary_finished(w, path, text))
        worker.error_occurred.connect(lambda err, w=worker: self._on_qwen_summary_error(w, err))
        worker.finished.connect(lambda w=worker: self._cleanup_qwen_worker(w))
        self.qwen_workers.append(worker)
        self.status_bar.showMessage("Qwen summary is running...")
        self._refresh_runtime_status()
        worker.start()

    def on_manual_translate(self) -> None:
        text = self.manual_input.toPlainText().strip()
        if not text:
            return
        for chunk in self._split_recognized_text(text):
            self._translate_and_display(chunk, is_manual=True)
        self.manual_input.clear()

    def on_asr_sentence(self, original_text, processed_text, audio_np, duration, is_new_speaker=False) -> None:
        self.asr_sentence_received.emit(original_text, processed_text, audio_np, duration, is_new_speaker)

    def on_asr_activity(self, state) -> None:
        self.asr_activity_received.emit(state)

    def _handle_asr_activity(self, state) -> None:
        if not self.is_running or self.paused:
            return
        info = {"state": state} if isinstance(state, str) else dict(state or {})
        if info.get("auto_audio_tune"):
            gain = float(info.get("mic_gain") or self.mic_gain)
            noise = float(info.get("noise_level") or self.noise_level)
            self.mic_gain = round(gain, 1)
            self.noise_level = round(noise, 1)
            self.mic_gain_slider.blockSignals(True)
            self.noise_level_slider.blockSignals(True)
            self.mic_gain_slider.setValue(int(self.mic_gain * 10))
            self.noise_level_slider.setValue(int(self.noise_level * 10))
            self.mic_gain_slider.blockSignals(False)
            self.noise_level_slider.blockSignals(False)
            self.mic_gain_value.setText(f"{self.mic_gain:.1f}x")
            self.noise_level_value.setText(f"{self.noise_level:.1f}")
        name = info.get("state", "")
        if name in {"listening", "speaking"} and not self.asr_text_buffer:
            self._update_asr_skeleton(info)

        elif name == "idle" and not self.asr_text_buffer and self.asr_preview_item is not None:
            data = self.asr_preview_item.data(Qt.UserRole) or {}
            source_text = str(data.get("source_text", ""))
            if not data.get("translated_text") and data.get("preview_kind") == "skeleton":
                self._clear_asr_preview()

    def _handle_asr_sentence(self, original_text, processed_text, audio_np, duration, is_new_speaker=False) -> None:
        if not self.is_running or self.paused:
            return
        text = processed_text or original_text or ""
        if len(text.strip()) < 2:
            return
        self._buffer_asr_text(text, is_new_speaker=is_new_speaker)

    def _buffer_asr_text(self, text: str, is_new_speaker=False) -> None:
        if is_new_speaker:
            self._flush_asr_buffer(force=True)
            self.asr_buffer_new_speaker = True
        if not self.asr_text_buffer:
            self.asr_buffer_started_at = time.time()
        self.asr_text_buffer.append(text)
        buffered = self._joined_asr_buffer()
        self._update_asr_preview(buffered, kind="text")
        if self._should_flush_asr_buffer(buffered):
            self._flush_asr_buffer(force=True)
        else:
            self.asr_flush_timer.start()

    def _joined_asr_buffer(self) -> str:
        return " ".join(part for part in self.asr_text_buffer if part is not None)

    def _should_flush_asr_buffer(self, text: str) -> bool:
        if not text.strip():
            return False
        if len(text) >= 180:
            return True
        if time.time() - self.asr_buffer_started_at >= 2.8:
            return True
        if len(text) < 12:
            return False
        target_lang = self._detect_target_lang(text)
        return self.translator.is_translation_ready(text, target_lang=target_lang)

    def _flush_asr_buffer_timeout(self) -> None:
        self._flush_asr_buffer(force=True)

    def _flush_asr_buffer(self, force=False) -> None:
        text = self._joined_asr_buffer()
        if not text:
            self._clear_asr_preview()
            return
        self.asr_text_buffer = []
        self.asr_flush_timer.stop()
        new_speaker = self.asr_buffer_new_speaker
        self.asr_buffer_new_speaker = False
        preview_item = self.asr_preview_item
        self.asr_preview_item = None
        self.asr_skeleton_blocks = 0
        self.asr_skeleton_target_blocks = 0
        self.asr_last_skeleton_update = 0.0
        for index, chunk in enumerate(self._split_recognized_text(text)):
            reuse_item = preview_item if index == 0 else None
            self._translate_and_display(chunk, is_new_speaker=new_speaker and index == 0, existing_item=reuse_item)

    def _skeleton_text(self, blocks: int) -> str:
        blocks = max(3, min(48, int(blocks)))
        return " ".join("▉" for _ in range(blocks))

    def _update_asr_skeleton(self, info: dict) -> None:
        now = time.time()
        speech_seconds = float(info.get("speech_seconds") or 0.0)
        rms = float(info.get("rms") or 0.0)
        threshold = max(float(info.get("threshold") or 0.0001), 0.0001)
        energy = max(0.0, min(1.5, (rms / threshold) - 1.0))
        target = int(max(3, min(48, speech_seconds * (5.0 + energy))))
        self.asr_skeleton_target_blocks = max(self.asr_skeleton_target_blocks, target)
        if now - self.asr_last_skeleton_update >= 0.08:
            self.asr_skeleton_blocks = min(
                max(self.asr_skeleton_blocks + 1, 3),
                max(self.asr_skeleton_target_blocks, 3),
            )
            self.asr_last_skeleton_update = now
        self._update_asr_preview(self._skeleton_text(self.asr_skeleton_blocks), kind="skeleton")

    def _update_asr_preview(self, text: str, kind: str = "text") -> None:
        if not text:
            self._clear_asr_preview()
            return
        speaker = f"说话人{self.current_speaker}"
        data = {
            "source_text": text,
            "translated_text": "",
            "source_lang": "",
            "target_lang": "",
            "speaker_hint": speaker,
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "preview_kind": kind,
        }
        if self.asr_preview_item is None:
            self.asr_preview_item = self._create_entry_item(data, pending=True)
        else:
            self.asr_preview_item.setData(Qt.UserRole, data)
            self._refresh_entry_widget(self.asr_preview_item, data, pending=True)
        self._update_empty_state()
        self._schedule_scroll_log_to_bottom()

    def _clear_asr_preview(self) -> None:
        item = self.asr_preview_item
        self.asr_preview_item = None
        self.asr_skeleton_blocks = 0
        self.asr_skeleton_target_blocks = 0
        self.asr_last_skeleton_update = 0.0
        if item is None:
            return
        row = self.entry_list.row(item)
        if row >= 0:
            self.entry_list.takeItem(row)
        self._remove_entry_widget(item)
        self._update_empty_state()

    def on_context_reset(self) -> None:
        self.current_speaker += 1
        self.status_bar.showMessage(f"检测到说话人切换：说话人 {self.current_speaker}")

    def _translate_and_display(self, text: str, is_new_speaker=False, is_manual=False, existing_item=None) -> None:
        if not self.current_session:
            self._ensure_session()
        if not self.translator.loaded:
            QMessageBox.warning(self, "本地模型未就绪", self.translator.last_error or "翻译模型尚未加载")
            return
        if is_new_speaker:
            self.current_speaker += 1

        target_lang = self._detect_target_lang(text)
        source_lang = "zh" if target_lang == "en" else "en"
        speaker = "手动输入" if is_manual else f"说话人{self.current_speaker}"
        data = {
            "source_text": text,
            "translated_text": "",
            "source_lang": source_lang,
            "target_lang": target_lang,
            "speaker_hint": speaker,
            "timestamp": datetime.now().strftime("%H:%M:%S"),
        }
        item = existing_item or self._create_entry_item(data, pending=True)
        item.setData(Qt.UserRole, data)
        if existing_item is not None:
            self._refresh_entry_widget(item, data, pending=True)
        self._update_empty_state()
        self._schedule_scroll_log_to_bottom()

        history = self.store.list_entries(self.current_session.id)
        context_pairs = [] if is_new_speaker else self.context_manager.build(history, target_lang=target_lang)
        glossary_lines = self.glossary_store.prompt_lines()
        worker = AsyncTranslationWorker(self.translator)
        worker.prepare(text, context_pairs, target_lang=target_lang, glossary_lines=glossary_lines)
        worker.token_received.connect(lambda token, it=item: self._update_item_text(it, token))
        worker.sentence_finished.connect(lambda src, tgt, it=item: self._on_sentence_finished(it, src, tgt))
        worker.error_occurred.connect(lambda err, it=item: self._on_translation_error(it, err))
        worker.finished.connect(lambda w=worker: self._cleanup_worker(w))
        self.workers.append(worker)
        worker.start()

    def _update_item_text(self, item, token: str) -> None:
        data = item.data(Qt.UserRole)
        data["translated_text"] += token
        item.setData(Qt.UserRole, data)
        self._refresh_entry_widget(item, data)
        self._schedule_scroll_log_to_bottom()

    def _on_sentence_finished(self, item, src: str, tgt: str) -> None:
        if self._translation_looks_bad(tgt):
            tgt = f"[译文异常，请重试或检查本地模型] {tgt}".strip()
        data = item.data(Qt.UserRole)
        data["translated_text"] = tgt
        item.setData(Qt.UserRole, data)
        self._refresh_entry_widget(item, data, pending=False)
        entry = self.store.add_entry(
            self.current_session.id,
            source_text=data["source_text"],
            translated_text=tgt,
            source_lang=data["source_lang"],
            target_lang=data["target_lang"],
            speaker_hint=data["speaker_hint"],
        )
        data["entry_id"] = entry.id
        item.setData(Qt.UserRole, data)
        self.refresh_sessions()
        self._update_empty_state()
        self._maybe_start_qwen_patch(item, entry.id, data)

    def _translation_looks_bad(self, text: str) -> bool:
        cleaned = (text or "").strip()
        if not cleaned:
            return True
        question_count = cleaned.count("?") + cleaned.count("？")
        visible_count = len([ch for ch in cleaned if not ch.isspace()])
        return visible_count >= 6 and question_count / max(visible_count, 1) > 0.55

    def _maybe_start_qwen_patch(self, item, entry_id: str, data: dict) -> None:
        if not self.qwen_ready or self.qwen_patch_busy or self.background_task_running:
            return
        source_text = str(data.get("source_text") or "").strip()
        translated_text = str(data.get("translated_text") or "").strip()
        if len(source_text) < 3 or len(translated_text) < 3:
            return
        worker = QwenPatchWorker(
            self.qwen_enhancer,
            entry_id,
            source_text,
            translated_text,
            str(data.get("target_lang") or "en"),
        )
        self.qwen_patch_busy = True
        worker.finished_patch.connect(lambda result, it=item, w=worker: self._on_qwen_patch_finished(w, it, result))
        worker.error_occurred.connect(lambda err, w=worker: self._on_qwen_patch_error(w, err))
        worker.finished.connect(lambda w=worker: self._cleanup_qwen_worker(w))
        self.qwen_workers.append(worker)
        worker.start()

    def _validate_qwen_patch(self, original_source: str, original_translation: str, result: dict) -> tuple[str, str] | None:
        patches = result.get("patches") or []
        if not isinstance(patches, list) or not patches:
            return None
        source = original_source
        applied = 0
        for patch in patches[:3]:
            if not isinstance(patch, dict):
                continue
            old = str(patch.get("from") or "").strip()
            new = str(patch.get("to") or "").strip()
            if not old or not new or old == new:
                continue
            if old not in source:
                continue
            if len(new) > max(12, len(old) * 3):
                continue
            source = source.replace(old, new, 1)
            applied += 1
        if applied <= 0 or source == original_source:
            return None
        if abs(len(source) - len(original_source)) > max(10, int(len(original_source) * 0.25)):
            return None
        rewritten = str(result.get("rewritten_translation") or original_translation).strip()
        if not rewritten:
            rewritten = original_translation
        if len(rewritten) > max(80, len(original_translation) * 3):
            rewritten = original_translation
        return source, rewritten

    def _on_qwen_patch_finished(self, worker, item, result: dict) -> None:
        self.qwen_patch_busy = False
        original_source = str(result.get("original_source") or "")
        original_translation = str(result.get("original_translation") or "")
        validated = self._validate_qwen_patch(original_source, original_translation, result)
        if not validated:
            return
        source, translated = validated
        data = item.data(Qt.UserRole) or {}
        entry_id = result.get("entry_id") or data.get("entry_id")
        data["source_text"] = source
        data["translated_text"] = translated
        item.setData(Qt.UserRole, data)
        self._refresh_entry_widget(item, data, pending=False)
        if entry_id:
            self.store.update_entry(str(entry_id), source_text=source, translated_text=translated)

    def _on_qwen_patch_error(self, worker, err: str) -> None:
        self.qwen_patch_busy = False
        startup_log(f"qwen patch skipped: {err}")

    def _on_translation_error(self, item, err: str) -> None:
        data = item.data(Qt.UserRole)
        data["translated_text"] = f"[翻译失败] {err}"
        item.setData(Qt.UserRole, data)
        self._refresh_entry_widget(item, data, pending=False)
        self._update_empty_state()

    def _format_entry(self, data: dict) -> str:
        return (
            f"{data.get('speaker_hint', '说话人')}\n"
            f"{data.get('source_text', '')}\n"
            f"{data.get('translated_text', '')}"
        )

    def _split_recognized_text(self, text: str, max_chars: int = 120) -> list[str]:
        pieces = re.split(r"(?<=[。！？!?；;])\s*|(?<=[.?!])\s+", text.strip())
        chunks: list[str] = []
        for piece in pieces:
            piece = piece.strip()
            if not piece:
                continue
            # 太短的碎片（如被拼读切散的单字母）并入前一块，不单独成行
            bare = re.sub(r"[。！？!?；;.,，\s]", "", piece)
            if len(bare) <= 2 and chunks:
                chunks[-1] = (chunks[-1] + " " + piece).strip()
                continue
            while len(piece) > max_chars:
                cut = piece.rfind(" ", 0, max_chars)
                if cut < max_chars * 0.45:
                    cut = max_chars
                chunks.append(piece[:cut].strip())
                piece = piece[cut:].strip()
            if piece:
                chunks.append(piece)
        return chunks or [text.strip()]

    def _create_entry_item(self, data: dict, pending: bool = False):
        item = QListWidgetItem()
        item.setData(Qt.UserRole, data)

        outer = QWidget()
        outer_layout = QVBoxLayout(outer)
        outer_layout.setContentsMargins(4, 2, 4, 2)

        bubble = QFrame()
        bubble.setObjectName("messageBubble")
        bubble_layout = QVBoxLayout(bubble)
        bubble_layout.setContentsMargins(14, 10, 14, 10)
        bubble_layout.setSpacing(8)

        meta = QLabel(f"{data.get('speaker_hint', '说话人')}  {data.get('timestamp', '')}")
        meta.setObjectName("bubbleMeta")
        source = QLabel(data.get("source_text", ""))
        source.setObjectName("bubbleSource")
        source.setWordWrap(True)
        translated = QLabel(data.get("translated_text", "") or ("…" if pending else ""))
        translated.setObjectName("bubbleTranslation")
        translated.setWordWrap(True)

        bubble_layout.addWidget(meta)
        bubble_layout.addWidget(source)
        bubble_layout.addWidget(translated)
        outer_layout.addWidget(bubble)
        outer_layout.addStretch()

        self.entry_list.addItem(item)
        self.entry_list.setItemWidget(item, outer)
        self.entry_widgets[id(item)] = {
            "outer": outer,
            "bubble": bubble,
            "meta": meta,
            "source": source,
            "translated": translated,
        }
        self._resize_entry_item(item)
        self._update_empty_state()
        return item

    def _refresh_entry_widget(self, item, data: dict, pending: bool = True) -> None:
        widgets = self.entry_widgets.get(id(item))
        if not widgets:
            item.setText(self._format_entry(data))
            return
        widgets["source"].setText(data.get("source_text", ""))
        translated = data.get("translated_text", "")
        widgets["translated"].setText(translated or ("…" if pending else ""))
        self._resize_entry_item(item)

    def _resize_entry_item(self, item) -> None:
        widgets = self.entry_widgets.get(id(item))
        if not widgets:
            return
        outer = widgets["outer"]
        outer.adjustSize()
        item.setSizeHint(outer.sizeHint())

    def _add_entry_item(self, entry: EntryRecord) -> None:
        data = {
            "entry_id": entry.id,
            "source_text": entry.source_text,
            "translated_text": entry.translated_text,
            "source_lang": entry.source_lang,
            "target_lang": entry.target_lang,
            "speaker_hint": entry.speaker_hint,
            "timestamp": entry.timestamp[11:19] if "T" in entry.timestamp else entry.timestamp,
        }
        item = self._create_entry_item(data, pending=False)
        item.setData(Qt.UserRole, data)

    def _create_entry_item(self, data: dict, pending: bool = False):
        item = QListWidgetItem()
        item.setData(Qt.UserRole, data)

        outer = QWidget()
        outer_layout = QVBoxLayout(outer)
        outer_layout.setContentsMargins(4, 2, 4, 2)

        bubble = QFrame()
        bubble.setObjectName("messageBubble")
        bubble_layout = QVBoxLayout(bubble)
        bubble_layout.setContentsMargins(14, 10, 14, 10)
        bubble_layout.setSpacing(8)

        meta = QLabel(f"{data.get('speaker_hint', '说话人')}  {data.get('timestamp', '')}")
        meta.setObjectName("bubbleMeta")

        split_row = QHBoxLayout()
        split_row.setSpacing(10)

        source_pane = QFrame()
        source_pane.setObjectName("splitPane")
        source_layout = QVBoxLayout(source_pane)
        source_layout.setContentsMargins(10, 8, 10, 8)
        source_layout.setSpacing(5)
        source_title = QLabel("原文")
        source_title.setObjectName("paneTitle")
        source = QLabel("")
        source.setObjectName("bubbleSource")
        source.setWordWrap(True)
        source_layout.addWidget(source_title)
        source_layout.addWidget(source, 1)

        translated_pane = QFrame()
        translated_pane.setObjectName("splitPane")
        translated_layout = QVBoxLayout(translated_pane)
        translated_layout.setContentsMargins(10, 8, 10, 8)
        translated_layout.setSpacing(5)
        translated_title = QLabel("译文")
        translated_title.setObjectName("paneTitle")
        translated = QLabel("")
        translated.setObjectName("bubbleTranslation")
        translated.setWordWrap(True)
        translated_layout.addWidget(translated_title)
        translated_layout.addWidget(translated, 1)

        bubble_layout.addWidget(meta)
        split_row.addWidget(source_pane, 1)
        split_row.addWidget(translated_pane, 1)
        bubble_layout.addLayout(split_row)
        outer_layout.addWidget(bubble)

        self.entry_list.addItem(item)
        self.entry_list.setItemWidget(item, outer)
        self.entry_widgets[id(item)] = {
            "outer": outer,
            "bubble": bubble,
            "meta": meta,
            "source": source,
            "translated": translated,
            "source_full": data.get("source_text", ""),
        }
        source.setText(data.get("source_text", ""))
        translated_text = data.get("translated_text", "")
        translated.setText(translated_text or ("..." if pending else ""))
        self._resize_entry_item(item)
        self._update_empty_state()
        return item

    def _refresh_entry_widget(self, item, data: dict, pending: bool = True) -> None:
        widgets = self.entry_widgets.get(id(item))
        if not widgets:
            item.setText(self._format_entry(data))
            return
        source_text = data.get("source_text", "")
        if widgets.get("source_full") != source_text:
            widgets["source_full"] = source_text
            widgets["source"].setText(source_text)
        translated = data.get("translated_text", "")
        widgets["translated"].setText(translated or ("..." if pending else ""))
        self._resize_entry_item(item)

    def _animate_label_text(self, label, text: str, interval_ms: int = 16) -> None:
        text = text or ""
        label.setText("")
        if not text:
            return
        try:
            from shiboken6 import isValid
        except Exception:
            isValid = lambda obj: obj is not None
        timer = QTimer()
        timer.setInterval(interval_ms)
        index = {"value": 0}

        def tick() -> None:
            if not isValid(label):
                timer.stop()
                if timer in self.ui_stream_timers:
                    self.ui_stream_timers.remove(timer)
                return
            index["value"] += 2
            label.setText(text[: index["value"]])
            self._resize_all_entry_items()
            if index["value"] >= len(text):
                timer.stop()
                if timer in self.ui_stream_timers:
                    self.ui_stream_timers.remove(timer)

        timer.timeout.connect(tick)
        self.ui_stream_timers.append(timer)
        timer.start()

    def _create_entry_item(self, data: dict, pending: bool = False):
        item = QListWidgetItem()
        item.setData(Qt.UserRole, data)
        self.entry_list.addItem(item)

        source = QLabel("")
        source.setObjectName("logLine")
        source.setWordWrap(True)
        source.setTextInteractionFlags(Qt.TextSelectableByMouse)

        translated = QLabel("..." if pending else data.get("translated_text", ""))
        translated.setObjectName("logPending" if pending else "logLine")
        translated.setWordWrap(True)
        translated.setTextInteractionFlags(Qt.TextSelectableByMouse)

        self.source_col_layout.insertWidget(max(0, self.source_col_layout.count() - 1), source)
        self.target_col_layout.insertWidget(max(0, self.target_col_layout.count() - 1), translated)
        self.entry_widgets[id(item)] = {
            "source": source,
            "translated": translated,
            "source_full": data.get("source_text", ""),
        }
        source.setText(data.get("source_text", ""))
        self._resize_entry_item(item)
        self._fullscreen_add_or_update_item(item, data, pending=pending)
        self._update_empty_state()
        self._schedule_scroll_log_to_bottom()
        return item

    def _refresh_entry_widget(self, item, data: dict, pending: bool = True) -> None:
        widgets = self.entry_widgets.get(id(item))
        if not widgets:
            return
        source_text = data.get("source_text", "")
        if widgets.get("source_full") != source_text:
            widgets["source_full"] = source_text
            widgets["source"].setText(source_text)
        is_skeleton = data.get("preview_kind") == "skeleton"
        widgets["source"].setObjectName("logSkeleton" if is_skeleton else "logLine")
        widgets["source"].style().unpolish(widgets["source"])
        widgets["source"].style().polish(widgets["source"])
        translated = data.get("translated_text", "")
        widgets["translated"].setObjectName("logPending" if pending and not translated and not is_skeleton else "logLine")
        widgets["translated"].setText(translated or ("" if is_skeleton else ("..." if pending else "")))
        widgets["translated"].style().unpolish(widgets["translated"])
        widgets["translated"].style().polish(widgets["translated"])
        self._resize_entry_item(item)
        self._fullscreen_add_or_update_item(item, data, pending=pending)
        self._schedule_scroll_log_to_bottom()

    def _resize_entry_item(self, item) -> None:
        widgets = self.entry_widgets.get(id(item))
        if not widgets:
            return
        source = widgets["source"]
        translated = widgets["translated"]
        try:
            from shiboken6 import isValid
            if not isValid(source) or not isValid(translated):
                return
        except Exception:
            pass
        source.adjustSize()
        translated.adjustSize()
        height = max(source.sizeHint().height(), translated.sizeHint().height(), 22)
        source.setMinimumHeight(height)
        translated.setMinimumHeight(height)

    def _resize_all_entry_items(self) -> None:
        for index in range(self.entry_list.count()):
            item = self.entry_list.item(index)
            if item:
                self._resize_entry_item(item)

    def _remove_entry_widget(self, item) -> None:
        widgets = self.entry_widgets.pop(id(item), None)
        if not widgets:
            return
        for key in ("source", "translated"):
            widget = widgets.get(key)
            if widget:
                widget.setParent(None)
                widget.deleteLater()
        self._fullscreen_remove_item(item)

    def _fullscreen_is_open(self) -> bool:
        if not self.fullscreen_log_dialog:
            return False
        try:
            from shiboken6 import isValid
            return isValid(self.fullscreen_log_dialog) and self.fullscreen_log_dialog.isVisible()
        except Exception:
            return bool(self.fullscreen_log_dialog.isVisible())

    def _fullscreen_add_or_update_item(self, item, data: dict, pending: bool = True) -> None:
        if not self._fullscreen_is_open():
            return
        key = id(item)
        widgets = self.fullscreen_entry_widgets.get(key)
        if not widgets:
            src = QLabel("")
            tgt = QLabel("")
            for label in (src, tgt):
                label.setWordWrap(True)
                label.setTextInteractionFlags(Qt.TextSelectableByMouse)
                label.setStyleSheet('font-family:"Microsoft YaHei UI"; font-size:13pt; color:#20242c;')
            self.fullscreen_source_layout.insertWidget(max(0, self.fullscreen_source_layout.count() - 1), src)
            self.fullscreen_target_layout.insertWidget(max(0, self.fullscreen_target_layout.count() - 1), tgt)
            widgets = {"source": src, "translated": tgt}
            self.fullscreen_entry_widgets[key] = widgets
        is_skeleton = data.get("preview_kind") == "skeleton"
        widgets["source"].setText(data.get("source_text", ""))
        widgets["source"].setStyleSheet(
            'font-family:"Microsoft YaHei UI"; font-size:13pt; color:#aeb7c4; letter-spacing:1px;'
            if is_skeleton
            else 'font-family:"Microsoft YaHei UI"; font-size:13pt; color:#20242c;'
        )
        widgets["translated"].setText(data.get("translated_text", "") or ("" if is_skeleton else ("..." if pending else "")))
        QTimer.singleShot(0, lambda a=widgets["source"], b=widgets["translated"]: self._align_log_pair(a, b))
        self._schedule_scroll_fullscreen_log_to_bottom()

    def _fullscreen_remove_item(self, item) -> None:
        widgets = self.fullscreen_entry_widgets.pop(id(item), None)
        if not widgets:
            return
        for widget in widgets.values():
            widget.setParent(None)
            widget.deleteLater()

    def _scroll_fullscreen_log_to_bottom(self) -> None:
        if self._fullscreen_is_open() and self.fullscreen_log_scroll and self.fullscreen_log_autoscroll:
            self._scroll_area_to_bottom(self.fullscreen_log_scroll)

    def _reset_fullscreen_refs(self) -> None:
        self.fullscreen_log_dialog = None
        self.fullscreen_source_layout = None
        self.fullscreen_target_layout = None
        self.fullscreen_log_scroll = None
        self.fullscreen_pause_btn = None
        self.fullscreen_entry_widgets.clear()
        self.fullscreen_scroll_last_max = 0

    def _scroll_log_to_bottom(self) -> None:
        if self.log_autoscroll:
            self._scroll_area_to_bottom(self.log_scroll)

    def _scroll_area_to_bottom(self, area) -> None:
        bar = area.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _schedule_scroll_log_to_bottom(self) -> None:
        if not self.log_autoscroll:
            return
        for delay in (0, 30, 90):
            QTimer.singleShot(delay, self._scroll_log_to_bottom)

    def _schedule_scroll_fullscreen_log_to_bottom(self) -> None:
        if not self.fullscreen_log_autoscroll:
            return
        for delay in (0, 30, 90):
            QTimer.singleShot(delay, self._scroll_fullscreen_log_to_bottom)

    def _is_scrollbar_near_bottom(self, bar, margin: int = 24) -> bool:
        return bar.value() >= max(0, bar.maximum() - margin)

    def _on_log_scroll_range_changed(self, _minimum: int, _maximum: int) -> None:
        bar = self.log_scroll.verticalScrollBar()
        was_near_bottom = bar.value() >= max(0, self.log_scroll_last_max - 24)
        self.log_scroll_last_max = _maximum
        if self.log_autoscroll or was_near_bottom:
            self.log_autoscroll = True
            self._schedule_scroll_log_to_bottom()

    def _on_log_scroll_value_changed(self, _value: int) -> None:
        bar = self.log_scroll.verticalScrollBar()
        self.log_autoscroll = self._is_scrollbar_near_bottom(bar)
        if (
            bar.value() <= 8
            and self.session_has_more_entries
            and not self.loading_older_entries
            and not self.is_running
            and not self._main_chain_locked()
        ):
            self._load_older_entries()

    def _load_older_entries(self) -> None:
        if not self.current_session or not self.loaded_oldest_timestamp:
            return
        self.loading_older_entries = True
        older = self.store.list_entries_page(
            self.current_session.id,
            limit=self.session_page_size,
            before_timestamp=self.loaded_oldest_timestamp,
        )
        if not older:
            self.session_has_more_entries = False
            self.loading_older_entries = False
            return
        self.loaded_oldest_timestamp = older[0].timestamp
        self.session_has_more_entries = len(older) >= self.session_page_size
        self.log_autoscroll = False
        for entry in reversed(older):
            self._prepend_entry_item(entry)
        self.loading_older_entries = False

    def _prepend_entry_item(self, entry: EntryRecord) -> None:
        data = {
            "entry_id": entry.id,
            "source_text": entry.source_text,
            "translated_text": entry.translated_text,
            "source_lang": entry.source_lang,
            "target_lang": entry.target_lang,
            "speaker_hint": entry.speaker_hint,
            "timestamp": entry.timestamp[11:19] if "T" in entry.timestamp else entry.timestamp,
        }
        item = QListWidgetItem()
        item.setData(Qt.UserRole, data)
        self.entry_list.insertItem(0, item)
        source = QLabel("")
        source.setObjectName("logLine")
        source.setWordWrap(True)
        source.setTextInteractionFlags(Qt.TextSelectableByMouse)
        translated = QLabel(data.get("translated_text", ""))
        translated.setObjectName("logLine")
        translated.setWordWrap(True)
        translated.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.source_col_layout.insertWidget(0, source)
        self.target_col_layout.insertWidget(0, translated)
        self.entry_widgets[id(item)] = {
            "source": source,
            "translated": translated,
            "source_full": data.get("source_text", ""),
        }
        source.setText(data.get("source_text", ""))
        self._resize_entry_item(item)

    def _on_fullscreen_scroll_range_changed(self, _minimum: int, _maximum: int) -> None:
        if not self.fullscreen_log_scroll:
            return
        bar = self.fullscreen_log_scroll.verticalScrollBar()
        was_near_bottom = bar.value() >= max(0, self.fullscreen_scroll_last_max - 24)
        self.fullscreen_scroll_last_max = _maximum
        if self.fullscreen_log_autoscroll or was_near_bottom:
            self.fullscreen_log_autoscroll = True
            self._schedule_scroll_fullscreen_log_to_bottom()

    def _on_fullscreen_scroll_value_changed(self, _value: int) -> None:
        if self.fullscreen_log_scroll:
            bar = self.fullscreen_log_scroll.verticalScrollBar()
            self.fullscreen_log_autoscroll = self._is_scrollbar_near_bottom(bar)

    def _clear_log_columns(self) -> None:
        for layout in (self.source_col_layout, self.target_col_layout):
            while layout.count() > 1:
                item = layout.takeAt(0)
                widget = item.widget()
                if widget:
                    widget.setParent(None)
                    widget.deleteLater()

    def _current_log_rows(self) -> list[dict]:
        rows: list[dict] = []
        for index in range(self.entry_list.count()):
            item = self.entry_list.item(index)
            data = item.data(Qt.UserRole) if item else None
            if isinstance(data, dict):
                rows.append(data)
        if rows or not self.current_session:
            return rows
        for entry in self.store.list_entries(self.current_session.id):
            rows.append(
                {
                    "source_text": entry.source_text,
                    "translated_text": entry.translated_text,
                    "speaker_hint": entry.speaker_hint,
                    "timestamp": entry.timestamp[11:19] if "T" in entry.timestamp else entry.timestamp,
                }
            )
        return rows

    def show_fullscreen_log(self) -> None:
        if self._fullscreen_is_open():
            self.fullscreen_log_dialog.raise_()
            self.fullscreen_log_dialog.activateWindow()
            return
        dialog = QDialog(self)
        self.fullscreen_log_dialog = dialog
        dialog.setWindowTitle("实时翻译记录")
        dialog.setWindowIcon(QIcon(str(ICON_PATH)))
        dialog.resize(1200, 760)
        dialog.finished.connect(self._reset_fullscreen_refs)
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(12, 12, 12, 12)

        tool_row = QHBoxLayout()
        tool_row.addStretch()
        self.fullscreen_pause_btn = QPushButton(self._fullscreen_control_text())
        self.fullscreen_pause_btn.setFixedWidth(72)
        self.fullscreen_pause_btn.clicked.connect(self.on_fullscreen_control)
        tool_row.addWidget(self.fullscreen_pause_btn)
        layout.addLayout(tool_row)

        scroll = QScrollArea()
        self.fullscreen_log_scroll = scroll
        self.fullscreen_log_autoscroll = True
        self.fullscreen_scroll_last_max = 0
        scroll.setWidgetResizable(True)
        scroll.verticalScrollBar().rangeChanged.connect(self._on_fullscreen_scroll_range_changed)
        scroll.verticalScrollBar().valueChanged.connect(self._on_fullscreen_scroll_value_changed)
        canvas = QWidget()
        row = QHBoxLayout(canvas)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        left = QWidget()
        right = QWidget()
        left_layout = QVBoxLayout(left)
        right_layout = QVBoxLayout(right)
        self.fullscreen_source_layout = left_layout
        self.fullscreen_target_layout = right_layout
        for col_layout in (left_layout, right_layout):
            col_layout.setContentsMargins(16, 14, 16, 14)
            col_layout.setSpacing(10)
        divider = QFrame()
        divider.setFixedWidth(1)
        divider.setStyleSheet("background:#d9dee7;")
        row.addWidget(left, 1)
        row.addWidget(divider)
        row.addWidget(right, 1)

        left_layout.addStretch()
        right_layout.addStretch()
        scroll.setWidget(canvas)
        layout.addWidget(scroll)
        # Show first: _fullscreen_add_or_update_item() checks isVisible() and
        # silently drops content while the dialog is still hidden.
        dialog.showMaximized()
        for index in range(self.entry_list.count()):
            item = self.entry_list.item(index)
            data = item.data(Qt.UserRole) if item else None
            if isinstance(data, dict):
                pending = not bool(data.get("translated_text"))
                self._fullscreen_add_or_update_item(item, data, pending=pending)
        QTimer.singleShot(50, self._schedule_scroll_fullscreen_log_to_bottom)

    def _align_log_pair(self, source: QLabel, translated: QLabel) -> None:
        height = max(source.sizeHint().height(), translated.sizeHint().height(), 24)
        source.setMinimumHeight(height)
        translated.setMinimumHeight(height)

    def _cleanup_worker(self, worker) -> None:
        if worker in self.workers:
            self.workers.remove(worker)

    def _cleanup_qwen_worker(self, worker) -> None:
        if worker in self.qwen_workers:
            self.qwen_workers.remove(worker)

    def _unlock_background_task(self) -> None:
        self.background_task_running = False
        if hasattr(self, "start_btn"):
            self.start_btn.setEnabled(True)
        if hasattr(self, "summary_btn"):
            self.summary_btn.setEnabled(True)
        self._refresh_runtime_status()

    def _on_qwen_summary_finished(self, worker, path: str, text: str) -> None:
        self._close_summary_loading()
        self._unlock_background_task()
        self.status_bar.showMessage(f"Summary exported: {path}")
        QMessageBox.information(self, "Summary", f"Exported:\n{path}")

    def _on_qwen_summary_error(self, worker, err: str) -> None:
        self._close_summary_loading()
        self._unlock_background_task()
        QMessageBox.warning(self, "Qwen summary failed", err)

    def _safely_cancel_workers(self) -> None:
        for worker in list(self.workers):
            if worker.isRunning():
                worker.cancel()
                worker.wait(2000)
            self._cleanup_worker(worker)

    def _detect_target_lang(self, text: str) -> str:
        zh_count = len(re.findall(r"[\u4e00-\u9fff]", text or ""))
        if zh_count > 0:
            return "en"
        return "zh"

    def _select_microphone_device(self):
        try:
            import sounddevice as sd

            devices = sd.query_devices()
            for keywords in (("Insta360",), ("麦克风阵列", "Microphone Array"), ("Microphone",)):
                for idx, dev in enumerate(devices):
                    name = str(dev.get("name", ""))
                    if dev.get("max_input_channels", 0) > 0 and any(k in name for k in keywords):
                        print(f"[Audio] 使用麦克风设备 {idx}: {name}")
                        return idx
            default_input = sd.default.device[0]
            return default_input if isinstance(default_input, int) and default_input >= 0 else None
        except Exception as exc:
            print(f"[Audio] 自动选择麦克风失败：{exc}")
            return None

    def _refresh_runtime_status(self) -> None:
        backend = "CPU" if "cpu" in str(self.translator.llama_dir).lower() else "GPU"
        model_text = f"模型：已加载（{backend}）" if self.translator.loaded else "模型：未就绪"
        self.model_status.setText(model_text)
        if self.asr_engine and self.asr_engine.initialized:
            asr_ready = getattr(self.asr_engine, "ready_count", 1)
            asr_total = getattr(self.asr_engine, "total_count", 1)
            asr_text = f"热备 {asr_ready}/{asr_total}"
        else:
            asr_text = "未就绪"
        if self.translator.loaded:
            pool_ready = getattr(self.translator, "ready_count", 1)
            pool_total = getattr(self.translator, "total_count", 1)
            engine_text = f"翻译池 {pool_ready}/{pool_total}（{backend}）"
        else:
            engine_text = "等待本地模型"
        zh_en = self.translation_health.get("zh_en", "unknown")
        en_zh = self.translation_health.get("en_zh", "unknown")
        quality_text = f"中英 {zh_en} / 英中 {en_zh}"
        mic_text = "录音中" if self.is_running and not self.paused else ("已暂停" if self.is_running else "待命")
        self.device_status.setText(
            f"麦克风：{mic_text}\n"
            f"麦克风增益：{self.mic_gain:.1f}x\n"
            f"噪音级别：{self.noise_level:.1f}\n"
            f"自动调参：{'开' if self.auto_audio_tune else '关'}\n"
            f"ASR：{asr_text}\n"
            f"翻译引擎：{engine_text}\n"
            f"翻译质量：{quality_text}"
        )
        if self.fullscreen_pause_btn:
            self.fullscreen_pause_btn.setText(self._fullscreen_control_text())
            self.fullscreen_pause_btn.setEnabled(True)
        if self.startup_messages:
            self.status_bar.showMessage("；".join(self.startup_messages[-2:]))
        else:
            self.status_bar.showMessage("旺财已启动")

    def closeEvent(self, event) -> None:
        self._flush_asr_buffer(force=True)
        if self.recorder:
            self.recorder.stop()
        self._safely_cancel_workers()
        if self.qwen_enhancer:
            self.qwen_enhancer.stop()
        if self.translator:
            self.translator.stop()
        self.store.close()
        event.accept()


def bootstrap_components(app: QApplication):
    loading = LoadingDialog()
    loading.show()
    startup_messages = []

    translator = TranslationPool()
    loading.set_step("加载本地翻译模型池...")
    if translator.load(progress=loading.set_step, timeout_sec=180):
        startup_messages.append("本地翻译模型池已加载")
    else:
        startup_messages.append(translator.last_error or "本地翻译模型未就绪")

    loading.set_step("加载 ASR 模型...")
    asr_engine = None
    try:
        asr_engine = ASRFallbackEngine(
            model_dir=str(MODELS_DIR / "sherpa-onnx-paraformer-zh-2023-09-14"),
            en_model_dir=str(MODELS_DIR / "en"),
        )
        asr_engine.init_async()
        deadline = time.time() + 90
        while not getattr(asr_engine, "fully_initialized", asr_engine.initialized) and time.time() < deadline:
            app.processEvents()
            time.sleep(0.1)
        ready_count = getattr(asr_engine, "ready_count", 1 if asr_engine.initialized else 0)
        total_count = getattr(asr_engine, "total_count", 1)
        startup_messages.append(
            f"ASR 热备已加载 {ready_count}/{total_count}" if asr_engine.initialized else "ASR 加载超时"
        )
    except Exception as exc:
        startup_messages.append(f"ASR 加载失败：{exc}")

    loading.set_step("准备会议工作台...")
    app.processEvents()
    loading.close()
    return translator, asr_engine, startup_messages


if __name__ == "__main__":
    startup_log("__main__ begin")
    app = QApplication(sys.argv)
    startup_log("QApplication ready")
    app.setStyle("Fusion")
    try:
        PID_PATH.write_text(str(os.getpid()), encoding="utf-8")
    except Exception:
        pass
    window = WangcaiMainWindow()
    startup_log("window constructed")
    window.show()
    window.raise_()
    window.activateWindow()
    startup_log(f"window.show called visible={window.isVisible()}")
    code = app.exec()
    startup_log(f"app.exec returned {code}")
    try:
        PID_PATH.unlink(missing_ok=True)
    except Exception:
        pass
    sys.exit(code)
