"""Low-priority Qwen background enhancer for Wangcai.

This service is deliberately outside the live ASR/translation path. It runs a
third llama-server on CPU with a tiny thread budget and serializes all requests.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

import requests

from app_paths import APP_DIR, DATA_DIR, find_llama_dir


QWEN_MODEL = APP_DIR / "models" / "qwen3.5-2b-q4km" / "Qwen3.5-2B-Q4_K_M.gguf"


class QwenEnhancer:
    def __init__(self, host: str = "127.0.0.1", port: int = 18082, threads: int = 2):
        self.host = host
        self.port = int(os.environ.get("WANGCAI_QWEN_PORT", port))
        self.threads = max(1, int(os.environ.get("WANGCAI_QWEN_THREADS", threads)))
        self.model_path = Path(os.environ.get("WANGCAI_QWEN_MODEL", str(QWEN_MODEL)))
        self.llama_dir = find_llama_dir()
        self.loaded = False
        self.last_error = ""
        self.process: subprocess.Popen | None = None
        self.lock = threading.RLock()
        self.log_path = DATA_DIR / "qwen_enhancer.log"
        self.server_log_path = DATA_DIR / "qwen_server_18082.log"
        self._server_log_handle = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @staticmethod
    def _hidden_startupinfo() -> subprocess.STARTUPINFO | None:
        if os.name != "nt":
            return None
        info = subprocess.STARTUPINFO()
        info.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        info.wShowWindow = subprocess.SW_HIDE
        return info

    def _log(self, message: str) -> None:
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(f"[{datetime.now().isoformat(timespec='seconds')}] {message}\n")
        except Exception:
            pass

    def _server_ready(self) -> bool:
        try:
            return requests.get(f"{self.base_url}/health", timeout=1.0).status_code == 200
        except requests.RequestException:
            return False

    def load(self, timeout_sec: int = 120) -> bool:
        if self._server_ready():
            self.loaded = True
            return True
        if not self.model_path.exists():
            self.last_error = f"Qwen model missing: {self.model_path}"
            return False
        server = self.llama_dir / "llama-server.exe"
        if not server.exists():
            self.last_error = f"llama-server missing: {server}"
            return False

        env = os.environ.copy()
        env["PATH"] = str(self.llama_dir) + os.pathsep + env.get("PATH", "")
        cmd = [
            str(server),
            "--model", str(self.model_path),
            "--host", self.host,
            "--port", str(self.port),
            "--ctx-size", "4096",
            "--threads", str(self.threads),
            "--threads-batch", str(self.threads),
            "-np", "1",
            "--no-mmap",
            "--no-webui",
            "--reasoning", "off",
            "--reasoning-budget", "0",
            "--chat-template-kwargs", '{"enable_thinking":false}',
            "--alias", "wangcai-qwen",
        ]
        try:
            self.server_log_path.parent.mkdir(parents=True, exist_ok=True)
            self._server_log_handle = self.server_log_path.open("a", encoding="utf-8", errors="replace")
            self._server_log_handle.write(
                f"\n[{datetime.now().isoformat(timespec='seconds')}] starting qwen "
                f"model={self.model_path.name} threads={self.threads}\n"
            )
            self._server_log_handle.flush()
            self.process = subprocess.Popen(
                cmd,
                cwd=str(self.llama_dir),
                env=env,
                stdout=self._server_log_handle,
                stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                startupinfo=self._hidden_startupinfo(),
            )
        except Exception as exc:
            self.last_error = f"Qwen start failed: {exc}"
            return False

        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            if self.process and self.process.poll() is not None:
                self.last_error = f"Qwen exited, see {self.server_log_path}"
                return False
            if self._server_ready():
                self.loaded = True
                self._log(f"ready on {self.base_url}")
                return True
            time.sleep(0.5)
        self.last_error = "Qwen load timeout"
        return False

    def _post_chat(self, messages: list[dict], max_tokens: int = 512, temperature: float = 0.1) -> str:
        if not self.loaded and not self.load(timeout_sec=90):
            raise RuntimeError(self.last_error or "Qwen not ready")
        payload = {
            "model": "wangcai-qwen",
            "messages": messages,
            "temperature": temperature,
            "top_p": 0.8,
            "repeat_penalty": 1.05,
            "max_tokens": max_tokens,
            "stream": False,
        }
        body = json.dumps(payload, ensure_ascii=True).encode("ascii")
        with self.lock:
            resp = requests.post(
                f"{self.base_url}/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json; charset=utf-8"},
                timeout=(4, 120),
            )
        resp.raise_for_status()
        resp.encoding = "utf-8"
        data = resp.json()
        message = data.get("choices", [{}])[0].get("message", {})
        content = str(message.get("content", "") or "").strip()
        if content:
            return content
        # Qwen3 reasoning GGUFs may spend the first tokens in reasoning_content
        # when llama.cpp enables the thinking chat template. Treat empty content
        # as an empty answer; callers provide conservative fallbacks.
        return ""

    def suggest_patches_and_rewrite(self, source_text: str, translated_text: str, target_lang: str) -> dict:
        prompt = (
            "You are a lightweight post-editor for live interpretation ASR text.\n"
            "Only fix obvious homophone or near-sound word errors. Do not polish style.\n"
            "Rules:\n"
            "1. At most 3 word-level source patches per sentence.\n"
            "2. Do not reorder, expand, summarize, or add new facts.\n"
            "3. If there is no very clear ASR word error, return an empty patches array and keep the translation unchanged.\n"
            "4. Rewrite the translation only to reflect accepted source word patches. Do not do a new translation.\n"
            "5. Return strict JSON only, no markdown.\n"
            "Format: {\"patches\":[{\"from\":\"wrong word\",\"to\":\"right word\"}],\"rewritten_translation\":\"translation after light patch\"}\n\n"
            "/no_think\n"
            f"Target language: {target_lang}\n"
            f"ASR source text: {source_text}\n"
            f"Current translation: {translated_text}"
        )
        content = self._post_chat([{"role": "user", "content": prompt}], max_tokens=360, temperature=0.0)
        start = content.find("{")
        end = content.rfind("}")
        if start < 0 or end < start:
            return {"patches": [], "rewritten_translation": translated_text}
        data = json.loads(content[start:end + 1])
        patches = data.get("patches", [])
        if not isinstance(patches, list):
            patches = []
        return {
            "patches": patches[:3],
            "rewritten_translation": str(data.get("rewritten_translation") or translated_text),
        }

    def summarize_session(self, lines: list[str]) -> str:
        joined = "\n".join(lines)
        prompt = (
            "You are a meeting-note assistant. Summarize the live interpretation log below.\n"
            "Requirements: deduplicate repeated content, list key points and action items, "
            "keep important terms and conclusions, and do not invent facts.\n"
            "Output one Markdown document with BOTH Chinese and English sections.\n"
            "First write Chinese sections: 中文摘要, 关键结论, 待办事项, 风险 / 问题, 关键词.\n"
            "Then write English sections: English Summary, Key Conclusions, Action Items, Risks / Questions, Keywords.\n"
            "The two language sections must cover the same facts. Preserve important Chinese and English terms.\n\n"
            "/no_think\n"
            f"Live interpretation log:\n{joined}"
        )
        return self._post_chat([{"role": "user", "content": prompt}], max_tokens=1800, temperature=0.1)

    def stop(self) -> None:
        if self.process and self.process.poll() is None:
            pid = self.process.pid
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/PID", str(pid), "/T", "/F"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        check=False,
                    )
                else:
                    self.process.kill()
                try:
                    self.process.wait(timeout=3)
                except Exception:
                    pass
        self.process = None
        if self._server_log_handle:
            try:
                self._server_log_handle.close()
            except Exception:
                pass
            self._server_log_handle = None
        self.loaded = False
