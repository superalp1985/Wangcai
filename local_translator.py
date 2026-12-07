"""Local translation backend for Wangcai.

Runs llama.cpp's llama-server as a local HTTP service and talks to it via the
OpenAI-compatible /v1/chat/completions endpoint.

Encoding policy (important on Windows):
- Never exchange Chinese text through a console pipe (GBK code page mangles it).
- Request bodies are JSON encoded with ensure_ascii=True so the wire payload is
  pure ASCII regardless of any proxy/console in between.
- Responses are force-decoded as UTF-8.
- llama-server stdout/stderr go to a UTF-8 log file, never to the console.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import threading
from datetime import datetime
from pathlib import Path

import requests

from app_paths import DATA_DIR, find_llama_dir, find_translation_model


class LocalTranslator:
    def __init__(
        self,
        model_path: str | Path | None = None,
        llama_dir: str | Path | None = None,
        host: str = "127.0.0.1",
        port: int = 18080,
        ctx_size: int = 4096,
        parallel: int = 2,
        no_mmap: bool | None = None,
        mlock: bool | None = None,
    ):
        self.model_path = Path(model_path) if model_path else find_translation_model()
        self.llama_dir = Path(llama_dir) if llama_dir else find_llama_dir()
        self.host = host
        env_port = os.environ.get("WANGCAI_LLAMA_PORT")
        self.port = int(env_port) if env_port and int(port) == 18080 else int(port)
        self.ctx_size = ctx_size
        self.parallel = parallel
        self.no_mmap = self._env_bool("WANGCAI_LLAMA_NO_MMAP", True) if no_mmap is None else bool(no_mmap)
        self.mlock = self._env_bool("WANGCAI_LLAMA_MLOCK", False) if mlock is None else bool(mlock)
        self.process: subprocess.Popen | None = None
        self.loaded = False
        self.last_error = ""
        self.name = f"translator:{self.port}"
        self.log_path = DATA_DIR / "translator_runtime.log"
        self.server_log_path = DATA_DIR / f"llama_server_{self.port}.log"
        self._server_log_handle = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @staticmethod
    def _env_bool(name: str, default: bool) -> bool:
        value = os.environ.get(name)
        if value is None:
            return default
        return value.strip().lower() in {"1", "true", "yes", "on"}

    @staticmethod
    def _hidden_startupinfo() -> subprocess.STARTUPINFO | None:
        if os.name != "nt":
            return None
        info = subprocess.STARTUPINFO()
        info.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        info.wShowWindow = subprocess.SW_HIDE
        return info

    # ------------------------------------------------------------------ load

    def load(self, progress=None, timeout_sec: int = 180) -> bool:
        if self._server_ready():
            self.loaded = True
            return True

        if not self.model_path or not self.model_path.exists():
            self.last_error = f"未找到本地翻译模型: {self.model_path}"
            return False

        server = self.llama_dir / "llama-server.exe"
        if not server.exists():
            self.last_error = f"未找到 llama-server.exe: {server}"
            return False

        if progress:
            progress(f"正在加载本地翻译模型: {self.model_path.name}")

        env = os.environ.copy()
        env["PATH"] = str(self.llama_dir) + os.pathsep + env.get("PATH", "")

        cmd = [
            str(server),
            "--model", str(self.model_path),
            "--host", self.host,
            "--port", str(self.port),
            "--ctx-size", str(self.ctx_size),
            "-np", str(self.parallel),
            "--no-webui",
            "--alias", "wangcai-local",
        ]
        if self.no_mmap:
            # Force the GGUF into process memory at startup instead of relying
            # on OS-backed mmap pages. This makes startup slower but avoids
            # HDD page-fault stalls during live translation.
            cmd.append("--no-mmap")
        if self.mlock:
            cmd.append("--mlock")
        try:
            self.server_log_path.parent.mkdir(parents=True, exist_ok=True)
            self._server_log_handle = self.server_log_path.open("a", encoding="utf-8", errors="replace")
            self._server_log_handle.write(
                f"\n[{datetime.now().isoformat(timespec='seconds')}] starting llama-server "
                f"model={self.model_path.name} backend=cpu no_mmap={self.no_mmap} mlock={self.mlock}\n"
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
            self.last_error = f"llama-server 启动失败: {exc}"
            return False

        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            if self.process.poll() is not None:
                self.last_error = f"llama-server 异常退出，详见 {self.server_log_path}"
                return False
            if self._server_ready():
                self.loaded = True
                self._log_runtime(f"llama-server ready on {self.base_url} ({self.model_path.name})")
                return True
            time.sleep(0.5)

        self.last_error = "等待本地翻译模型就绪超时"
        return False

    def _server_ready(self) -> bool:
        try:
            resp = requests.get(f"{self.base_url}/health", timeout=1.5)
            return resp.status_code == 200
        except requests.RequestException:
            return False

    def _ensure_ready_or_restart(self) -> bool:
        if self.loaded and self.process and self.process.poll() is None:
            return True
        if self._server_ready():
            self.loaded = True
            return True
        # Server died (driver reset, OOM, manual kill): try one relaunch.
        self._log_runtime("llama-server health check failed, attempting restart")
        self.stop()
        return self.load(timeout_sec=120)

    def _log_runtime(self, message: str) -> None:
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(f"[{datetime.now().isoformat(timespec='seconds')}] {message}\n")
        except Exception:
            pass

    # ------------------------------------------------------------- translate

    def _post_chat(self, payload: dict, stream: bool, timeout) -> requests.Response:
        """POST a chat completion with ASCII-safe body and explicit UTF-8."""
        body = json.dumps(payload, ensure_ascii=True).encode("ascii")
        resp = requests.post(
            f"{self.base_url}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json; charset=utf-8"},
            stream=stream,
            timeout=timeout,
        )
        resp.raise_for_status()
        resp.encoding = "utf-8"
        return resp

    def translate_stream(self, text: str, context_pairs, target_lang: str = "en", glossary_lines=None):
        if not self._ensure_ready_or_restart():
            raise RuntimeError(self.last_error or "本地翻译模型未就绪")

        payload = {
            "model": "wangcai-local",
            "messages": [
                {"role": "user", "content": self._build_prompt(text, target_lang, glossary_lines, context_pairs)},
            ],
            "temperature": 0.12,
            "top_p": 0.8,
            "repeat_penalty": 1.08,
            "max_tokens": 256,
            "stream": True,
        }

        pieces: list[str] = []
        with self._post_chat(payload, stream=True, timeout=(4, 30)) as resp:
            for line in resp.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                token = chunk["choices"][0].get("delta", {}).get("content")
                if token:
                    pieces.append(token)
                    yield token
        result = "".join(pieces).strip()

        if self._looks_bad(result):
            self._log_runtime(f"suspicious translation output: {result[:80]!r}")

    def translate(self, text: str, context_pairs, target_lang: str = "en", glossary_lines=None) -> str:
        return "".join(self.translate_stream(text, context_pairs, target_lang, glossary_lines))

    @staticmethod
    def _looks_bad(text: str) -> bool:
        cleaned = (text or "").strip()
        if not cleaned:
            return True
        visible = len([ch for ch in cleaned if not ch.isspace()])
        # A wall of question marks or U+FFFD means mojibake somewhere upstream.
        broken = cleaned.count("?") + cleaned.count("\ufffd")
        return visible >= 6 and broken / max(visible, 1) > 0.55

    def is_translation_ready(self, text: str, target_lang: str = "en") -> bool:
        if not text.strip() or not self._server_ready():
            return True
        target = "English" if target_lang == "en" else "Simplified Chinese"
        payload = {
            "model": "wangcai-local",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You decide if live ASR text is complete enough for meeting interpretation. "
                        "Reply with exactly READY or WAIT. READY means translate now. "
                        "WAIT means it sounds like a fragment that needs the next ASR chunk."
                    ),
                },
                {"role": "user", "content": f"Target: {target}\nASR text:\n{text}\nDecision:"},
            ],
            "temperature": 0.0,
            "max_tokens": 4,
            "stream": False,
        }
        try:
            resp = self._post_chat(payload, stream=False, timeout=(2, 8))
            content = resp.json()["choices"][0]["message"]["content"].strip().upper()
            return "WAIT" not in content
        except Exception:
            return True

    # --------------------------------------------------------------- prompts

    @staticmethod
    def _build_prompt(text: str, target_lang: str, glossary_lines=None, context_pairs=None) -> str:
        """Official Hunyuan-MT prompt template with same-direction context only."""
        target = "英语" if target_lang == "en" else "中文"
        lines = []
        context_pairs = context_pairs or []
        if context_pairs:
            lines.append("参考上文（只用于保持术语和指代一致，不要翻译上文）：")
            for pair in context_pairs[-4:]:
                src = str(pair.get("source", "")).strip()
                tgt = str(pair.get("target", "")).strip()
                if src and tgt:
                    lines.append(f"原文：{src}")
                    lines.append(f"译文：{tgt}")
            lines.append("")
        prompt = f"把下面的文本翻译成{target}，不要额外解释。"
        if glossary_lines:
            terms = "；".join(str(line) for line in glossary_lines[:20])
            prompt += f"（术语对照：{terms}）"
        lines.append(prompt)
        lines.append("")
        lines.append(text)
        return "\n".join(lines)

    # ------------------------------------------------------------------ stop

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


class TranslationPool:
    """Two resident llama-server instances with sentence-level scheduling.

    Context is owned by the caller and passed into every request, so switching
    instances does not split conversational memory.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        llama_dir: str | Path | None = None,
        host: str = "127.0.0.1",
        base_port: int = 18080,
        pool_size: int = 2,
        block_size: int = 8,
        ctx_size: int = 4096,
        parallel: int = 1,
        no_mmap: bool | None = None,
        mlock: bool | None = None,
    ):
        self.host = host
        self.base_port = int(os.environ.get("WANGCAI_LLAMA_PORT", base_port))
        self.pool_size = max(1, int(os.environ.get("WANGCAI_TRANSLATOR_POOL_SIZE", pool_size)))
        self.block_size = max(1, int(os.environ.get("WANGCAI_TRANSLATOR_BLOCK_SIZE", block_size)))
        if self.pool_size > 1:
            # Keep total CPU pressure close to the old single instance default.
            parallel = int(os.environ.get("WANGCAI_LLAMA_PARALLEL_PER_INSTANCE", parallel))
        self.instances = [
            LocalTranslator(
                model_path=model_path,
                llama_dir=llama_dir,
                host=host,
                port=self.base_port + idx,
                ctx_size=ctx_size,
                parallel=parallel,
                no_mmap=no_mmap,
                mlock=mlock,
            )
            for idx in range(self.pool_size)
        ]
        self.loaded = False
        self.last_error = ""
        self.next_index = 0
        self.inflight = [0 for _ in self.instances]
        self.lock = threading.RLock()
        self.log_path = DATA_DIR / "translator_runtime.log"

    @property
    def model_path(self):
        return self.instances[0].model_path

    @property
    def llama_dir(self):
        return self.instances[0].llama_dir

    def load(self, progress=None, timeout_sec: int = 180) -> bool:
        ok_count = 0
        errors = []
        per_timeout = max(60, int(timeout_sec))
        for idx, inst in enumerate(self.instances):
            if progress:
                progress(f"加载本地翻译模型 {idx + 1}/{len(self.instances)}: {inst.model_path.name}")
            if inst.load(progress=None, timeout_sec=per_timeout):
                ok_count += 1
            else:
                errors.append(f"{idx + 1}: {inst.last_error}")
        self.loaded = ok_count > 0
        self.last_error = "" if self.loaded else "；".join(errors)
        self._log_runtime(f"translation pool loaded {ok_count}/{len(self.instances)}")
        return self.loaded

    def _log_runtime(self, message: str) -> None:
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(f"[{datetime.now().isoformat(timespec='seconds')}] {message}\n")
        except Exception:
            pass

    def _healthy_indices(self) -> list[int]:
        return [
            idx
            for idx, inst in enumerate(self.instances)
            if inst.loaded and inst.process and inst.process.poll() is None
        ]

    @property
    def ready_count(self) -> int:
        return len(self._healthy_indices())

    @property
    def total_count(self) -> int:
        return len(self.instances)

    def _reserve_primary_index(self) -> int:
        with self.lock:
            healthy = self._healthy_indices()
            if not healthy:
                idx = self.next_index % len(self.instances)
                self.inflight[idx] += 1
                return idx

            idle = [idx for idx in healthy if self.inflight[idx] == 0]
            candidates = idle or healthy
            for offset in range(len(self.instances)):
                idx = (self.next_index + offset) % len(self.instances)
                if idx in candidates:
                    self.next_index = (idx + 1) % len(self.instances)
                    self.inflight[idx] += 1
                    return idx

            idx = min(healthy, key=lambda item: self.inflight[item])
            self.next_index = (idx + 1) % len(self.instances)
            self.inflight[idx] += 1
            return idx

    def _select_fallback_indices(self, primary: int) -> list[int]:
        return [idx for idx in self._healthy_indices() if idx != primary]

    def _reserve_fallback_index(self, idx: int) -> None:
        with self.lock:
            self.inflight[idx] += 1

    def _release_index(self, idx: int) -> None:
        with self.lock:
            if 0 <= idx < len(self.inflight):
                self.inflight[idx] = max(0, self.inflight[idx] - 1)

    def _translate_stream_with_instance(self, idx: int, text: str, context_pairs, target_lang: str, glossary_lines):
        inst = self.instances[idx]
        for token in inst.translate_stream(text, context_pairs, target_lang=target_lang, glossary_lines=glossary_lines):
            yield token

    def translate_stream(self, text: str, context_pairs, target_lang: str = "en", glossary_lines=None):
        if not self.loaded:
            raise RuntimeError(self.last_error or "本地翻译模型未就绪")
        primary = self._reserve_primary_index()
        attempts = [primary] + self._select_fallback_indices(primary)
        last_exc = None
        for idx in attempts:
            pieces = []
            reserved = idx == primary
            if not reserved:
                self._reserve_fallback_index(idx)
                reserved = True
            try:
                for token in self._translate_stream_with_instance(idx, text, context_pairs, target_lang, glossary_lines):
                    pieces.append(token)
                    yield token
                result = "".join(pieces)
                if LocalTranslator._looks_bad(result):
                    self._log_runtime(f"instance {idx} suspicious output: {result[:80]!r}")
                return
            except Exception as exc:
                last_exc = exc
                self._log_runtime(f"instance {idx} failed, trying fallback: {exc}")
                continue
            finally:
                if reserved:
                    self._release_index(idx)
        raise RuntimeError(str(last_exc) if last_exc else "翻译模型不可用")

    def translate(self, text: str, context_pairs, target_lang: str = "en", glossary_lines=None) -> str:
        return "".join(self.translate_stream(text, context_pairs, target_lang, glossary_lines))

    def is_translation_ready(self, text: str, target_lang: str = "en") -> bool:
        idx = self._reserve_primary_index()
        try:
            return self.instances[idx].is_translation_ready(text, target_lang=target_lang)
        except Exception:
            for fb in self._select_fallback_indices(idx):
                try:
                    return self.instances[fb].is_translation_ready(text, target_lang=target_lang)
                except Exception:
                    continue
            return True
        finally:
            self._release_index(idx)

    def stop(self) -> None:
        for inst in self.instances:
            inst.stop()
        self.loaded = False
