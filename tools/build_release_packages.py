from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path


SOURCE_NORMAL = Path(r"E:\translater")
SOURCE_LITE = Path(r"E:\translater_lite")
PYTHON_RUNTIME = Path(r"E:\game\tools\python312")
RELEASE_ROOT = Path(r"E:\translater\release")
BUILD_ROOT = Path(r"E:\translater\release_build")

ROOT_SUFFIXES = {".py", ".pyd", ".json", ".md", ".txt", ".bat", ".vbs", ".ps1"}
ROOT_NAMES = {
    "LICENSE",
    ".gitignore",
}
EXCLUDED_DIRS = {
    ".git",
    ".venv",
    "__pycache__",
    "build",
    "data",
    "experiments",
    "outputs",
    "release",
    "release_build",
    "work",
}
EXCLUDED_FILE_NAMES = {
    "v5-zhihu-mascot-raw.png",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024 * 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_remove_tree(path: Path, allowed_root: Path) -> None:
    resolved = path.resolve()
    root = allowed_root.resolve()
    if resolved == root or root not in resolved.parents:
        raise RuntimeError(f"Refusing to remove unsafe path: {resolved}")
    if resolved.exists():
        shutil.rmtree(resolved)


def copy_file(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def copy_tree(source: Path, target: Path) -> None:
    shutil.copytree(
        source,
        target,
        ignore=shutil.ignore_patterns(
            "__pycache__",
            "*.pyc",
            "*.pyo",
            "*.log",
            "v5-zhihu-mascot-raw.png",
        ),
    )


def write_wrappers(stage: Path, title: str) -> None:
    install = (
        "@echo off\r\n"
        "chcp 65001 >nul\r\n"
        "call \"%~dp0install.bat\"\r\n"
    )
    start = (
        "@echo off\r\n"
        "chcp 65001 >nul\r\n"
        "call \"%~dp0start_wangcai.bat\"\r\n"
    )
    (stage / "INSTALL_WANGCAI.bat").write_text(install, encoding="utf-8")
    (stage / "LAUNCH_WANGCAI.bat").write_text(start, encoding="utf-8")

    install_readme = f"""旺财翻译 V5 {title} 一键安装说明

1. 请先把整个压缩包解压到硬盘目录，不要直接在压缩包内运行。
2. 双击 INSTALL_WANGCAI.bat。
3. 安装脚本会把程序复制到：
   %PUBLIC%\\{title}
4. 安装完成后会创建桌面快捷方式和开始菜单快捷方式，并自动启动。

本安装包已内置：
- Python 3.12
- 全部 Python 依赖
- 翻译模型
- 离线 ASR 模型
- 中英流式 ASR 模型
- AI 降噪模型
- llama-server 运行时

安装和使用不需要另外安装 Python、CUDA、Visual C++ 运行库或其他依赖。
如果 Windows 首次运行提示安全确认，请选择“更多信息”后确认运行。
"""
    (stage / "INSTALL_README_CN.txt").write_text(install_readme, encoding="utf-8")
    (stage / "VERSION.txt").write_text(
        "Wangcai Translator V5\n"
        "Build date: 2026-12-07\n"
        f"Edition: {title}\n",
        encoding="utf-8",
    )


def stage_project(
    source: Path,
    title: str,
    folder_name: str,
) -> Path:
    stage = BUILD_ROOT / folder_name
    safe_remove_tree(stage, BUILD_ROOT)
    stage.mkdir(parents=True)

    for entry in source.iterdir():
        if entry.is_dir():
            continue
        if entry.name in ROOT_NAMES or entry.suffix.lower() in ROOT_SUFFIXES:
            if entry.suffix.lower() == ".c":
                continue
            copy_file(entry, stage / entry.name)

    for directory in ("assets", "docs", "models", "runtime"):
        source_dir = source / directory
        if source_dir.is_dir():
            copy_tree(source_dir, stage / directory)

    copy_tree(PYTHON_RUNTIME, stage / "python")
    (stage / "data").mkdir(parents=True, exist_ok=True)
    write_wrappers(stage, title)
    return stage


def verify_bundled_python(stage: Path) -> None:
    pythonw = stage / "python" / "pythonw.exe"
    python = stage / "python" / "python.exe"
    if not pythonw.is_file() or not python.is_file():
        raise RuntimeError("Bundled Python runtime is incomplete")
    result = subprocess.run(
        [
            str(python),
            "-c",
            (
                "import PySide6, requests, numpy, sounddevice, sherpa_onnx; "
                "print('dependencies ok')"
            ),
        ],
        cwd=str(stage),
        capture_output=True,
        text=True,
        timeout=60,
    )
    if result.returncode != 0:
        raise RuntimeError(
            "Bundled dependency verification failed:\n"
            f"stdout={result.stdout}\nstderr={result.stderr}"
        )


def make_zip(stage: Path, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        output.unlink()
    subprocess.run(
        [
            "tar.exe",
            "-a",
            "-c",
            "-f",
            str(output),
            "-C",
            str(BUILD_ROOT),
            stage.name,
        ],
        check=True,
    )


def build_one(source: Path, title: str, folder_name: str, archive_name: str) -> Path:
    print(f"Staging {title}...")
    stage = stage_project(source, title, folder_name)
    print(f"Verifying bundled Python for {title}...")
    verify_bundled_python(stage)
    archive = RELEASE_ROOT / archive_name
    print(f"Creating {archive}...")
    make_zip(stage, archive)
    checksum = sha256(archive)
    checksum_file = archive.with_suffix(archive.suffix + ".sha256")
    checksum_file.write_text(f"{checksum}  {archive.name}\n", encoding="utf-8")
    print(f"Built {archive} ({archive.stat().st_size / 1024**3:.2f} GB)")
    return archive


def main() -> int:
    RELEASE_ROOT.mkdir(parents=True, exist_ok=True)
    BUILD_ROOT.mkdir(parents=True, exist_ok=True)
    build_one(
        SOURCE_NORMAL,
        "旺财翻译正式版",
        "WangcaiTranslator_V5",
        "WangcaiTranslator_V5_Windows_x64.zip",
    )
    build_one(
        SOURCE_LITE,
        "旺财翻译Lite版",
        "WangcaiTranslatorLite_V5",
        "WangcaiTranslatorLite_V5_Windows_x64.zip",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
