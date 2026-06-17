r"""Reproduce and avoid Windows Chinese prompt encoding issues.

This script is intentionally standalone. It does not depend on the Wangcai
project code.

Usage:
    python windows_llama_encoding_repro.py show
    python windows_llama_encoding_repro.py post --url http://127.0.0.1:18080/v1/chat/completions

The safe path uses json.dumps(..., ensure_ascii=True).encode("ascii"), so the
HTTP body contains only ASCII bytes. The JSON parser reconstructs Unicode from
\\uXXXX escapes inside llama-server.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

import requests


SAMPLE_TEXT = "请把这句话翻译成英文：今天我们测试 Open AI API 的中文输入。"


def printable(text: str) -> str:
    return text.encode("unicode_escape").decode("ascii")


def build_payload(text: str) -> dict[str, Any]:
    return {
        "model": "wangcai-local",
        "messages": [
            {
                "role": "user",
                "content": text,
            }
        ],
        "temperature": 0.2,
        "max_tokens": 128,
        "stream": False,
    }


def unsafe_ansi_replace_demo(text: str) -> str:
    """Simulate a narrow ANSI path that cannot represent Chinese."""
    return text.encode("cp1252", errors="replace").decode("cp1252")


def unsafe_utf8_misread_demo(text: str) -> str:
    """Simulate GBK bytes being decoded as UTF-8 by mistake."""
    return text.encode("gbk", errors="replace").decode("utf-8", errors="replace")


def make_safe_body(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, ensure_ascii=True).encode("ascii")


def make_unsafe_body(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def show() -> None:
    payload = build_payload(SAMPLE_TEXT)
    unsafe_body = make_unsafe_body(payload)
    safe_body = make_safe_body(payload)

    print("Original:")
    print(SAMPLE_TEXT)
    print("Unicode-escaped:")
    print(printable(SAMPLE_TEXT))
    print()

    print("Simulated ANSI replacement loss:")
    print(unsafe_ansi_replace_demo(SAMPLE_TEXT))
    print("Unicode-escaped:")
    print(printable(unsafe_ansi_replace_demo(SAMPLE_TEXT)))
    print()

    print("Simulated GBK bytes misread as UTF-8:")
    damaged = unsafe_utf8_misread_demo(SAMPLE_TEXT)
    try:
        print(damaged)
    except UnicodeEncodeError:
        print("[console cannot print replacement characters under current code page]")
    print("Unicode-escaped:")
    print(printable(damaged))
    print()

    print("Unsafe JSON body (ensure_ascii=False) contains raw UTF-8 Chinese bytes:")
    print(unsafe_body[:180])
    print()

    print("Safe JSON body (ensure_ascii=True) contains ASCII-only bytes:")
    print(safe_body[:260])
    print()

    print("Safe body is ASCII:", all(b < 128 for b in safe_body))
    print("Unsafe body is ASCII:", all(b < 128 for b in unsafe_body))


def post(url: str) -> None:
    payload = build_payload(SAMPLE_TEXT)
    body = make_safe_body(payload)
    response = requests.post(
        url,
        data=body,
        headers={"Content-Type": "application/json; charset=utf-8"},
        timeout=120,
    )
    response.raise_for_status()
    response.encoding = "utf-8"
    print(response.text)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("show", help="Show unsafe vs safe payloads")

    post_parser = sub.add_parser("post", help="POST an ASCII-safe request to llama-server")
    post_parser.add_argument(
        "--url",
        default="http://127.0.0.1:18080/v1/chat/completions",
        help="llama-server OpenAI-compatible chat completion URL",
    )

    args = parser.parse_args(argv)
    if args.command == "show":
        show()
    elif args.command == "post":
        post(args.url)
    else:
        parser.error(f"unknown command: {args.command}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
