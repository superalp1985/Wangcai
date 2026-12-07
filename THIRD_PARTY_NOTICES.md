# Third-Party Notices

Wangcai Translator is a non-commercial source-available project. It bundles or
interfaces with third-party models, libraries, runtimes, and dictionaries. Each
third-party component remains under its own license and terms.

## Main Components

| Component | Purpose | Upstream / Source | License / Terms |
| --- | --- | --- | --- |
| Tencent Hy-MT3-1.8B / GGUF quantization | Local Chinese-English / English-Chinese translation | https://huggingface.co/tencent/Hy-MT3-1.8B | Apache-2.0 on the official Hugging Face model card. |
| Ceva-IP DPDFNet ONNX model | Neural speech enhancement before ASR | https://huggingface.co/Ceva-IP/DPDFNet | Apache-2.0. |
| Qwen3.5-2B GGUF | Background bilingual summary and optional light post-editing | User-provided GGUF under `models/qwen3.5-2b-q4km` | Follow the exact Hugging Face/GGUF repository license and model card bundled or referenced by the downloaded file. |
| sherpa-onnx | Offline ASR runtime | https://github.com/k2-fsa/sherpa-onnx | Apache-2.0. |
| sherpa-onnx Paraformer Chinese model | Offline Chinese ASR | k2-fsa / sherpa-onnx model release | Follow the model release license; sherpa-onnx project is Apache-2.0. |
| sherpa-onnx English model | Offline English ASR | k2-fsa / sherpa-onnx model release | Follow the model release license; sherpa-onnx project is Apache-2.0. |
| llama.cpp / llama-server | Local GGUF inference server | https://github.com/ggml-org/llama.cpp | MIT license. |
| librime / Rime | Local phonetic input method decoding | https://github.com/rime/librime | BSD-3-Clause. |
| Hallelujah IM resources | English input-method style correction | Upstream Hallelujah IM project | Follow upstream project license and bundled notices. |
| PySide6 / Qt for Python | Desktop UI | https://doc.qt.io/qtforpython-6/ | LGPL/commercial options depending on Qt distribution. |
| Cython | Build protected `.pyd` modules | https://cython.org/ | Apache-2.0. |

## Notes

- The Wangcai project license does not relicense third-party components.
- If you redistribute a build, keep this notice and all upstream license files.
- If you replace a model, update this file with the exact model repository,
  model card, and license.
- The install package is intended for non-commercial trial, education, and
  internal evaluation.

## Sources Checked

- Tencent Hy-MT3-1.8B Hugging Face model card lists `License: apache-2.0`.
- Ceva-IP DPDFNet Hugging Face model card lists `License: apache-2.0`.
- The sherpa-onnx GitHub repository lists Apache-2.0.
- The librime GitHub repository lists BSD-3-Clause.
- Qwen GGUF licenses vary by exact repository; keep the downloaded model's
  upstream license/model card with the release package.
