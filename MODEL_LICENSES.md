# Model And Runtime License Notes

This file documents the model/runtime dependencies used by the packaged
Wangcai Translator build. It is not legal advice; verify each upstream model
card before redistribution.

## Translation Model

### Tencent Hy-MT3-1.8B

- Purpose: local translation model.
- Packaged path: `models/hy-mt3-1.8b/Hy-MT3-1.8B-Q8_0.gguf`
- Upstream model card: https://huggingface.co/tencent/Hy-MT3-1.8B
- License shown by upstream model card: Apache-2.0.
- Notes: The packaged file is a GGUF quantization. Keep the quantization
  source/repository information with public releases when available.

## Speech Enhancement Model

### Ceva-IP DPDFNet 2

- Purpose: neural speech enhancement before ASR.
- Packaged path: `models/speech-enhancement/dpdfnet2.onnx`
- Upstream model card: https://huggingface.co/Ceva-IP/DPDFNet
- License shown by upstream model card: Apache-2.0.
- Runtime: sherpa-onnx.

## Background Summary / Post-Edit Model

### Qwen3.5-2B Q4_K_M GGUF

- Purpose: background bilingual summary and optional light post-editing.
- Packaged path: `models/qwen3.5-2b-q4km/Qwen3.5-2B-Q4_K_M.gguf`
- Upstream: use the exact Hugging Face/GGUF repository from which the file was
  downloaded.
- License: follow the exact upstream model card and license for that GGUF.
- Notes: Qwen reasoning is disabled at runtime with llama.cpp server arguments
  so normal `message.content` is returned.

## ASR Models

### sherpa-onnx Paraformer Chinese

- Purpose: offline Chinese ASR.
- Packaged path: `models/sherpa-onnx-paraformer-zh-2023-09-14`
- Runtime project: https://github.com/k2-fsa/sherpa-onnx
- Runtime license: Apache-2.0.
- Model license: follow the specific sherpa-onnx model release.

### sherpa-onnx English

- Purpose: offline English ASR.
- Packaged path: `models/en`
- Runtime project: https://github.com/k2-fsa/sherpa-onnx
- Runtime license: Apache-2.0.
- Model license: follow the specific sherpa-onnx model release.

### sherpa-onnx Zipformer zh-en KWS/phonetic model

- Purpose: phonetic-layer experiment/runtime support.
- Packaged path: `models/sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20`
- Runtime project: https://github.com/k2-fsa/sherpa-onnx
- Runtime license: Apache-2.0.
- Model license: follow the specific model release.

## Input Method Runtime

### Rime / librime

- Purpose: Chinese phonetic input method decoding.
- Upstream: https://github.com/rime/librime
- License: BSD-3-Clause.

### Hallelujah IM resources

- Purpose: English input-method style correction resources.
- Packaged path: `runtime/phonetic_ime/external`
- License: follow upstream bundled license files.

## Inference Runtime

### llama.cpp

- Purpose: local GGUF HTTP inference server.
- Packaged path: `models/1.8q8/llama_cpp_b9601_cpu`
- Upstream: https://github.com/ggml-org/llama.cpp
- License: MIT.
