# Contributing to Wangcai

旺财的核心路线是：本地、离线、可解释、可回滚。贡献代码或词库时，请优先保持这四点。

## 开发环境

```powershell
py -3.12 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

启动：

```powershell
start_wangcai.vbs
```

或开发调试：

```powershell
py -3.12 launch_wangcai.py
```

## 目录约定

- `main_window.py`：主界面与交互逻辑
- `asr_engine.py`：录音、VAD、ASR 分流
- `asr_postprocess.py`：中文词级查表校验
- `english_asr_normalizer.py`：英文保守规则与术语规范化
- `local_translator.py`：llama.cpp 翻译后端
- `master_dict.json`：主词库
- `ASR_LOOKUP_OPTIMIZATION.md`：ASR 查表迭代路线

## ASR 规则贡献原则

1. 优先补词库，不优先写后处理。
2. 中文只做词级同音/近音修正，不做单字频率替换。
3. 英文只做术语、缩写、少量稳定音近错例。
4. 每条规则必须来自真实错例。
5. 宁可漏改，不要误伤正常句。
6. 新增规则后必须跑中文、英文、中英混合三类测试。

## 翻译后端原则

- 默认 CPU llama.cpp。
- 不依赖 GPU/CUDA。
- 不让中文经过控制台管道。
- 请求体使用 ASCII-safe JSON，响应强制 UTF-8。
- Hy-MT2 使用官方简洁模板，不加长 system prompt。

## UI 原则

- 会议场景优先：少干扰、少花活。
- 原文 ASR 直接显示，不做假流式。
- 译文可以流式显示。
- 全屏模式必须保留开始/暂停/继续。

## 提交前检查

```powershell
py -3.12 -m py_compile app_paths.py asr_engine.py asr_postprocess.py asr_punctuate.py async_translation_worker.py context_manager.py english_asr_normalizer.py glossary.py launch_wangcai.py local_translator.py main_window.py qt_compat.py session_store.py
```

如果改了 ASR 词库或规则，还需要记录：

- 原始 ASR 输出
- 期望输出
- 修改位置
- 是否可能误伤
- 中文/英文/混合测试结果
