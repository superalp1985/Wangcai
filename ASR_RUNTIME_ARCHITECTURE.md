# Wangcai ASR Runtime Architecture

This document records the current resident ASR routing design.

```mermaid
flowchart TD
    Mic["Microphone audio"] --> VAD["VoiceRecorder VAD<br/>gain + sentence boundary"]
    VAD --> Pool["ASRFallbackEngine<br/>2 resident complete engines"]

    Pool --> EngineA["ASREngine A<br/>primary / active"]
    Pool --> EngineB["ASREngine B<br/>hot standby fallback"]

    EngineA --> A_ZH["Chinese Paraformer<br/>resident"]
    EngineA --> A_EN["English Paraformer<br/>resident"]
    EngineA --> A_IME["Phonetic IME<br/>Rime + Hallelujah<br/>resident"]

    EngineB --> B_ZH["Chinese Paraformer<br/>resident"]
    EngineB --> B_EN["English Paraformer<br/>resident"]
    EngineB --> B_IME["Phonetic IME<br/>Rime + Hallelujah<br/>resident"]

    A_ZH --> A_ROUTE["Parallel route decision"]
    A_EN --> A_ROUTE
    A_IME --> A_ROUTE

    B_ZH --> B_ROUTE["Parallel route decision"]
    B_EN --> B_ROUTE
    B_IME --> B_ROUTE

    A_ROUTE --> Select["Return first healthy result<br/>mark engine healthy"]
    B_ROUTE --> Select

    Select --> Display["Display source text<br/>pause spaces preserved"]
    Display --> Translate["Local translator"]
```

## Routing Rules

- Each `ASREngine` loads Chinese ASR, English ASR, and phonetic IME at startup.
- `ASRFallbackEngine` keeps two complete `ASREngine` instances resident in memory.
- English ASR and Chinese route ASR run in parallel for each sentence.
- Pure English returns the English ASR result when the route is confidently English.
- Chinese and Chinese-English mixed speech use the Chinese route as the base output.
- Phonetic IME is used for terminology correction and fallback, not as a separate user-visible stream.
- The standby engine is used only if the active engine fails.

## Current Intent

- Keep ASR models hot in memory to avoid disk-load stutter.
- Avoid mixing Chinese and English ASR token streams.
- Preserve display spaces at spoken pause boundaries so the UI and translation model receive readable sentence segments.
- Keep fallback at the complete-engine level, not at a partial dictionary-rule level.

## Observed Results

These numbers are from local tests on the current Wangcai runtime.

### Chinese

Test audio:

- `osr_cn_0072_8k.wav`, about 20.0 seconds
- `osr_cn_0073_8k.wav`, about 21.9 seconds

Observed recognition:

- Resident run after warmup: about 1.0 second for a 21.9 second clip, roughly 20x realtime.
- Accuracy on the two checked Mandarin clips: 148/149 characters correct by manual reference alignment, about 99.3% character accuracy.
- Main remaining error type: same-pronunciation semantic choice, for example `邮箱` vs `油箱`.
- Display output now preserves spoken pause spaces at sentence-segment boundaries without splitting normal words.

Example output:

```text
院子门口不远处就是一个地铁站 这是一个美丽而神奇的景象 树上长满了又大又甜的桃子 海豚和鲸鱼的表演是很好看的节目 邮局门前的人行道上有一个蓝色的油箱
```

```text
他用画笔为自己画了一幅美丽的人生蓝图 一只白鹭站在河畔的浅水里 宿舍楼旁边的十字路口有一个公共汽车站 夏日的夕阳很美丽 尤其是夏日大平原的夕阳 那个年代已经一去不复返了
```

### English

Test set:

- First 10 local LibriSpeech `dev-clean-2` clips.
- Additional local `english_voice.wav` sanity check.

Observed recognition:

- Direct English ASR latency: about 0.03-0.13 seconds for 2-11 second clips.
- Full Wangcai `recognize()` latency: about 0.04-0.18 seconds for the same clips.
- First 10 LibriSpeech clips: about 7.8% WER overall.
- Excluding one difficult long fairy-tale clip: about 4.3% WER.
- Typical remaining errors are semantic or acoustically close choices, such as `raps` vs `wraps`, `fled in disgrace` vs `flooded disgrace`, and `away` vs `my way`.

### Robustness

- Both ASR engines are loaded before normal use, so runtime recognition is not blocked by model disk loading.
- If the active engine fails, the standby complete engine is tried automatically.
- Chinese/mixed and pure English paths do not share one token stream, which prevents cross-language token contamination.
- The system favors conservative correction: it avoids broad post-rules that can damage already-correct ASR text.
- The current weak spot is same-pronunciation semantic disambiguation. That requires stronger language-model context or more training-weight coverage, not more hard-coded replacement rules.
