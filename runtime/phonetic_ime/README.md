# Wangcai Phonetic IME Experiment

This is a side experiment for Wangcai Translator. It does not modify the main app.

## Current Chain

```text
audio
  -> sherpa-onnx phonetic token layer
  -> token timestamps
  -> pause boundary segmentation
  -> wangcai_master_strict_trained Rime schema
  -> final text
```

Rules:

```text
Tone/stress is preferred when present.
Tone-less fallback is used only when the audio/model did not provide tone.
```

## Main Commands

Export phonetic units:

```powershell
py -3.12 E:\translater_experiments\phonetic_ime\scripts\export_phonetic_layer.py <audio>
```

Run audio through the full probe:

```powershell
py -3.12 E:\translater_experiments\phonetic_ime\scripts\audio_phonetic_rime_probe.py <audio> --profile mixed
```

Force tone-less fallback test:

```powershell
py -3.12 E:\translater_experiments\phonetic_ime\scripts\audio_phonetic_rime_probe.py <audio> --profile mixed --detone
```

Rebuild strict trained schema:

```powershell
py -3.12 E:\translater_experiments\phonetic_ime\scripts\strict_train_sentences.py `
  E:\translater_experiments\phonetic_ime\data\training_sentences\zh_dialogue_1000.txt `
  E:\translater_experiments\phonetic_ime\data\training_sentences\zh_news_1000.txt `
  E:\translater_experiments\phonetic_ime\data\training_sentences\en_dialogue_1000.txt `
  E:\translater_experiments\phonetic_ime\data\training_sentences\en_news_1000.txt
```

## Important Paths

```text
schemas\wangcai_master_strict_trained.schema.yaml
schemas\wangcai_master_strict_trained.dict.yaml
runtime\rime_shared
runtime\rime_user\build
models\sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20
data\real_audio_corpus
```
