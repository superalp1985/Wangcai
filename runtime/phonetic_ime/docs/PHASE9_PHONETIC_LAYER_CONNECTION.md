# 第九阶段：真正接入 ASR 发音层

时间：2026-06-16

## 纠正方向

不能走：

```text
音频 -> ASR 最终文字 -> 拼音 -> Rime
```

这条路没有意义，会把 ASR 最终文字错误带进后续链路。

本阶段改为：

```text
音频 -> 发音 token + timestamp -> 停顿切分 -> Rime
```

## 现有 Paraformer 结论

旺财当前主 ASR：

```text
E:\translater\models\sherpa-onnx-paraformer-zh-2023-09-14
E:\translater\models\en
```

sherpa-onnx result 可以导出：

```text
tokens
timestamps
```

但这些 tokens 是汉字/BPE 文本 token，不是发音层：

```text
中文：你 好 我 叫 ...
英文：hol@@ ly the internet ...
```

因此当前 Paraformer result 不能作为本实验的发音层。

## 真正发音层模型

使用 sherpa-onnx 官方 phone/ppinyin KWS Zipformer 模型：

```text
https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20.tar.bz2
```

本地目录：

```text
E:\translater_experiments\phonetic_ime\models\sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20
```

它的输出是真发音 token：

中文：

```text
j iǎng y ǒu b ó
```

英文：

```text
AE1 F T ER0 ...
```

## 新增脚本

导出发音层：

```text
E:\translater_experiments\phonetic_ime\scripts\export_phonetic_layer.py
```

一键音频到 Rime 探测：

```text
E:\translater_experiments\phonetic_ime\scripts\audio_phonetic_rime_probe.py
```

## 中文发音层输出样例

命令：

```powershell
py -3.12 E:\translater_experiments\phonetic_ime\scripts\export_phonetic_layer.py E:\translater_experiments\phonetic_ime\models\sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20\test_wavs\zh_4.wav --timing-out E:\translater_experiments\phonetic_ime\data\real_audio\zh_4_phonetic_units.txt
```

输出：

```text
jiang3 640 880
you3 880 1160
bo2 1160 1720
bei4 1720 2040
pai1 2040 2320
dao4 2320 2640
dai4 2640 2840
zhe 2840 3040
nv3 3040 3280
er2 3280 3560
chu1 3560 3800
you2 3800 3880
```

## 英文发音层输出样例

```text
AE1 480 600
F 600 640
T 640 720
ER0 720 880
ER1 880 1000
L 1000 1080
IY0 1080 1200
```

## 音频到 Rime 测试

官方中文测试音频：

```text
RAW_PHONETIC=jiǎngyǒubóbèipāidàodàizhenǚérchūyóu
UNITS=jiang3 you3 bo2 bei4 pai1 dao4 dai4 zhe nv3 er2 chu1 you2
RIME  jiang3you3bo2bei4pai1dao4dai4zhenv3er2chu1you2  讲有伯被拍到带这女儿出游
```

真人中文样本：

```text
RAW_PHONETIC=nǐhǎowǒjiǎngmawūdejuéshǐwùdeshēngyīnwǒxǐhuandiānnǎozhōngwénhéwēijǐbáikě
UNITS=ni3 hao3 wo3 jiang3 ma wu1 de jue2 shi3 wu4 de sheng1 yin1 wo3 xi3 huan dian1 nao3 zhong1 wen2 he2 wei1 ji3 bai2 ke3
RIME  ...  你好我讲吗屋得觉使物得声音我喜还滇脑中文和危几白可
```

这说明链路已经接到发音层，但发音模型本身会听错音。Rime 只能根据发音层给出的音走，不能凭空修正明显错误的音。

## 关键修正

严格训练词典增加了两套编码：

```text
带声调编码
去声调编码
```

原因：发音模型会漏调、错调或输出轻声。只用严格声调码会导致 Rime 候选断掉。加入去调路径后：

```text
weijibaike -> 维基百科
nihao -> 你好
```

## 当前结论

已经完成真正的发音层接入：

```text
audio
  -> ppinyin / ARPAbet phonetic tokens
  -> token start_ms end_ms
  -> pause_boundary_segmenter
  -> Rime
```

下一阶段问题不再是“接没接发音层”，而是发音模型质量：

1. 这个 KWS/Zipformer 模型可输出发音 token，但不是专门为完整听写优化。
2. 普通话真实长句中会有音素错误、漏调、错调。
3. 要做商品级效果，需要找或训练一个真正面向连续语音的 pinyin/phoneme ASR，而不是 KWS 模型。
