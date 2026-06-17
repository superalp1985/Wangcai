# 发音单元停顿边界规则

时间：2026-06-16

## 核心原则

不按词库分词，不在进入 Rime 前判断词是否合法。

只根据 ASR 输出的发音单元时间连续性加边界：

```text
小停顿 -> 词组边界 '
中停顿 -> 句子结束，整句送入 Rime
长停顿 -> 段落/说话轮次边界
```

Rime 负责后续智能拼音解码、词库路径搜索、纠错和权重判断。

## 初始阈值

中文：

```text
small_pause_ms    = 220
sentence_pause_ms = 650
long_pause_ms     = 1100
```

英文：

```text
small_pause_ms    = 250
sentence_pause_ms = 700
long_pause_ms     = 1200
```

混合句：

```text
small_pause_ms    = 240
sentence_pause_ms = 680
long_pause_ms     = 1150
```

## 为什么英文略长

英文词内音素更多，辅音簇和弱读更常见。小停顿阈值太短，容易把一个英文单词拆开。因此英文小停顿比中文略宽。

## 规则说明

### 词组边界

如果相邻发音单元之间静音间隔达到小停顿阈值，但低于句边界阈值：

```text
... unitA <pause >= small> unitB ...
```

输出：

```text
unitA'unitB
```

### 句边界

如果静音间隔达到中停顿阈值：

```text
... unitA <pause >= sentence> unitB ...
```

则上一句结束，送入 Rime 解码。下一发音单元开启新句。

### 长停顿

如果静音间隔达到长停顿阈值，除了结束句子，还可作为说话轮次/段落边界。

## 单词/音节处理

中文拼音：

```text
jin1 tian1 wo3 men tao3 lun4
```

根据停顿生成：

```text
jin1tian1'wo3men'tao3lun4
```

英文音素：

```text
W IH1 N D OW0 Z EY1 P IY1 AY1
```

根据停顿生成：

```text
wih1ndow0z'ey1piy1ay1
```

中英混合：

```text
jin1tian1'ce4shi4'ey1ay1'maa1dah0l
```

## 注意

`'` 只是告诉 Rime 有语音节奏边界，不代表前端已经完成分词。

词库、权重、模糊音、上下文纠错仍由 Rime 完成。
