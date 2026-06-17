# 第六阶段：中英文统一输入规则

时间：2026-06-16

## 最终规则

运行时不按词库做前置分词，不按词逐个查。

ASR 输出按自然停顿组织：

```text
小停顿 -> 插入 '
中停顿 -> 当前句结束，整句送入 Rime
```

中文使用带调拼音：

```text
jin1tian1'ce4shi4
```

英文使用完整英文单词作为一个单元：

```text
ai'model
```

中英文混合：

```text
jin1tian1'ce4shi4'ai'model
```

Rime 输出：

```text
今天测试AImodel
```

## 重要原则

`'` 不是程序分词结果，而是语音节奏边界。

也就是说：

```text
一口气连续读 -> 拼在一起
小停顿 -> 加 '
中停顿 -> 解码一句
```

前端不判断这个词是不是词库里的词，不自己造词，也不按词库最长匹配强行切词。

## 英文规则

当前阶段英文按完整单词进入 Rime：

```text
AI        -> ai
API       -> api
Windows   -> windows
model     -> model
```

词和词之间如果有小停顿：

```text
AI model -> ai'model
```

如果连续读且无停顿，也可以进入：

```text
aimodel
```

但更推荐 ASR 输出完整英文单词，并按停顿决定是否插入 `'`。

## 停顿阈值

初始建议：

```text
中文 small=220ms sentence=650ms
英文 small=250ms sentence=700ms
混合 small=240ms sentence=680ms
```

当前实验脚本：

```text
scripts/pause_boundary_segmenter.py
```

输入格式：

```text
token start_ms end_ms
```

示例：

```text
jin1 0 120
tian1 130 240
ce4 520 620
shi4 630 740
AI 1020 1160
model 1420 1680
```

输出：

```text
jin1tian1'ce4shi4'ai'model
```

## 当前验证

命令：

```powershell
py -3.12 E:\translater_experiments\phonetic_ime\scripts\pause_boundary_segmenter.py E:\translater_experiments\phonetic_ime\data\pause_samples_mixed.txt --profile mixed
```

输出：

```text
jin1tian1'ce4shi4'ai'model
```

送入 Rime：

```text
今天测试AImodel
```

## 2026-06-16 实验结果

混合英文样例：

```text
TOTAL=4
OK=4
```

示例：

```text
jin1tian1'ce4shi4'ai'model -> 今天测试AImodel
windows'ben3di4'bu4shu3'bi3jiao4wen3ding4 -> Windows本地部署比较稳定
ai'model'shi4he2'ke4tang2'yan3shi4 -> AImodel适合课堂演示
```

中文样例：

```text
TOTAL=15
OK=13
```

剩余错例主要来自测试构造的 `'` 边界和真实语音节奏不一致。例如：

```text
jiang3'ke4 -> 讲克
```

如果真实语音中“讲课”是连读，则应该输入：

```text
jiang3ke4
```

Rime 才会按“讲课”路径竞争。因此后续必须以 ASR 时间戳/停顿生成边界，不能用文本分词评测代替真实停顿。

## 下一步

1. 从 ASR 输出层导出真实发音单元和时间戳。
2. 用 `pause_boundary_segmenter.py` 生成 Rime 输入码。
3. 用 `rime_server.exe` 常驻解码。
4. 统计真实句子的 top1 命中率。
