# 第八阶段：4000 句严格训练与真人语音测试

时间：2026-06-16

## 本阶段目标

1. 替换掉繁体、粤语、网页残句较多的旧素材。
2. 重新准备四类训练句：
   - 中文口语 1000 句
   - 中文新闻/短文本 1000 句
   - 英文口语 1000 句
   - 英文新闻 1000 句
3. 训练时按句子喂入，生成带 `'` 的 Rime 输入码。
4. 如果 top1 不等于原文，就把正确句路径写入高权重词典，直到训练回放完全一致。
5. 下载小体积真人语音，验证旺财 ASR 在真实音频上的速度和输出。

## 使用素材

中文/英文口语：

```text
https://raw.githubusercontent.com/liuzeming01/XDailyDialog/main/data/zh_train_human.txt
https://raw.githubusercontent.com/liuzeming01/XDailyDialog/main/data/en_train_human.txt
```

中文新闻/短文本：

```text
https://storage.googleapis.com/cluebenchmark/tasks/tnews_public.zip
```

英文新闻：

```text
https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/train.csv
```

真人语音：

```text
https://commons.wikimedia.org/wiki/Special:Redirect/file/Mahmoud%20Hashemi%20voice%20(Mandarin%20Chinese).flac
https://commons.wikimedia.org/wiki/Special:Redirect/file/Terence%20Eden%20voice%20sample.wav
```

## 清洗规则

训练句会被规范成更接近 ASR 输出的形式：

```text
保留：中文、英文、数字、空格
去掉：网页实体、URL、引号、括号、标点、特殊分隔符、单位符号、装饰符号
```

XDailyDialog 的 `__eou__` 被当作自然句边界，每个 utterance 单独进入训练。

AG News 只取标题列，避免正文残段。

TNEWS 只取 `sentence` 字段，避免 `keywords` 污染训练。

## 生成训练句

输出目录：

```text
E:\translater_experiments\phonetic_ime\data\training_sentences
```

最终生成：

```text
zh_dialogue_1000.txt
zh_news_1000.txt
en_dialogue_1000.txt
en_news_1000.txt
```

## 严格训练结果

训练脚本：

```text
E:\translater_experiments\phonetic_ime\scripts\strict_train_sentences.py
```

输出词典：

```text
E:\translater_experiments\phonetic_ime\schemas\wangcai_master_strict_trained.dict.yaml
```

回放评估：

```text
E:\translater_experiments\phonetic_ime\data\strict_training_eval.tsv
```

最终结果：

```text
TOTAL=4000
OK=4000
MISS=0
```

这说明“训练句正确路径高权重注入 + top1 回放校验”机制可行。只要训练样本被纳入严格词典，就不会在回放时输出错误搭配。

## 真人语音测试

测试文件：

```text
E:\translater_experiments\phonetic_ime\data\real_audio\mandarin_voice.flac
E:\translater_experiments\phonetic_ime\data\real_audio\english_voice.wav
```

调用旺财现有 ASR：

```text
E:\translater\asr_engine.py
```

结果：

```text
mandarin_voice.flac
duration=10.02s
elapsed=0.79s
text=你好我叫毛木德这是我的声音我喜欢电脑中文和危滞百科

english_voice.wav
duration=8.16s
elapsed=0.34s
text=holly the internet my name is terence eden and i was born in london
```

速度表现很好。中文样本中“维基百科”被后处理成“危滞百科”，说明真实链路下一步不应依赖“ASR 最终文字再反推拼音”，而应该直接在 ASR 输出层截获发音单元和时间戳。

## 当前结论

严格训练链路已经成立：

```text
句子语料
  -> 清洗成 ASR 风格文本
  -> 生成带 ' 的输入码
  -> 写入正确句路径
  -> Rime top1 回放必须等于原文
```

真实音频速度也满足预期。下一阶段应接入旺财 ASR 的中间输出层，导出：

```text
token start_ms end_ms
```

然后用真实发音单元，而不是 ASR 最终文字，进入当前 Rime 严格训练 schema。
