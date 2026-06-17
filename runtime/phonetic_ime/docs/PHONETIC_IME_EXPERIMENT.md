# 旺财发音单元统一输入法实验

创建时间：2026-06-16

## 目标

在不改动旺财主线程序的前提下，验证“ASR 输出发音单元，输入法引擎负责选字/纠错/联想”的可行性。

第一阶段只验证输入法解码链路：

```text
人工构造发音单元 -> Rime/librime -> 中英混合文字
```

暂时不接麦克风、不接现有 ASR、不替换当前查表机制。

## 核心假设

用户已验证当前 ASR 模型可以在输出汉字前截获发音单元，因此本实验不先攻 ASR 输出层，而是先验证输入法引擎是否能吃下混合发音码流。

## 实验目录

```text
E:\translater_experiments\phonetic_ime
```

目录结构：

```text
data       测试语料和词库样例
docs       说明文档
downloads 需要用户下载的外部包
runtime    解压后的 Rime/librime 运行时
schemas    Rime schema 和词典
scripts    测试脚本
```

## 第一阶段验证项

1. Rime/librime 能否在 Windows 上被命令行或 Python 调用。
2. 自定义 schema 能否接受空格分隔的拼音/英文码。
3. 中英文混合词库能否在同一路径中输出候选。
4. 热词权重能否压过普通词。
5. 长句输入时延迟是否足够低。

## 第一阶段不做的事

- 不改旺财主程序。
- 不接真实麦克风。
- 不替换当前 ASR 查表规则。
- 不做完整 N-Gram 训练。
- 不做英文词性消歧。

## 推荐下载

优先下载 librime 核心库：

```text
https://github.com/rime/librime/releases
```

查找最新 release 中的 Windows x64 包，例如：

```text
14-Windows-clang-x64.7z
```

备用下载小狼毫 Windows 安装包：

```text
https://github.com/rime/weasel/releases
```

当前搜索到的最新版小狼毫安装包名：

```text
weasel-0.17.4.0-installer.exe
```

如果 GitHub 下载慢，可以使用国内镜像搜索对应 release 资源。

## 下载后放置位置

把下载的压缩包或安装包放到：

```text
E:\translater_experiments\phonetic_ime\downloads
```

建议文件名保持原样，不要改名，便于后续脚本自动识别。

## 初始测试词库设想

中文：

```text
ni hao        你好
jin tian      今天
ce shi        测试
mo xing       模型
fan yi        翻译
wang cai      旺财
```

英文/术语：

```text
ai            AI
api           API
windows       Windows
transformer   Transformer
llama         llama
rime          Rime
```

混合目标：

```text
jin tian ce shi AI model
今天测试 AI model

wang cai fan yi transformer mo xing
旺财翻译 Transformer 模型
```

## 成功标准

第一阶段成功标准：

- 能从命令行或脚本稳定调用 Rime/librime。
- 能部署自定义 schema。
- 能输入拼音/英文码，输出中英混合候选。
- 能通过词库权重让领域词优先。
- 单句解码延迟达到毫秒级或低几十毫秒级。

只有第一阶段成功，才进入第二阶段：把现有 ASR 截获的发音单元接进来。

## 风险

1. librime Windows 包可能只有库文件，没有方便的命令行解码工具。
2. Python 直接绑定 librime 在 Windows 上可能不成熟，需要用 ctypes 或 C++ 小工具。
3. Rime schema 对英文音素串的支持需要自定义词典格式验证。
4. Rime 是输入法引擎，不是 ASR lattice 解码器，处理“不确定发音候选”能力有限。

## 当前建议

先下载 librime Windows x64 包。如果里面有 `rime_api_console.exe` 或类似工具，直接做命令行 PoC；如果只有 `rime.dll`，则写一个最小 C++/ctypes 调用器。
