# Wangcai Translator V5 / 旺财翻译 V5

V5 是旺财翻译的本地离线升级版本，继续保留正式版和 Lite 版。

## 更新重点

- 正式版翻译模型升级为 `Hy-MT3-1.8B-Q8_0`
- Lite 版翻译模型升级为 `Hy-MT3-1.8B-Q4_K_M`
- 新增 DPDFNet2 AI 神经网络降噪，默认开启
- AI 降噪默认强度 10%，支持滑杆、恢复默认和参数持久化
- 音频面板新增 AI 降噪开关，自动调参移动到噪音级别下方
- 关闭 AI 降噪后，原有噪音门限、增益和频谱过滤继续工作
- 手动输入支持 `Shift+Enter` 发送，普通 `Enter` 继续换行
- `Hy-MT3-7B` 不进入实时主链路，避免翻译延迟和内存压力
- 自动兼容 FDM 生成的同名子目录模型结构
- 快速双路 ASR 先返回可信中英文字，后台 ASR 再校正同一条记录
- 翻译、离线 ASR、AI 降噪和中英流式 ASR 全部启动预加载
- 新增 900ms 音频重叠与边界文本去重，减少掉字和重复
- 新增自适应中英实时切分：正常目标约 3-4.6 秒
- 修复识别骨架样式残留导致真实文字变浅灰色
- 右侧说明区域支持滚动，小窗口不再裁切文字

## V5 实测数据

| 项目 | 正式版 | Lite 版 |
|---|---:|---:|
| 中文快速识别 | 0.66s | 0.66s |
| 英文快速识别 | 0.20s | 0.20s |
| 中→英首 token | 0.45s | 0.32s |
| 英→中首 token | 0.46s | 0.33s |
| 中→英完整译文 | 1.31s | 1.07s |
| 英→中完整译文 | 0.86s | 0.68s |
| DPDFNet2 RTF | 0.113 | 0.117 |

正式版和 Lite 版均完成 23 项自动化测试，真实 ASR、降噪、翻译和小窗口界面测试全部通过。

完整报告见：

```text
docs/V5_COMPARISON_REPORT.md
```

如自适应切分在真实麦克风环境中效果不佳，可在启动前设置：

```text
WANGCAI_SEGMENTATION_MODE=legacy
```

即可回退到原来的固定中文边界和 12 秒长度保护。

## 模型下载

正式版：

```text
https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF/resolve/main/Hy-MT3-1.8B-Q8_0.gguf?download=true
```

保存到：

```text
E:\translater\models\hy-mt3-1.8b\Hy-MT3-1.8B-Q8_0.gguf
```

Lite 版：

```text
https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF/resolve/main/Hy-MT3-1.8B-Q4_K_M.gguf?download=true
```

保存到：

```text
E:\translater_lite\models\hy-mt3-1.8b\Hy-MT3-1.8B-Q4_K_M.gguf
```

## AI 降噪

本版本内置 `models/speech-enhancement/dpdfnet2.onnx`，随应用分发，不需要单独下载。

项目仍采用 source-available, non-commercial 授权。第三方模型和运行时遵守各自许可证。

## 致谢

特别感谢微信好友 **Karl | 焦岩丨NanShang** 的测试和改进意见，非常专业且有建设性。
