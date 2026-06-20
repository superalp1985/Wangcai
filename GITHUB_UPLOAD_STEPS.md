# GitHub 更新步骤

仓库：

```text
https://github.com/superalp1985/Wangcai
```

本次策略：

- GitHub 只放源码、文档、安装说明。
- 正式版和 Lite 版安装包走百度网盘。
- 不把大压缩包提交进 Git。
- 不提交 `experiments/` 实验目录，除非以后明确要公开实验代码。

## 1. 检查当前状态

在 Git CMD 里执行：

```bat
cd /d E:\translater
git status --short
```

如果看到 `experiments/`，先不用管它。

## 2. 添加要提交的文件

```bat
cd /d E:\translater

git add -u
git add README.md
git add RELEASE_V4_NOTES.md
git add GITHUB_UPLOAD_STEPS.md
git add LICENSE
git add MODEL_LICENSES.md
git add THIRD_PARTY_NOTICES.md
git add OPEN_SOURCE_RELEASE.md
git add runtime/phonetic_ime/runtime/rime_shared/wangcai_master_tone_strict.schema.yaml
git add runtime/phonetic_ime/schemas/wangcai_master_tone_strict.schema.yaml
```

说明：

- `git add -u` 会添加已跟踪文件的修改。
- 后面几行会补充新增文档和新增 schema 文件。
- 不要执行 `git add .`，避免把实验目录或临时文件一起提交。

## 3. 再检查一次

```bat
git status --short
```

正常情况下，不应该看到大型安装包、压缩包、模型文件被 staged。

如果误加了某个文件，可以取消：

```bat
git restore --staged 文件名
```

## 4. 提交

```bat
git commit -m "Update Wangcai V4 release docs"
```

## 5. 推送 main

```bat
git push origin main
```

## 6. 创建 V4 tag

如果之前没有创建过 `v4.0.0`：

```bat
git tag -a v4.0.0 -m "Wangcai Translator V4"
git push origin v4.0.0
```

如果提示 tag 已存在，就跳过这一步。

## 7. 创建 GitHub Release

如果已经安装 GitHub CLI：

```bat
gh release create v4.0.0 ^
  --repo superalp1985/Wangcai ^
  --title "Wangcai Translator V4" ^
  --notes-file E:\translater\RELEASE_V4_NOTES.md ^
  --verify-tag
```

如果还没有安装 GitHub CLI：

```bat
winget install --id GitHub.cli
gh auth login
```

然后再执行上面的 `gh release create` 命令。

## 8. 如果不想用 gh

也可以手动创建 Release：

1. 打开 https://github.com/superalp1985/Wangcai
2. 进入 Releases
3. 点击 Draft a new release
4. Tag 选择 `v4.0.0`
5. 标题填写 `Wangcai Translator V4`
6. 内容复制 `RELEASE_V4_NOTES.md`
7. 不上传安装包
8. 发布

## 9. 百度网盘下载信息

README 和 Release Notes 已经写入：

```text
通过网盘分享的文件：Wangcai
链接：https://pan.baidu.com/s/1zN0DbLM8gInK1pwFdcC5eg?pwd=2gw6
提取码：2gw6
压缩包密码：123
```
