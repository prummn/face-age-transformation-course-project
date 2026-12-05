# 时空镜答辩汇报

黑白与银灰色的 HTML 演示，共 15 页。使用柔和渐变、镜面雕塑、细线和轻微阴影组织内容，结尾使用石墨色背景。正文直接显示模型改进方法、实验结果和公网服务结构；不含折叠讲解提示。按模型研究约 5 分钟、服务工程约 2 分钟、开场与结尾约半分钟安排。

## 查看

服务器现有入口为 `http://127.0.0.1:18081/`，由 `tmux` 会话 `teacher-defense` 提供。电脑保持 SSH 转发后访问 <http://localhost:51881/>，更新页面用 `Ctrl+F5`。

如需重新启动，在仓库根目录执行：

```bash
python3 -m http.server 18081 --bind 127.0.0.1 --directory integration/teacher-defense-20261205
```

离线包 `时空镜答辩.zip` 包含网页和原生单图，解压后直接打开 `index.html`，不需要 Python 或 GPU。

## 操作

- 网页：`←` / `→` 翻页，`Home` / `End` 跳到首尾，`F` 全屏。
- 点击任意人脸，打开 1024×1024 原始 PNG。`←` / `→` 遍历本页照片，`↑` / `↓` 在相同列切换技术路线，`Esc` 返回当前页。
- 翻页按钮随鼠标移动出现，静止后隐藏。

## 内容与文件

| 页码 | 内容 |
|---|---|
| 1–3 | 项目目标、工作内容与 GAN 基础 |
| 4–6 | SAM 路线、重建与跨龄约束、数据和生成器训练 |
| 7–9 | GAN 模型比较、e4e 属性修正与目标年龄控制 |
| 10–12 | 年轻、年长女性、年长男性的逐图路线对比 |
| 13–15 | 公网服务架构、任务与权限、成果及后续方向 |

讲述从“按目标年龄生成自然且保留本人特征的人脸”开始：先说明 GAN 如何生成人脸，以及 StyleGAN2、SAM、e4e 的不同分工；再依次说明 SAM 为什么失真、重建和跨龄约束改善了什么、高清数据与生成器训练为什么未采用，进而引出更自然的 e4e。e4e 部分先处理新增眼镜，再解释从编辑强度转为目标年龄控制的方法，最后用三组同人年龄谱图检查成果与剩余问题。服务部分承接“让用户用上这套推理方案”，说明统一入口、可替换 GPU 代理和可查询进度的任务流程。

第三页按“GAN 原理与潜变量 / 三个模型的分工”排版，明确 e4e 是编码器、SAM 是年龄编辑方法，StyleGAN2 提供二者共用的生成器。各页将问题、具体改动和所得结论写进正文，过渡不依赖折叠讲解提示。

`assets/faces/` 是单张展示预览，`assets/native/` 保留逐字节一致的 1024 PNG。页面没有使用 PDF 截图或预先合成的年龄谱图。每张照片独立嵌入，预览等比缩小，大图和下载均读取原生 PNG。

原图、生成图、作者与许可逐项记录在 `image-sources.json`。照片来自已经核验的 FFHQ 研究样例，原照许可与 FFHQ 衍生条款分别保留。完整复现实验见：

- `integration/quality/20261116_重建与潜变量质量改进.md`
- `integration/quality/20261124_全量高清数据与RGB纹理训练.md`
- `integration/quality/20261127_SFE与AgeTransGAN真实模型对照.md`
- `integration/quality/20261128_e4e负12连续老化与年龄补偿.md`
- `integration/quality/20261130_e4e低秩控龄与SAM混合.md`
- `integration/e4e_target_live.py`

本页控龄表分别列出前层、低秩和 SAM 混合方案，避免将混合方案的 5.495 误写为线上低秩方案的成绩。原始方案对照图已经包含逐照片重建，图中明确标为 SAM＋重建。

## 构建与验证

源码、预览和来源清单提交到 Git；完整原生 PNG 放在本地交付目录和离线包中。若保留了服务器原研究资产，可重新核验并恢复单图：

```bash
python3 integration/teacher-defense-20261205/build_assets.py
```

脚本读取 `deployment/teacher-brief-20261202/` 和已有模型对照结果，只核验与复制图片，不训练或运行推理。全新检出不自动下载研究原图，可使用完整离线包查看。

浏览器验收使用已有独立环境：

```bash
deployment/control-venv/bin/python integration/teacher-defense-20261205/verify_browser.py
```

检查 1600×900、1366×768、1920×1080 的全部页面边界、逐图原生尺寸、四方向浏览、原图下载 SHA256 和手机版。当前内容版验收记录与截图位于 `deployment/teacher-defense-narrative/`。

## 视觉素材

`visual-theme.css` 提供银灰渐变、细线、图片层次和封面排版；`presentation.css` 保留布局与响应式规则。所有人脸预览提前加载，减少翻页时等待图片的情况。

封面雕塑 `assets/mirror-cover.png` 与 GAN 原理图 `assets/gan-principle.png` 由 `gpt-image-2` 生成。按用户指定，使用 imagegen 技能自带 CLI 调用 `https://spacetimeai.cc/v1/images/generations`，质量为 high，分别请求 1024×1024 与 2304×768。实际尺寸与 SHA256 见 `design-assets.json`；完整提示词保存在 `image-prompts/`。网页读取相应 WebP，PNG 原稿保存在同一目录。

GAN 图核对了生成器、判别器、真实样本分支和训练反馈方向。两张生成素材仅用于概念说明和封面装饰，实验照片与模型结果仍使用原有真实单图。架构图保留可编辑 SVG，并统一了线条与银灰材质。

生成环境使用独立的 `deployment/imagegen-venv`，密钥只从现有环境变量读取，不写入源码、提示词、交付包或文档。
