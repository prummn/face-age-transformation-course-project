# 算家云备用推理主机

此目录记录算家云备用实例的当前e4e/StyleGAN2推理环境；已完成无卡准备和单张RTX3090的真实API验收。不调用租卡接口，不训练，不自动替换线上仪电服务。

## 目录和版本

- 源码：`/root/sj-tmp/face-age-transformation-course-project`，研究分支 `dev/mobei-gan-portable-20261116`；实际准备提交见交付证据。
- 独立环境：`/root/sj-tmp/face-age-env`，项目 `.venv-age` 为指向该环境的软链接。
- 权重/运行时：项目 `deployment/` 下，沿用固定Release `face-age-delivery-2026-12-02` 的 `live` 配置（runtime、weights、base、evidence）。不恢复历史训练全集和27GiB全归档。
- 准备日志、版本清单和私有启动配置：`/root/sj-tmp/face-age-bootstrap`。`server.env` 仅本机root可读，不提交Git。
- 系统盘30GB，持久数据盘50GB。无卡实例实际cgroup为0.5核/1GB内存；`free -h`显示宿主机总内存，不能据此认为实例有1TB可用。

环境使用Python3.12、torch2.6.0/torchvision0.21.0的CUDA12.4依赖组合和现有演示依赖；原镜像conda base中的Python3.13/torch2.8不升级不卸载。依赖安装镜像不改变要求的版本。大文件传输使用镜像时，仍必须核验官方清单中的每个分片、完整模型、归档成员的大小和SHA256。

## 已完成的无卡验收（2026-12-04）

[验证记录](../../quality/evidence/suanjia-staging-20261204.json)保存实际版本与结果：约2.20GiB的live配置已恢复，24个Release资产及完整文件／归档成员通过大小和SHA256核验，47项运行时／目标年龄资源校验通过；`pip check`通过。真实后端、生成器、编码器、StyleSpace及FairFace模块均成功导入，检查峰值RSS约597MiB，无OOM。没有加载完整模型张量，也没有执行真实模型推理。

`check`通过；`start`在无卡状态明确拒绝，`status`报告未运行，`stop`不影响其他进程。8765／65512没有开启。本次未租卡、未训练、未接入线上队列；开卡后的真实验收仍须完成。GPU驱动在无卡容器中观察为535.247.01，实际挂卡后的兼容性以CUDA初始化和参考图校验为准，不更换共享驱动。

需要复查时，在算家云项目目录执行：

```sh
.venv-age/bin/python integration/restore_current_demo.py --profile live --verify-only
.venv-age/bin/python -m pip check
# 此脚本专用于无卡准备验收，不加载模型，不代表推理ready
.venv-age/bin/python integration/hosts/suanjia/verify_prepared.py
```

日志中的 `environment-ready.json`、`weights-ready.json`、`verification.json`分别记录依赖、完整权重核验和模块导入结果；`check.log`及`start-preflight.log`记录无卡启停验证。下载断点与已校验资产保留在项目`deployment/release-cache/`，无需重复下载。

## 已完成的单卡真实验收（2026-12-04）

用户在控制台开卡后，实例可见一张空闲RTX3090（24GiB显存），cgroup内存120GiB，驱动535.247.01。沿用原独立环境和权重，未重装驱动或Torch。实测模型已加载、预热，后端及同源网页网关均`ready=true`；基础引擎预热约70.9秒，目标年龄校验再约0.5秒。CPU参考图与当前CUDA输出的最大像素差为1，通过原有容差校验。

使用项目公开测试照FFHQ64376（KRWonders／CC BY2.0）完成真实选脸、YuNet检测、256对齐和参考估龄（25岁，仅为模型估计）。生成5／10／20／30／40／50／60／75及额外37岁，九组原始／保色均为可解码1024PNG，原始输出哈希互异。准备耗时0.775秒，生成完整本地请求约1.02–1.43秒，中位数1.07秒；后端记录的模型段0.082–0.298秒，中位数0.086秒，不含准备、编码、网络和排队。请求后`nvidia-smi`显存3506MiB，不能当作峰值显存。

保色关闭时与原始输出一致；此照片40岁结果色差已小，开启保色也按保护规则跳过，不能将相同哈希视为未提供原始输出。删除后的请求返回410，三个在途生成均返回410；非法参数返回422。后端不带令牌返回401，携带令牌ready正常。网页和镜子JS均HTTP200；本轮未做浏览器拍照、九宫格点击和下载交互自动化。

[完整记录](../../quality/evidence/suanjia-gpu-20261204.json) · [少量代表输出](../../quality/evidence/suanjia-gpu-20261204.jpg)。原生PNG及API报告位于算家云项目`deployment/suanjia-validation/`；本轮日志位于`deployment/local-runs/20261204-151236/`。该已知测试照用于部署验收，不代表年龄准确性或泛化质量提升。

服务已启动并保持运行，仅监听回环地址；尚未将算家云注册到腾讯云生成队列，网站不会自动切换到它。当前开发工作区可通过`ssh face-age-suanjia`管理；实例重启后先恢复下节的管理中继，再运行启停命令。平台开关机及计费仍由平台控制台管理，停止模型进程不会停止GPU计费。

## 管理连接

平台提供的2020端口先经过服务器菜单，认证方法只有password，不能直接把平台入口改成公钥免密。当前采用独立管理链路：

```
当前开发工作区 → 腾讯云SSH跳板 → 腾讯云127.0.0.1:22240 → 算家云127.0.0.1:22122
```

当前工作区的SSH别名为 `face-age-suanjia`；该别名和独立管理私钥位于工作区 `/root/.ssh/`，不在仓库/安装包。算家云用自己的机器密钥主动连接腾讯云受限账户，只允许建立此指定回环转发、不能交互登录。22122和22240都不监听公网；平台原密码登录不改动。

```sh
# 仅适用于已经配置别名和独立密钥的开发工作区
ssh face-age-suanjia
```

这不代表其他人的笔记本已自动拥有管理权限；需要时添加各自的公钥，不复制或公开现有私钥。终端用户仍使用腾讯云HTTPS入口，不需要这些管理连接。

实例重启后若后台进程被平台清除，可在平台终端运行：

```sh
bash /root/sj-tmp/face-age-transformation-course-project/integration/hosts/suanjia/start_access.sh
```

系统盘和数据盘均按平台说明停机保留，但实例释放/迁移/重置的保留规则须以平台控制台为准。后台监督进程不等于在容器重建后会自动复活；不修改原平台启动脚本。

## 开卡后的检查与启停

无卡状态只准备下载和环境，**1GB内存不足以加载完整模型**。后续在平台控制台手动选择最多一张获授权GPU，并提高实例内存；启动器最低检查8GiB，建议16GiB或以上。演示曾在H200观察约3.55GiB显存，这不是峰值或所有卡的保证；普通CUDA卡建议至少8GiB显存并实测。

```sh
# 检查文件、包版本和是否有已分配GPU；不会申请GPU
bash /root/start_face_age.sh check
# 有GPU且通过内存/占用预检后启动当前真实模型
bash /root/start_face_age.sh start
# 状态与日志
bash /root/start_face_age.sh status
tail -n 50 /root/sj-tmp/face-age-bootstrap/service.log
# 只停止该启动器记录且核对过的本项目进程
bash /root/start_face_age.sh stop
```

模型后端127.0.0.1:8765、网页网关127.0.0.1:65512；设置独立API令牌，不直接公开未鉴权服务。模型就绪以携带令牌的 `/api/v1/health` 为准，不能把进程存在当作ready。

开卡后的真实验收包括模型加载/预热、参考图配方重放、选脸对齐、八目标1024PNG（原始/保色）、非法输入和在途清除；本次RTX3090已通过这些API检查。后续更换实例或GPU时须再次确认，不能只凭历史记录认为ready。

本次未启动云队列消费代理。GPU真实验收已通过，后续可将其接入腾讯云为可选计算来源；接入时用户域名与邀请码无需改动。
