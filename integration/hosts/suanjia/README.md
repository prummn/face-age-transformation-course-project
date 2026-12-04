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

`check`通过；`start`在无卡状态明确拒绝，`status`报告未运行，`stop`不影响其他进程。当时8765／65512没有开启，未租卡、未训练、未接入线上队列。以下单卡与云队列验收发生在其后，当前状态以后文为准。GPU驱动在无卡容器中观察为535.247.01，实际挂卡后的兼容性以CUDA初始化和参考图校验为准，不更换共享驱动。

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

算家云已注册到腾讯云生成队列，管理员可在网页“服务状态”或 `/admin` 手动选择；不会自动切换到付费平台。模型仅监听回环地址，由本机代理主动向腾讯云发送结果。当前开发工作区可通过 `ssh face-age-suanjia` 管理；实例重启后在平台终端执行下节的统一启动命令。平台开关机及计费仍由平台控制台管理，停止模型进程不会停止GPU计费。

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

实例重启会清除后台进程。现已部署腾讯云自动恢复：网页选择算家云后，在平台控制台手动开机，腾讯云定时恢复管理中继、云端代理和模型。下面命令保留作管理员应急使用，日常无需执行：

```sh
bash /root/start_face_age.sh start
```

`start_access.sh` 只恢复管理中继，不能替代上述模型／代理启动。`start_face_age.sh` 现指向本目录 `stack_service.sh`，原启动文件备份于 bootstrap 目录。重复执行会复用已有进程，模型加载仍需等待；网页显示节点在线且模型就绪才可使用。

系统盘和数据盘均按平台说明停机保留，但实例释放/迁移/重置的保留规则须以平台控制台为准。后台监督进程不等于容器重建后会自动复活。当前实例没有可用的 systemd／cron，恢复由腾讯云常驻定时器发起，不依赖容器内开机启动项。不要将“实例运行中”当作“网站已连接”，仍以网页收到的真实模型健康与心跳为准。

## 开卡后的检查与启停

无卡状态只准备下载和环境，**1GB内存不足以加载完整模型**。后续在平台控制台手动选择最多一张获授权GPU，并提高实例内存；启动器最低检查8GiB，建议16GiB或以上。演示曾在H200观察约3.55GiB显存，这不是峰值或所有卡的保证；普通CUDA卡建议至少8GiB显存并实测。

```sh
# 检查文件、包版本和是否有已分配GPU；不会申请GPU
bash /root/start_face_age.sh check
# 有GPU且通过内存/占用预检后启动真实模型、云端代理及管理中继
bash /root/start_face_age.sh start
# 状态与日志
bash /root/start_face_age.sh status
tail -n 50 /root/sj-tmp/face-age-bootstrap/service.log
# 只停本项目模型和云端代理；保留管理中继，不停止平台实例计费
bash /root/start_face_age.sh stop
```

模型后端127.0.0.1:8765、网页网关127.0.0.1:65512；设置独立API令牌，不直接公开未鉴权服务。模型就绪以携带令牌的 `/api/v1/health` 为准。`status` 分别输出模型进程、代理监督进程、本地模型健康和腾讯云可达性；这些检查不能代替网页收到的持续心跳，不能把进程存在当作 ready。代理日志：项目 `deployment/cloud-agent/agent.log`；模型入口日志：bootstrap `service.log`，其内记录本轮完整后端日志位置。

开卡后的真实验收包括模型加载/预热、参考图配方重放、选脸对齐、八目标1024PNG（原始/保色）、非法输入和在途清除；本次RTX3090已通过这些API检查。后续更换实例或GPU时须再次确认，不能只凭历史记录认为ready。

## 重启恢复与域名解析故障（2026-12-04）

本轮重启后，模型、代理和中继全部消失；节点 DNS 对应用域名解析超时。这两个问题均会让网站显示节点未连接，与 GPU 是否已分配是不同状态。已恢复既有的一张 RTX3090，没有租卡、训练或更换模型。

节点私有 `bootstrap/cloud-address.json` 可配置已确认的应用域名与地址：

```json
{"hostname":"api.prummn.site","address":"82.156.15.24"}
```

统一启动器调用 `restore_cloud_address.py`，直连该地址并以原域名校验 TLS 证书及 `/healthz` 身份后，才备份并恢复 `/etc/hosts` 中**此应用域名**的映射。其他域名／别名与 DNS 服务器不更改。校验失败不写 hosts，仍启动模型与代理等待网络恢复。此节点备选映射不是公共 DNS 管理；腾讯云 IP 变更时管理员须更新配置和旧映射，不能长期依赖过期地址。

[重启后的真实 HTTPS 验收](../../quality/evidence/suanjia-recovery-20261204.json)：腾讯云观察到算家云在线且 ready；公开测试照完成准备与60岁生成，原始／保色均为1024 PNG；验收会话清除、临时账户撤销。第一次 PNG 请求及随后一次请求曾超时；之后同一照片转为质量95的 JPEG（303071字节）验收通过，不能据此宣称大图超时已解决。成功请求准备53.322秒、完整生成107.153秒，而模型段仅0.319秒；含本开发工作区到腾讯云的网络和轮询，不是手机实测或纯推理速度。当前网络传输仍明显偏慢，恢复连通不等于恢复速度。

网站入口、安装包与原激活码不变。刷新“服务状态”或重开 App；先前失败的照片需要重新提交。算家云开关机和付费仍在平台控制台管理。

## 腾讯云自动恢复

用户只需在网页选中算家云、在平台控制台给原实例开机。腾讯云 `face-age-suanjia-recover.timer` 每次执行结束后约60秒再检查，先通过私有中继只读核实：本地模型真实 ready、代理 PID 存活且最近45秒内的心跳收到腾讯云确认。均正常时不重启进程，不影响照片会话。

管理中继尚在但模型／代理未就绪时，使用专用 SSH 身份执行固定 `start`；中继丢失时，通过平台原 SSH 菜单选择已配置的确切实例，再执行同一启动命令。不会默认进入列表第一项。它没有调用开机、租卡、分配 GPU 或关机接口；未选中算家云时不联系／启动该节点。关机、预检拒绝、凭据失效和网络中断均记录实际状态并退避重试，不冒充 ready。

腾讯云部署位置：程序 `/opt/face-age-suanjia-recovery/tencent_recover.py`，配置／已固定主机公钥／专用密钥位于 `/etc/face-age-suanjia-recovery/`，状态 `/var/lib/face-age-suanjia-recovery/state.json`，日志 `journalctl -u face-age-suanjia-recover.service`。平台目前只有密码登录，恢复服务使用管理员此前授权的凭据，通过 systemd `LoadCredential` 读取 root 专用文件，密码不放进命令参数、日志、仓库或客户端。修改平台密码后管理员须更新该私有文件。

专用中继密钥在算家云 `authorized_keys` 中以 `restrict,command=...` 强制限制为 `probe|start`，不能执行任意 shell 或转发；保留原管理身份。腾讯云网页服务不获得该 SSH 密钥或密码，恢复器是独立系统服务；读取账户库中的平台选择使用只读连接。

```sh
# 以下仅用于腾讯云管理员维护，终端用户无需执行
systemctl status face-age-suanjia-recover.timer
cat /var/lib/face-age-suanjia-recovery/state.json
journalctl -u face-age-suanjia-recover.service -n 20
# 暂停自动恢复，不会停止模型或关闭付费实例
systemctl disable --now face-age-suanjia-recover.timer
```

恢复不是固定时长保证：通常等待一次检查周期，再加平台 SSH 连接和模型加载；平台 SSH 不通、实例编号改变或没有分配 GPU 时仍可能失败。无需重新安装客户端或更换激活码。


[自动恢复验收](../../quality/evidence/suanjia-auto-recovery-20261204.json)：专用密钥真实探测通过、任意命令被拒绝；主动停止本项目管理中继后，腾讯云经平台菜单确认执行恢复，后续检查重新得到模型及云端心跳 ready。模型和代理在故障注入期间保持运行，未做真实实例关机重开，也未把这一检查称作新的模型生成；前述真实1024生成记录仍单独保留。菜单要求编号与 Enter 分开发送，恢复器已按实际终端行为适配。17项相关自动检查通过。
