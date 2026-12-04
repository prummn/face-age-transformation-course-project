# 个人登录入口与GPU代理

当前入口：`https://api.prummn.site/`。所有平台统一下载：[时空镜客户端下载](https://api.prummn.site/downloads/)。

普通使用者首次输入个人激活码，之后由系统浏览器的Secure/HttpOnly/SameSite会话自动续期。新桌面包双击打开此地址，Android WebView也直接加载此受信源。用户不需要SSH、Python或平台账号。

## 已部署位置

- 腾讯云：`82.156.15.24`，Ubuntu22.04，云服务 `/opt/face-age-cloud/code/cloud`，白名单前端 `/opt/face-age-cloud/web`。
- 独立环境：`/opt/face-age-cloud/venv`。系统Python及已有MySQL、原站点未升级/替换。
- 账户数据库：`/var/lib/face-age-cloud/accounts.sqlite`，服务用户 `faceage-cloud`，目录0700/数据库0600。仅保存散列凭据、身份与额度，不保存照片和潜变量。
- 图像、任务载荷、结果和模型会话映射仅在网关内存；结果客户端接收后确认释放，未接收结果2分钟过期，其他任务15分钟，选脸会话空闲30分钟。清除会话阻止迟到结果发布。
- 云服务只绑定127.0.0.1:18780。Nginx新增 `api.prummn.site` 虚拟主机提供可信HTTPS，保留 `prummn.site` 原HTTP页面。代理关闭请求/响应磁盘缓冲，API不缓存、静态MediaPipe文件可缓存。
- 仪电CPU代理位于原项目 `deployment/cloud-agent/`，配置与日志不进Git。常驻代理主动HTTPS拉任务，平台SDK凭据仅保留在仪电。GPU仍通过既有内网反向隧道18765提供真实api/v1。

## 管理员的操作

首次项目管理员激活码通过私有交付提供，不写仓库。登录后打开 `https://api.prummn.site/admin`，可给同学创建一次性激活码、设置每日请求额度和停用用户。一个邀请码绑定一次设备/浏览器登录；清除浏览器凭据或更换设备后需新的邀请。

服务端应急生成管理员邀请（管理员维护使用，不是终端用户操作）：

```sh
cd /opt/face-age-cloud/code
sudo -u faceage-cloud /opt/face-age-cloud/venv/bin/python -m cloud.server invite --admin --label 管理员 --quota 2000
```

首版采用短期访问会话（15分钟）与原子轮换刷新凭据（14天）。令牌仅在安全Cookie中传输，刷新凭据散列保存；用户、机器和管理员权限分开。网页登录优先采用浏览器自身的会话保护，不再要求客户端自行把刷新密钥写入跨平台JSON。机器密钥由服务端CLI生成后单独交付计算代理，不打进安装包。

## 服务启停与日志

腾讯云：

```sh
sudo systemctl status face-age-cloud
sudo systemctl restart face-age-cloud
sudo journalctl -u face-age-cloud -f
sudo systemctl stop face-age-cloud
```

Nginx配置 `/etc/nginx/sites-available/face-age-api.conf`。修改先 `sudo nginx -t`，再reload；不要停止原网站。TLS证书 `/etc/letsencrypt/live/face-age-api/`，续期由专用timer管理。

仪电工作区代理一次性管理员启动：

```sh
bash integration/cloud/run_agent.sh >> deployment/cloud-agent/agent.log 2>&1 &
```

监督进程/代理各有独占锁防止重复运行。停止记录的监督进程会让代理释放**自身记录且仍匹配的**本项目GPU任务；不操作他人的服务或训练。可通过 `/proc/<PID>/cmdline` 核对后，对 `deployment/cloud-agent/supervisor.pid` 记录的PID发送TERM。异常退出时还有平台单任务1小时上限兜底。

## 自动算力与限制

- 健康检查、激活登录、打开网页不唤醒GPU。确认人脸发起实际处理才入队。
- 代理复用当前目标年龄配方，最多1张GPU。平台排队与模型准备上限约11分钟、单任务上限1小时，空闲5分钟释放自己创建的任务；默认每日代理租约预算2小时（包含等待/准备，保守计时）。
- 默认个人每日200次处理请求，一组8年龄通常9次；管理员可调整。云队列最多8个活动任务、每用户最多2个，照片内存预算256MiB。
- GPU容器 `Internet=False` 保持原样，联网工作区承担转发；工作区停止、额度耗尽或平台无卡时会显示不可用/等待。
- 云服务重启丢失内存中的任务/图片，会使旧处理失效；代理收到新的服务epoch会清理已知后端会话。刷新登录可恢复账户，原照片需重新处理。
- 当前模型仍是e4e/StyleGAN2目标年龄研究预览，5/10岁、高龄和实拍身份保持的既有质量限制未解决。

## 验证

```sh
PYTHONPATH=integration FACE_AGE_SKIP_INIT=1 python -m unittest discover -s integration/tests -p test_cloud_gateway.py -v
```

协议测试使用明确的测试计算节点，仅证明权限与生命周期，不证明真实生成。实际云端生成记录单独交付。Windows/macOS/Linux摄像头与Android真机/RK3288尚须设备验收，发行签名尚未完成。

## 本次实际验收状态（2026-12-04）

云端激活、自动登录、管理员邀请、普通账户权限、跨站保护、模型未就绪状态已用真实HTTPS/浏览器验证；79项自动测试通过。异步八年龄/PNG/保色原始切换/清除另以明确协议测试数据检查，结果单独记录，不称为真实生成。

真实请求已从腾讯云队列触发仪电单卡任务 `j-1796356499-740342`，但平台返回 `insufficient group quota: memory : 1973109.0Gi/755625.0Gi`，始终Inqueue，未分配GPU、未产生真实生成结果。本次排队任务已停止；代理保持在线，5分钟退避后允许用户再次尝试，遇到相同配额错误会立即释放自己的请求。恢复配额后仍需补真实1024生成与冷启动耗时验收。

## 处理进度与客户端更新

云端已加入黑白处理进度卡，区分请求接收、GPU申请/排队、模型预热、对齐与各年龄生成；失败原因/处理记录保留，支持检查资源、显式重试和取消。后台给不出预计时长时不会虚构进度。详见[进度与失败反馈验收](../quality/20261204_云端处理进度与失败反馈.md)。

云端页面调整通常只需刷新，不需要重新下载ZIP或更换邀请码。邀请码/权限属于服务器账户，登录在浏览器安全Cookie中，安装包升级不会修改它们；更换设备或清除浏览器数据仍遵循原有登录规则。

## 手动选择计算平台（2026-12-04）

默认**仪电（免费，可能排队）**。管理员可在时空镜“服务状态”的平台选择区，或 `/admin` → “计算平台”，选择仪电／算家云并点击应用。普通账户只读查看。选择保存在账户数据库，重启不丢失；不自动回退到付费平台，不自动租用算家云GPU。

选择只影响**新照片会话**；同一次照片的后续八年龄、清除、取消始终回到原平台/节点。要用另一平台重新处理当前照片，取消或清除后重新拍摄/上传。切换不会结束其他人的已有任务。

仪电临时配额提示作为排队状态继续等待同一个申请，不再一见配额提示就撤销；仍有排队超时、每日预算和单任务1小时上限。不要重复点击制造新的申请。算家云代理只连接管理员已开卡并启动的本地模型，不调用租卡接口；模型停用会显示未就绪。关闭模型进程或切回仪电不会关闭算家云实例，计费停止须在平台控制台关机。

服务端以机器凭据绑定平台（数据库workers.provider），客户端不能伪造worker所属平台。`/api/cloud/providers`只返回公开状态，`POST /api/cloud/admin/provider`只允许管理员。旧机器凭据自动迁移为仪电，现有用户/邀请码/刷新凭据不变。

算家云代理与模型目录见[备用主机说明](../hosts/suanjia/README.md)。代理使用独立机器凭据及本地后端令牌，均只保存在该主机私有配置，不随APK或仓库分发。

本轮实际验证：管理员通过 HTTPS 选择算家云后，公开 FFHQ64376 测试照的准备和 60 岁目标生成由 RTX 3090 完成，原始输出为 1024×1024 PNG；切回仪电后，已建立的照片会话仍留在算家云，删除后返回成功。验证记录见[平台切换真实验收](../quality/evidence/cloud-provider-live-20261204.json)。


## 算家云关机后的恢复

选中算家云后，用户在平台控制台开机即可，腾讯云 `face-age-suanjia-recover.timer` 会定时恢复后台模型／代理，通常等待一个约60秒的检查周期再加连接／加载时间。管理中继丢失时也可经平台 SSH 菜单恢复，不依赖算家云容器内自启。管理员应急仍可在实例终端执行 `bash /root/start_face_age.sh start`，用 `status` 检查；仅运行 `start_access.sh` 不足以连接生成服务。完整路径、私有凭据管理、限制、日志与验收见[算家云主机说明](../hosts/suanjia/README.md#腾讯云自动恢复)。恢复器不自动开机、租卡或关机，不改变网页入口和激活码。
