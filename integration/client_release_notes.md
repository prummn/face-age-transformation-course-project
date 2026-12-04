时空镜云端登录测试版。入口、鉴权、队列和客户端已部署。解压/安装后直接打开固定入口 **https://api.prummn.site/**，首次输入管理员私下发放的个人激活码；后续自动登录。普通用户无需填写服务器、运行SSH、安装Python或申请GPU。

- Windows x64：`face-age-client-windows-x64.zip` → 双击 `face-age-client.exe`，进入系统浏览器。
- Linux x64：`face-age-client-linux-x64.tar.gz` → `./face-age-client`，进入系统浏览器。
- macOS Apple Silicon / Intel：下载对应 `macos-arm64` / `macos-x64` ZIP，解压打开 `FaceAgeClient.app`。
- Android：直接下载 [Android 0.3.0 APK](https://github.com/prummn/face-age-transformation-course-project/releases/download/face-age-android-0.3.0-20261204/face-age-client-android-0.3.0.apk)，加载同一HTTPS入口，使用应用内WebView；本版包含最新进度、平台状态和竖屏铺满取景。首次只需个人激活码。若要求填写地址／令牌，请在系统应用信息检查是否仍是0.1.0旧版，再安装此带版本号的APK。需较新的WebView/WebGL/WASM。

管理员登录后访问 `/admin`，可为同学创建一次性个人激活码、设置额度、停用账户。各设备邀请码仅首次兑换，长期会话通过安全HttpOnly Cookie管理；凭据和平台密钥不打进安装包。个人照片与任务有归属校验，不能读取或清除他人结果。

生成默认由免费仪电工作区CPU代理调度，最多一张GPU；管理员可在服务状态或 `/admin` 手动选择付费算家云。选择只影响新照片，同一照片不会跨平台；不会自动回退或自动租用付费GPU。平台排队、节点离线或额度不足会在应用中显示。登录和打开页面不申请GPU。

当前沿用2026-12-02模型交付的e4e目标年龄研究预览，没有新训练或模型效果改善。目标岁数参与编辑，不能保证外观准确达到目标；儿童、高龄和实拍仍有已记录的局限。

每包附SHA256和实际构建提交。桌面包分别原生构建并通过CLI/打包后资源及受限代理测试；Android经过编译打包。云端真实推理和权限验收另见仓库云端部署记录。尚无各设备摄像头及RK3288专用硬件验收、离线估龄或正式发行签名。Windows未发行签名，macOS未开发者公证，APK为Debug测试签名。

部署文档：https://github.com/prummn/face-age-transformation-course-project/blob/dev/mobei-gan-portable-20261116/integration/cloud/README.md

模型权重保留在：https://github.com/prummn/face-age-transformation-course-project/releases/tag/face-age-delivery-2026-12-02
