时空镜跨平台客户端测试版。客户端不携带GAN权重，通过可配置服务连接同一套真实后端；仪电仅是可选开发环境，不是运行依赖。

下载对应文件并解压：
- Windows x64：`face-age-client-windows-x64.zip` → `face-age-client.exe`。
- Linux x64：`face-age-client-linux-x64.tar.gz` → `./face-age-client`（CI基于Ubuntu22.04）。
- macOS Apple Silicon：`face-age-client-macos-arm64.zip` → `FaceAgeClient.app`。
- macOS Intel：`face-age-client-macos-x64.zip` → `FaceAgeClient.app`。
- Android：`face-age-client-android-test.apk`，最低API25，实际需较新Android System WebView/WebGL/WASM。

电脑端双击弹出连接窗口，填写自有HTTPS根地址和令牌，或选择SSH填写自己的Host别名；当前仪电旧开发服务可选 `ssh`、Host `yicloud`、远端65512，并手动勾选“兼容旧开发服务”。GPU服务需预先运行，客户端不申请GPU或启动训练。关闭连接状态窗口结束本机客户端。

Android填写可信HTTPS生成服务地址和令牌，复用拍摄、九宫格、上传和PNG保存界面；不能直接连接未升级的旧HTTP网关。普通手机与RK3288仍需实际摄像头、WebView及文件保存验收；本包未实现RK3288专用Camera2驱动和离线轻量估龄。

远程协议 `/api/v1` 支持健康、能力发现、选脸对齐、单目标生成与会话删除。服务端设置 `FACE_AGE_API_TOKEN` 后，新旧API均需Bearer鉴权。客户端令牌不写入JSON或网页，不内置生产服务器和平台账号。

每个产物随附SHA256与实际构建提交。桌面包已在对应OS进行原生构建、CLI和打包后静态页面/鉴权代理检查；这些检查使用明确的HTTP测试服务，不是本次GPU推理或模型质量验收。Android APK经过编译和打包，桥接JS另有浏览器协议测试，未宣称真机验收。当前模型沿用2026-12-02交付的e4e目标年龄预览，没有改善或重新训练模型。

所有包均供内部测试：Windows未进行发行代码签名、macOS未进行开发者签名/公证（构建工具可能附加本地签名）、Android为Debug测试签名。

部署及使用：[跨平台客户端与可替换服务说明](https://github.com/prummn/face-age-transformation-course-project/blob/dev/mobei-gan-portable-20261116/integration/跨平台打包与客户端部署方案.md)

接口：[远程生成API v1](https://github.com/prummn/face-age-transformation-course-project/blob/dev/mobei-gan-portable-20261116/integration/远程生成API_v1.md)

模型权重仍单独位于[2026-12-02模型交付Release](https://github.com/prummn/face-age-transformation-course-project/releases/tag/face-age-delivery-2026-12-02)。
