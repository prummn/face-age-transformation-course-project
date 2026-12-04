# Android 客户端开发

用户安装请前往 https://api.prummn.site/downloads/ ，Android 与桌面端统一发布。

本目录是只连接云端激活码登录的 WebView 客户端，不再包含旧地址／令牌连接设置。版本读取 `product/release.json`，Release 构建为不可调试包，签名沿用固定证书。摄像头与图片选择通过系统授权，PNG通过系统文件选择器保存。

JDK 17、Android SDK 35、build-tools 35.0.0 环境运行 `./gradlew assembleRelease`。私有签名文件通过 `FACE_AGE_DEBUG_KEYSTORE` 指定，禁止提交签名文件。正式流水线缺少持久证书即停止，避免临时签名导致无法覆盖更新。

最低API25，但实际需要较新Android System WebView、WebGL/WASM。尚未完成RK3288硬件适配。真机验收需覆盖摄像头、手动／自动拍照、九宫格、图片选择、PNG保存、清除和前后台切换。

完整发布流程见 [开发与发布](../product/开发与发布.md)。
