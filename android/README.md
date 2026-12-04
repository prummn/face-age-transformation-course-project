# Android时空镜客户端

可直接从[客户端测试版Release](https://github.com/prummn/face-age-transformation-course-project/releases/tag/face-age-client-preview-2026-12-04)下载 `face-age-client-android-test.apk`；以下为源码构建方式。

直接用Android Studio打开本目录，或在JDK17+、Android SDK35/build-tools35.0.0环境运行：

```sh
./gradlew --no-daemon --max-workers=2 assembleDebug
```

Gradle自动调用Python3，从Git跟踪的前端白名单拷贝约30MiB页面/MediaPipe资源；不拷贝本地研究目录或模型。Windows需设置环境变量 `PYTHON=python` 并运行 `gradlew.bat`。

输出 `app/build/outputs/apk/debug/app-debug.apk` 为测试签名APK。安装后填写**可信HTTPS服务根地址**与令牌；地址持久保存，令牌仅内存保存。服务需实现[API v1](../integration/远程生成API_v1.md)，不能直接连接尚未升级的旧仪电网关。

最低Android7.1/API25，不含平台相关原生库；实际界面需要较新Android System WebView、摄像头、WebGL/WASM。Android版本号达到25不代表旧系统WebView能运行MediaPipe。尚无RK3288实机验证；不包含本地轻量估龄、Camera2专用驱动或离线生成。当前是复用网页的远程客户端，设备离线时只能提示连接问题。

验收顺序：连接与鉴权 → 摄像头权限 → 手动/自动拍照 → 八目标九宫格 → 原始/保色切换 → 系统保存PNG → 清除 → 断网和重连 → 切换前后台。先在现代Android手机验收，再上目标镜子。

完整架构、桌面端与服务器部署见[跨平台方案](../integration/跨平台打包与客户端部署方案.md)。
