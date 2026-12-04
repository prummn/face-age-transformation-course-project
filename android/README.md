# Android时空镜客户端

直接下载 [Android 0.3.0 安装包](https://github.com/prummn/face-age-transformation-course-project/releases/download/face-age-android-0.3.0-20261204/face-age-client-android-0.3.0.apk)，或查看[对应Release](https://github.com/prummn/face-age-transformation-course-project/releases/tag/face-age-android-0.3.0-20261204)。带版本号的附件与同页 `face-age-client-android-test.apk` 内容相同；以下为源码构建方式。

如果打开后要求填写HTTP/HTTPS地址和服务令牌，请在系统“设置 → 应用 → 时空镜”核对版本。0.1.0是旧手动连接器，应安装上面的0.3.0；新版首次打开只要求个人激活码。旧发布页也有同名 `face-age-client-android-test.apk`，请按此处带版本号的链接下载。若签名冲突不能覆盖安装，再卸载旧版后安装；卸载会清除该应用的本机登录数据。

直接用Android Studio打开本目录，或在JDK17+、Android SDK35/build-tools35.0.0环境运行：

```sh
./gradlew --no-daemon --max-workers=2 assembleDebug
```

Gradle自动调用Python3，从Git跟踪的前端白名单拷贝约30MiB页面/MediaPipe资源；不拷贝本地研究目录或模型。Windows需设置环境变量 `PYTHON=python` 并运行 `gradlew.bat`。

输出 `app/build/outputs/apk/debug/app-debug.apk` 为测试签名APK。0.3.0安装后直接进入 `https://api.prummn.site/`，首次使用个人激活码，后续通过安全Cookie自动登录；无需填写服务器、令牌或SSH。加载云端最新目标年龄方案和处理进度，可在服务状态查看当前平台；管理员可在服务状态或 `/admin` 切换仪电／算家云。竖屏取景使用居中铺满，检测和上传保留原始像素，不截低清预览用于推理。旧版手动连接器仅留作开发代码，不是本版默认入口。

最低Android7.1/API25，不含平台相关原生库；实际界面需要较新Android System WebView、摄像头、WebGL/WASM。Android版本号达到25不代表旧系统WebView能运行MediaPipe。尚无RK3288实机验证；不包含本地轻量估龄、Camera2专用驱动或离线生成。当前是复用网页的远程客户端，设备离线时只能提示连接问题。

验收顺序：连接与鉴权 → 摄像头权限 → 手动/自动拍照 → 八目标九宫格 → 原始/保色切换 → 系统保存PNG → 清除 → 断网和重连 → 切换前后台。先在现代Android手机验收，再上目标镜子。

完整架构、桌面端与服务器部署见[跨平台方案](../integration/跨平台打包与客户端部署方案.md)。

0.3.0使用固定的私有测试签名供后续覆盖更新；之前GitHub临时构建的0.1/0.2签名可能不同。遇到“签名冲突／无法安装”需先卸载旧版再安装，WebView登录数据可能清除；管理员身份与邀请码额度保留在服务端，重新激活按设备登录规则处理。本版仍是测试签名，未作正式发行或Android真机摄像头验收。
