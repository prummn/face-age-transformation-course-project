# 远程生成 API v1

更新：2026-12-04。接口位于 `backend.py`，与当前同源网页调用相同的推理函数；没有更换权重或年龄编辑公式。客户端可连接任何实现本协议的服务器，不依赖仪电 SDK 或账号。

## 连接与鉴权

- 服务根地址示例：`https://age.example.org`，不带 `/api` 路径。生产服务通过可信 HTTPS 反向代理访问；开发可用 SSH 转发到回环地址。
- 服务端环境变量 `FACE_AGE_API_TOKEN` 配置后，**所有 `/api/` 接口，包括旧路径**都要求 `Authorization: Bearer <token>`。未设置时保留历史回环开发行为，不应直接公开。
- 客户端只在内存中持有令牌，不通过 URL、命令行值、网页或 JSON 配置传递。桌面端支持 `--ask-token`、连接窗口或 `FACE_AGE_CLIENT_API_TOKEN` 环境变量。
- v1 与旧 `/api` 使用同一会话存储；会话 ID 是随机能力凭据。当前是可信设备共用服务令牌，未实现多租户账号、逐用户隔离和配额。
- `/api/v1` 不跟随 HTTP 重定向。证书错误需修复证书或安装合法信任链，客户端不绕过 TLS 校验。

| 方法 | 路径 | 用途 |
|---|---|---|
| GET | `/api/v1/health` | 就绪状态、API版本、引擎、控制方式 |
| GET | `/api/v1/capabilities` | 原生尺寸、控龄能力、原始/保色支持 |
| POST | `/api/v1/prepare` | 检测选中人脸、FFHQ对齐、参考估龄、创建会话 |
| POST | `/api/v1/transform` | 对该会话生成单个目标 |
| DELETE | `/api/v1/sessions/{session_id}` | 幂等清除会话，取消旧任务发布 |

## 健康和能力发现

`health` 的关键字段：

```json
{
  "api_version": "1",
  "ready": true,
  "status": "ready",
  "engine": "e4e / StyleGAN2",
  "native_size": 1024,
  "authentication": "bearer",
  "control": {
    "kind": "target_age",
    "target_age_supported": true,
    "min": 5,
    "max": 90,
    "defaults": [5, 10, 20, 30, 40, 50, 60, 75],
    "experimental": true
  },
  "features": {"source_color_preservation": true, "raw_model_output": true}
}
```

示例省略了其他诊断字段。`ready:false` 时不能当作已连接模型；`status` 可为 `loading` 或 `failed`。`control.kind=strength` 时只能提供编辑强度，不得把强度伪装为目标岁数。目标年龄预览的 `experimental:true` 表示请求值参与编辑，**不保证实际外观准确达到该年龄**。

## 准备人脸

请求：

```json
{
  "image": "data:image/png;base64,...",
  "face": {"x": 0.25, "y": 0.2, "w": 0.35, "h": 0.45, "id": "person-1", "manual": false}
}
```

`x/y/w/h` 是相对于上传图像的归一化选脸框。已有网页会先截取约2.2倍脸框周边，保留对齐所需的额头、头发和背景。不要先压成256再上传。单请求最多21MiB，解码图片最多15MiB、2400万像素；目前PNG/JPEG/WebP等由Pillow识别，需能正常解码。

响应包含：

- `session_id`：只用于本次会话。
- `aligned_image`：256×256 PNG data URL，编码器输入。
- `reference_image`：当前e4e服务成功采样时提供的1024原照参考；是重采样原照，不能称为生成图或超分。
- `age.age`：FairFace参考估龄，非真实年龄，监督代表值上限约75岁。
- `transform.matrix/inverse`：各6个数，遵循Canvas仿射参数顺序；与本次上传裁剪图对应。
- `alignment: "sam_ffhq"`、`meta`：检测和模型说明。

## 生成结果

```json
{
  "session_id": "上一步返回值",
  "target_age": 60,
  "request_id": "client-unique-request-1",
  "preserve_color": true,
  "enhance": false
}
```

当前目标年龄路线每个请求一个目标，整数范围5–90。九宫格由客户端顺序生成八个目标并加入原照。旧强度引擎使用 `target_scale`，范围见能力发现；请勿同时混用两种控制方式。

响应 `image` 是展示PNG、`raw_image` 是原始模型PNG，两者默认都是1024×1024；`width/height`、`request_id`、`meta.target_age`、`meta.elapsed_seconds`、`meta.postprocess_seconds` 供客户端核对。`elapsed_seconds` 是后端推理段耗时，不能替代包括上传、排队、PNG编码和下载的完整请求时间。`preserve_color:false` 关闭参考原照的色度后处理。当前正式预览使用 `enhance:false`，不自动启用实验增强或训练。

## 清除、超时和失败

- DELETE返回 `{"deleted":true}`；重复删除同样成功。已删除会话后，旧推理不能继续发布有效结果（410）。
- 会话仅保存在服务内存，最多8个，空闲30分钟过期；进程结束即丢失。
- 网页清除/返回首页会删除会话；Android退出会尽力删除自身会话。断网或在服务已创建会话后取消上传，客户端可能无法取得会话ID，此时依赖TTL清理。
- 当前服务串行使用单GPU；客户端应限制并发。取消HTTP请求不保证立即中断正在进行的CUDA运算，清除会话会阻止旧结果发布。
- 常见状态：401鉴权失败、410会话已失效、413图片过大、422输入/选脸/控制无效、429容量或请求队列满、503模型未就绪/网关未连接。读取JSON中的 `detail`，不要把失败回退成离线滤镜成功。
- 客户端建议健康检查3秒，准备90秒、单目标150秒网络超时。现有网页生成控制器另有60秒超时；更慢GPU需实测后统一调整，不能直接保证同H200耗时。

协议回归测试使用明确的测试引擎，只验证接口、鉴权、路由和会话，**不证明模型质量或真实GPU性能**。真实模型恢复与校验见[交付与复现](交付与复现.md)。
