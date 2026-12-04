"""Loopback, same-origin bridge to a configurable inference API."""
import json
import os
import ssl
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import Request, build_opener, ProxyHandler, HTTPRedirectHandler

# The explicitly selected inference upstream is reached directly. Workspace
# download proxies must never intercept the loopback GPU tunnel.
class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # A misconfigured upstream must never send the bearer token elsewhere.
        return None


from urllib.request import HTTPSHandler

tls_context = ssl.create_default_context()
bundled_ca = Path(getattr(sys, '_MEIPASS', Path(__file__).resolve().parent)) / 'certs/cacert.pem'
if bundled_ca.is_file():
    # Add Mozilla roots to OS trust; keep locally installed organizational roots.
    # Frozen macOS Python cannot rely on the build machine's OpenSSL CA path.
    tls_context.load_verify_locations(cafile=str(bundled_ca))
urlopen = build_opener(ProxyHandler({}), NoRedirect(), HTTPSHandler(context=tls_context)).open

PROTOTYPE = Path(os.environ.get("FACE_AGE_PROTOTYPE_DIR",
                               str(Path(__file__).resolve().parents[1] / "原型"))).resolve()
MAX_BODY = 24 * 1024 * 1024


class Gateway(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map,
                      ".mjs": "text/javascript", ".wasm": "application/wasm"}

    def __init__(self, *args, upstream, prototype=None, api_prefix=None, token=None, **kwargs):
        self.upstream = upstream.rstrip("/")
        self.api_prefix = api_prefix
        self.token = token
        super().__init__(*args, directory=str(prototype or PROTOTYPE), **kwargs)

    def log_message(self, *args):
        # Session IDs in DELETE URLs and user-controlled request paths are not logs.
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()

    def json_error(self, status, message):
        raw = json.dumps({"detail": message}, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def proxy(self):
        host = urlsplit('http://' + self.headers.get('Host', '')).hostname
        if host not in {'127.0.0.1', 'localhost', '::1'}:
            self.json_error(403, "只接受本机网页请求。")
            return
        path = urlsplit(self.path).path
        allowed = (path in ("/api/health", "/api/v1/health", "/api/v1/capabilities") and self.command == "GET"
                   or path in ("/api/prepare", "/api/transform", "/api/v1/prepare", "/api/v1/transform") and self.command == "POST"
                   or (path.startswith("/api/sessions/") or path.startswith("/api/v1/sessions/")) and self.command == "DELETE")
        if not allowed:
            self.json_error(404, "接口不存在。")
            return
        origin = self.headers.get("Origin")
        if origin and urlsplit(origin).netloc != self.headers.get("Host"):
            self.json_error(403, "请从本机演示页面操作。")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self.json_error(400, "请求长度无效。")
            return
        if length < 0 or length > MAX_BODY:
            self.json_error(413, "图片过大，请换一张较小的照片。")
            return
        self.connection.settimeout(30)
        try:
            body = self.rfile.read(length) if length else None
            if body is not None and len(body) != length:
                self.json_error(400, "图片传输未完成，请重试。")
                return
            headers = {"Content-Type": "application/json"}
            authorization = self.headers.get("Authorization")
            if authorization:
                headers["Authorization"] = authorization
            elif self.token is not None or os.environ.get("FACE_AGE_CLIENT_API_TOKEN"):
                value = self.token if self.token is not None else os.environ["FACE_AGE_CLIENT_API_TOKEN"]
                if value:
                    headers["Authorization"] = "Bearer " + value
            remote_path = path
            if self.api_prefix and not path.startswith('/api/v1/'):
                remote_path = self.api_prefix + path[len('/api'):]
            req = Request(self.upstream + remote_path, data=body, method=self.command,
                          headers=headers)
            try:
                response = urlopen(req, timeout=150 if self.command == "POST" else 8)
            except HTTPError as exc:
                response = exc
            with response:
                if 300 <= response.status < 400:
                    self.json_error(502, "生成服务地址发生重定向，请配置最终服务根地址。")
                    return
                data = response.read()
                self.send_response(response.status)
                self.send_header("Content-Type", response.headers.get("Content-Type", "application/json"))
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass  # User cancelled or closed this request.
        except (URLError, TimeoutError, OSError):
            try:
                self.json_error(503, "生成服务暂未连接。请检查 SSH 连接后点击重新连接。")
            except (BrokenPipeError, ConnectionResetError):
                pass

    def do_GET(self):
        if self.path.startswith("/api/"):
            return self.proxy()
        if urlsplit(self.path).path == "/":
            self.send_response(302)
            self.send_header("Location", "/" + quote("人脸年龄变换原型_v5.html") + "?mode=live")
            self.end_headers()
            return
        try:
            super().do_GET()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self):
        self.proxy()

    def do_DELETE(self):
        self.proxy()


def make_server(port=65512, upstream="http://127.0.0.1:18765", *, prototype=None,
                api_prefix=None, token=None):
    return ThreadingHTTPServer(("127.0.0.1", port), partial(Gateway, upstream=upstream,
                               prototype=prototype, api_prefix=api_prefix, token=token))
