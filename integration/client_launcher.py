"""Desktop connection launcher. No model, platform SDK or embedded credentials."""
from __future__ import annotations
import argparse
import getpass
import json
import math
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
from urllib.parse import urlsplit
from urllib.request import Request
import webbrowser
from gateway import make_server, urlopen

CLOUD_URL='https://api.prummn.site/'


def resource_root():
    return Path(getattr(sys, '_MEIPASS', Path(__file__).resolve().parents[1])).resolve()


def read_config(path):
    if path is None:
        return {}
    data=json.loads(Path(path).read_text(encoding='utf-8'))
    allowed={'mode','host','direct_url','remote_port','page_port','health_timeout','duration','experience','token_env','legacy_api'}
    if not isinstance(data,dict) or set(data)-allowed:
        raise ValueError('配置字段无效；令牌通过环境变量或隐藏输入提供，不写入JSON。')
    return data


def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));return sock.getsockname()[1]


def validate_direct(url):
    value=url.rstrip('/');p=urlsplit(value)
    if p.scheme not in {'https','http'} or not p.hostname or p.username or p.password or p.query or p.fragment or p.path:
        raise ValueError('请填写服务根地址，如 https://age.example.org，不含路径或凭据。')
    if p.scheme=='http' and p.hostname not in {'127.0.0.1','localhost','::1'}:
        raise ValueError('远端必须使用HTTPS；HTTP只允许本机回环。')
    return value


def ssh_command(host,local_port,remote_port):
    if not host or host.startswith('-') or any(c.isspace() or c in '/\\' for c in host):
        raise ValueError('需要有效的SSH Host别名。')
    return ['ssh','-N','-T','-o','BatchMode=yes','-o','ExitOnForwardFailure=yes',
            '-o','ConnectTimeout=15','-o','ServerAliveInterval=15','-o','ServerAliveCountMax=3',
            '-L',f'127.0.0.1:{local_port}:127.0.0.1:{remote_port}',host]


def health(url,token='',legacy=False):
    req=Request(url+('/api/health' if legacy else '/api/v1/health'),headers={'Authorization':'Bearer '+token} if token else {})
    try:
        with urlopen(req,timeout=3) as r:return json.load(r)
    except OSError as e:
        if getattr(e,'code',None) in (401,403):raise RuntimeError('服务令牌无效或未提供。') from None
        if getattr(e,'code',None)==404:raise RuntimeError('服务器不支持v1协议；旧开发服务可显式使用 --legacy-api。') from None
        return None


def wait_ready(url,timeout,token='',process=None,legacy=False):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError('SSH连接已退出；先在本机终端验证该Host及密钥登录。')
        info=health(url,token,legacy)
        if info:
            if not legacy and info.get('api_version')!='1':raise RuntimeError('远端API版本不兼容。')
            if info.get('status') in ('failed','error'):raise RuntimeError('模型服务启动失败，请检查服务器日志。')
            if info.get('ready'):return info
        time.sleep(.5)
    raise TimeoutError('等待生成服务超时；客户端不会自动申请GPU。')


def make_parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path)
    p.add_argument('--mode',choices=['ssh','direct'])
    p.add_argument('--host',help='自己的SSH Host别名，不默认绑定任何平台')
    p.add_argument('--direct-url')
    p.add_argument('--remote-port',type=int)
    p.add_argument('--page-port',type=int)
    p.add_argument('--health-timeout',type=float)
    p.add_argument('--duration',type=float)
    p.add_argument('--experience',choices=['mirror','upload'])
    p.add_argument('--token-env',help='令牌环境变量名，默认FACE_AGE_CLIENT_API_TOKEN')
    p.add_argument('--ask-token',action='store_true')
    p.add_argument('--no-browser',action='store_true')
    p.add_argument('--legacy-api',action='store_true',default=None)
    return p


def merge_options(args,config):
    values=vars(args).copy()
    defaults=dict(mode='direct',host=None,direct_url=None,remote_port=65512,page_port=16512,
                  health_timeout=60,duration=0,experience='mirror',token_env='FACE_AGE_CLIENT_API_TOKEN',legacy_api=False)
    for key,default in defaults.items():
        if values.get(key) is None:values[key]=config.get(key,default)
    for key in ('page_port','remote_port'):
        values[key]=int(values[key])
        if not 1<=values[key]<=65535:raise ValueError('端口须在1至65535之间。')
    for key in ('duration','health_timeout'):
        values[key]=float(values[key])
        if not math.isfinite(values[key]) or values[key]<0:raise ValueError('超时必须为有限非负值。')
    if values['mode'] not in ('direct','ssh') or values['experience'] not in ('mirror','upload'):raise ValueError('连接模式无效。')
    for key in ('host','direct_url','token_env'):
        if values[key] is not None and not isinstance(values[key],str):raise ValueError('地址、Host和环境变量名须为文本。')
    if not isinstance(values['legacy_api'],bool):raise ValueError('legacy_api须为JSON布尔值。')
    return argparse.Namespace(**values)


def run(args, *, show_status=False):
    token=getpass.getpass('服务令牌（隐藏）：') if args.ask_token else os.environ.get(args.token_env,'').strip()
    if '\r' in token or '\n' in token:raise ValueError('令牌必须为单行。')
    prototype=resource_root()/'原型'
    if not (prototype/'人脸年龄变换原型_v5.html').is_file():raise FileNotFoundError('缺少客户端网页资源。')
    process=None;server=None;window=None
    try:
        if args.mode=='direct':upstream=validate_direct(args.direct_url or '')
        else:
            if not shutil.which('ssh'):raise RuntimeError('未安装系统OpenSSH客户端。')
            port=free_port()
            # Inherit terminal stderr: never block on an unread pipe; never log keys.
            process=subprocess.Popen(ssh_command(args.host,port,args.remote_port),stdin=subprocess.DEVNULL)
            upstream=f'http://127.0.0.1:{port}'
        # Reserve the page port before waiting or opening the browser.
        server=make_server(args.page_port,upstream,prototype=prototype,
                           api_prefix=None if args.legacy_api else '/api/v1',token=token)
        info=wait_ready(upstream,args.health_timeout,token,process,args.legacy_api)
        control=info.get('control',{}).get('kind')
        if control not in ('target_age','strength'):raise RuntimeError('服务未声明可识别的控龄模式。')
        editor='e4e_age' if control=='target_age' and info.get('engine')=='e4e / StyleGAN2' else 'e4e' if control=='strength' else 'sam'
        url=f'http://localhost:{args.page_port}/人脸年龄变换原型_v5.html?mode=live&editor={editor}'
        if args.experience=='mirror':url+='&experience=mirror'
        print('已连接真实服务。网页：'+url,flush=True)
        if not args.no_browser:webbrowser.open(url)
        if show_status:
            from client_settings import ConnectionWindow
            window=ConnectionWindow(url)
        server.timeout=.2;deadline=time.monotonic()+args.duration if args.duration else None
        while deadline is None or time.monotonic()<deadline:
            if process is not None and process.poll() is not None:raise RuntimeError('SSH已断开，请重新连接。')
            server.handle_request()
            if window and not window.pulse():break
        return 0
    finally:
        if window:window.close()
        if server:server.server_close()
        if process is not None and process.poll() is None:
            process.terminate()
            try:process.wait(timeout=5)
            except subprocess.TimeoutExpired:process.kill();process.wait()


def main(argv=None):
    for stream in (sys.stdout,sys.stderr):
        if hasattr(stream,'reconfigure'):stream.reconfigure(encoding='utf-8')
    p=make_parser();args=p.parse_args(argv)
    def stop(*unused):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,stop)
    graphical = argv is None and len(sys.argv)==1
    try:
        # Public invitation login and model wake-up happen entirely on the cloud.
        if graphical:
            print('正在打开时空镜：'+CLOUD_URL,flush=True)
            if not webbrowser.open(CLOUD_URL):raise RuntimeError('无法打开系统浏览器，请访问 '+CLOUD_URL)
            return 0
        return run(merge_options(args,read_config(args.config)))
    except KeyboardInterrupt:return 0
    except (OSError,ValueError,RuntimeError,ImportError) as e:
        if graphical:
            try:
                from tkinter import messagebox
                messagebox.showerror('连接未完成',str(e))
            except Exception:pass
        print(str(e),file=sys.stderr);return 1


if __name__=='__main__':raise SystemExit(main())
