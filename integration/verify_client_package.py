"""Smoke-test an actual native client against an explicit HTTP transport fixture.

No real engine is supplied; this verifies packaging, static UI and protocol only.
"""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.request import Request,build_opener,ProxyHandler

class Fixture(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path!='/api/v1/health' or self.headers.get('Authorization')!='Bearer packaging-fixture':
            self.send_error(401);return
        data=json.dumps(dict(ready=True,status='ready',api_version='1',engine='e4e / StyleGAN2',native_size=1024,
            control=dict(kind='target_age',target_age_supported=True,min=5,max=90,defaults=[5,10,20,30,40,50,60,75]),
            features=dict(raw_model_output=True,source_color_preservation=True))).encode()
        self.send_response(200);self.send_header('Content-Type','application/json');self.end_headers();self.wfile.write(data)
    def log_message(self,*args):pass


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('executable',type=Path)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--browser',action='store_true');a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    fixture=ThreadingHTTPServer(('127.0.0.1',0),Fixture)
    threading.Thread(target=fixture.serve_forever,daemon=True).start()
    with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    cmd=[str(a.executable.resolve()),'--mode','direct','--direct-url',f'http://127.0.0.1:{fixture.server_port}',
         '--page-port',str(port),'--no-browser','--health-timeout','8','--duration','8']
    opener=build_opener(ProxyHandler({}));result={'test_engine':'HTTP transport fixture; no model inference','packaged_executable':str(a.executable),'browser_checked':False}
    try:
        with tempfile.TemporaryDirectory() as clean:
            # No repo resources or installed Python are available in this cwd.
            proc=subprocess.Popen(cmd,cwd=clean,env=dict(os.environ,FACE_AGE_CLIENT_API_TOKEN='packaging-fixture'),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8')
            try:
                deadline=time.monotonic()+12;base=f'http://127.0.0.1:{port}'
                while time.monotonic()<deadline:
                    if proc.poll() is not None:raise RuntimeError('Packaged client exited early: '+proc.stdout.read())
                    try:
                        with opener.open(base+'/api/health',timeout=1) as r:
                            if json.load(r).get('ready'):break
                    except OSError:pass
                    time.sleep(.2)
                else:raise RuntimeError('Packaged gateway not ready')
                for path in ('/人脸年龄变换原型_v5.html','/age-api.js','/assets/vision/vision_bundle.mjs'):
                    from urllib.parse import quote
                    with opener.open(base+quote(path),timeout=4) as r:
                        assert r.status==200
                        assert len(r.read())>100
                result['static_and_authenticated_proxy']=True
                if a.browser:
                    from playwright.sync_api import sync_playwright
                    with sync_playwright() as pw:
                        browser=pw.chromium.launch(executable_path='/tmp/face-age-chrome/chrome',headless=True,args=['--no-sandbox'])
                        page=browser.new_page(viewport={'width':1280,'height':900})
                        page.goto(base+'/人脸年龄变换原型_v5.html?mode=live&experience=mirror&editor=e4e_age')
                        page.wait_for_function('window.AgeMirrorAPI?.state.ready === true',timeout=10000)
                        page.screenshot(path=str(a.output/'packaged-client.png'))
                        result['browser_checked']=True
                        result['service_badge']=page.locator('#serviceBadge').inner_text()
                        browser.close()
                # Normal expiry also ends the Windows one-file worker process.
                proc.wait(timeout=20)
                log=proc.stdout.read()
                assert proc.returncode == 0, log
                assert 'packaging-fixture' not in log
                (a.output/'client.log').write_text(log,encoding='utf-8')
            finally:
                if proc.poll() is None:
                    if os.name=='nt':
                        subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
                    else:proc.terminate()
                    try:proc.wait(timeout=8)
                    except subprocess.TimeoutExpired:proc.kill();proc.wait()
                proc.stdout.close()
    finally:fixture.shutdown();fixture.server_close()
    (a.output/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
