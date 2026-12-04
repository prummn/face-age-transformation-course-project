"""End-to-end transport with an explicit HTTP fixture (no model inference)."""
import json
import sys
import threading
import unittest
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.request import Request,build_opener,ProxyHandler
from urllib.error import HTTPError
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gateway import make_server
from client_launcher import health,wait_ready

class Fixture(BaseHTTPRequestHandler):
    calls=[]
    def do_GET(self):
        if self.path.endswith('/capabilities'):
            self.send_response(302);self.send_header('Location','http://127.0.0.1:1/stolen');self.end_headers();return
        self.reply()
    def do_POST(self):self.reply()
    def do_DELETE(self):self.reply()
    def reply(self):
        raw=self.rfile.read(int(self.headers.get('Content-Length',0)))
        self.calls.append((self.path,self.headers.get('Authorization'),raw))
        self.send_response(200 if self.headers.get('Authorization')=='Bearer transport-test' else 401)
        self.send_header('Content-Type','application/json');self.end_headers()
        self.wfile.write(json.dumps({'ready':True,'api_version':'1','control':{'kind':'target_age'}}).encode())
    def log_message(self,*args):pass

class RemoteGatewayTests(unittest.TestCase):
    def setUp(self):
        self.api=ThreadingHTTPServer(('127.0.0.1',0),Fixture)
        self.upstream=f'http://127.0.0.1:{self.api.server_port}'
        self.gateway=make_server(0,self.upstream,api_prefix='/api/v1',token='transport-test')
        self.base=f'http://127.0.0.1:{self.gateway.server_port}'
        self.opener=build_opener(ProxyHandler({}))
        for s in (self.api,self.gateway):threading.Thread(target=s.serve_forever,daemon=True).start()
    def tearDown(self):
        for s in (self.gateway,self.api):s.shutdown();s.server_close()
    def test_authenticated_health_and_legacy_mapping(self):
        self.assertTrue(wait_ready(self.upstream,1,'transport-test')['ready'])
        for path,method in (('/api/health','GET'),('/api/prepare','POST'),('/api/transform','POST'),('/api/sessions/session-1','DELETE')):
            with self.opener.open(Request(self.base+path,method=method,data=b'{}' if method=='POST' else None)) as r:self.assertEqual(r.status,200)
            self.assertEqual(Fixture.calls[-1][0],path.replace('/api/','/api/v1/'))
            self.assertEqual(Fixture.calls[-1][1],'Bearer transport-test')
    def test_invalid_token_is_explicit(self):
        with self.assertRaisesRegex(RuntimeError,'令牌'):health(self.upstream,'incorrect')
    def test_does_not_follow_api_redirect(self):
        with self.assertRaises(HTTPError) as e:self.opener.open(self.base+'/api/v1/capabilities')
        self.assertEqual(e.exception.code,502);e.exception.close()
    def test_no_cross_origin_or_dns_rebinding(self):
        for headers in ({'Origin':'https://other.example'},{'Host':'other.example'}):
            with self.assertRaises(HTTPError) as e:self.opener.open(Request(self.base+'/api/prepare',headers=headers,data=b'{}'))
            self.assertEqual(e.exception.code,403);e.exception.close()

if __name__=='__main__':unittest.main()
