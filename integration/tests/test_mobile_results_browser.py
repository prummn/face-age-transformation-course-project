"""Browser lifecycle regression with explicit UI fixture images; no model/GPU test."""
from functools import partial
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import os
import threading
import unittest

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright=None

ROOT=Path(__file__).resolve().parents[2]

class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self,*args):pass

@unittest.skipIf(sync_playwright is None,'Playwright unavailable')
class MobileResultsBrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server=ThreadingHTTPServer(('127.0.0.1',0),partial(QuietHandler,directory=str(ROOT/'原型')))
        cls.thread=threading.Thread(target=cls.server.serve_forever,daemon=True);cls.thread.start()
        cls.pw=sync_playwright().start()
        cls.browser=cls.pw.chromium.launch(executable_path=os.environ.get('CHROME_PATH','/tmp/face-age-chrome/chrome'),headless=True,args=['--no-sandbox'])
    @classmethod
    def tearDownClass(cls):
        cls.browser.close();cls.pw.stop();cls.server.shutdown();cls.server.server_close()
    def setUp(self):
        self.page=self.browser.new_page(viewport={'width':390,'height':844},is_mobile=True,has_touch=True)
        self.page.route('https://**/*',lambda route:route.abort())
        self.page.goto(f'http://127.0.0.1:{self.server.server_port}/人脸年龄变换原型_v5.html?experience=mirror')
    def tearDown(self):self.page.close()
    def test_eight_results_survive_stale_face_tracking_and_camera_closes(self):
        result=self.page.evaluate('''async()=>{
          S.mode='mirror';S.source='camera';S.original=canvas(384,512);S.face=canvas(256,256);S.referenceFace=canvas(1024,1024);
          S.transform={inverse:[1,0,0,1,50,80]};S.age=35;S.ageInfo={age:35,source:'model'};
          S.staticFaces=[{id:1,x:.2,y:.2,w:.5,h:.5}];S.staticSelected=1;
          S.targets=[5,10,20,30,40,50,60,75];S.tasks=new Map(S.targets.map(t=>[t,{state:'queued',elapsed:0,error:''}]));
          window.AgeMirrorAdapters={live:true,control:{kind:'target_age'},generate:async()=>canvas(1024,1024)};
          window.fixtureVideo=canvas(384,512);window.fixtureTimer=setInterval(()=>fixtureVideo.getContext('2d').fillRect(0,0,384,512),70);
          S.stream=fixtureVideo.captureStream(15);document.querySelector('#video').srcObject=S.stream;await document.querySelector('#video').play();
          window.fixtureTrack=S.stream.getVideoTracks()[0];F.lastSeen=performance.now()-30000;F.selectedId=1;F.tracks=[];
          DET.ready=true;detectFaces=()=>[];show('s-warp');await runTargets([...S.targets]);
          return {state:S.state,count:S.results.size,stream:S.stream,track:fixtureTrack.readyState};
        }''')
        self.assertEqual(result,{'state':'s-grid','count':8,'stream':None,'track':'ended'})
        self.page.wait_for_timeout(5500)
        self.assertEqual(self.page.evaluate('S.state'),'s-grid')
        self.page.locator('#bNineGrid').click();self.assertEqual(self.page.locator('#overviewGrid .overview-card').count(),9)
        self.page.evaluate('openDetail(20)');self.assertEqual(self.page.evaluate('S.state'),'s-detail')
        self.page.evaluate('leaveComparison()');self.assertEqual(self.page.evaluate('S.state'),'s-overview')
        self.page.evaluate('returnToResults()');self.assertEqual(self.page.evaluate('S.results.size'),8)
        self.page.evaluate('clearInterval(fixtureTimer);toWaiting()');self.assertEqual(self.page.evaluate('S.results.size'),0)
    def test_desktop_idle_reset_uses_only_fresh_post_generation_detections(self):
        self.page.close()
        self.page=self.browser.new_page(viewport={'width':1280,'height':900})
        self.page.route('https://**/*',lambda route:route.abort())
        self.page.goto(f'http://127.0.0.1:{self.server.server_port}/人脸年龄变换原型_v5.html?experience=mirror')
        value=self.page.evaluate('''()=>{
          if(!kioskAutoReset())throw Error('Expected desktop kiosk');S.state='s-grid';S.resultFaceSeenAt=0;S.resultDetectionAt=0;
          const stale=resultFaceAway(null,30000);const found=resultFaceAway({id:1},30100);
          let left=false;for(let n=31100;n<=35100;n+=1000)left=resultFaceAway(null,n);
          S.resultFaceSeenAt=40000;S.resultDetectionAt=40000;const resumed=resultFaceAway(null,50000);
          return {stale,found,left,resumed};
        }''')
        self.assertEqual(value,{'stale':False,'found':False,'left':True,'resumed':False})

if __name__=='__main__':unittest.main()
