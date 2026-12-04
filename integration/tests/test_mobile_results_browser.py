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
    def do_GET(self):
        if self.path=='/favicon.ico':self.send_response(204);self.end_headers();return
        super().do_GET()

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
        self.errors=[];self.page.on('pageerror',lambda error:self.errors.append(str(error)))
        self.page.goto(f'http://127.0.0.1:{self.server.server_port}/人脸年龄变换原型_v5.html?experience=mirror')
    def tearDown(self):
        self.page.close();self.assertEqual(self.errors,[])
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
    def test_kiosk_loss_uses_only_fresh_detection_and_never_clears_results(self):
        self.page.close()
        self.page=self.browser.new_page(viewport={'width':1280,'height':900})
        self.page.route('https://**/*',lambda route:route.abort())
        self.page.goto(f'http://127.0.0.1:{self.server.server_port}/人脸年龄变换原型_v5.html?experience=mirror')
        value=self.page.evaluate('''()=>{
          if(kioskAutoReset())throw Error('Kiosk must be opt-in');S.kiosk=true;if(!kioskAutoReset())throw Error('Expected explicit desktop kiosk');S.state='s-grid';S.resultFaceSeenAt=0;S.resultDetectionAt=0;
          const stale=resultFaceAway(null,30000);const found=resultFaceAway({id:1},30100);
          let left=false;for(let n=31100;n<=35100;n+=1000)left=resultFaceAway(null,n);
          S.resultFaceSeenAt=40000;S.resultDetectionAt=40000;const resumed=resultFaceAway(null,50000);
          return {stale,found,left,resumed};
        }''')
        self.assertEqual(value,{'stale':False,'found':False,'left':True,'resumed':False})

    def test_camera_preview_preserves_wide_and_portrait_fields_and_selection(self):
        for width,height in [(1920,1080),(1080,1440)]:
            with self.subTest(camera=(width,height)):
                value=self.page.evaluate('''([w,h])=>{
                  const video=document.querySelector('#video'),well=document.querySelector('#cameraWell');
                  const fit=getComputedStyle(video).objectFit,pr=projection(well,w,h,fit,true);
                  const corners=[pr.map({x:0,y:0}),pr.map({x:1,y:1})];
                  const point={x:.3,y:.4},back=pr.unmap(pr.map(point));
                  return {fit,corners,back,width:pr.width,height:pr.height,constraints:cameraConstraints()};
                }''',[width,height])
                self.assertEqual(value['fit'],'contain')
                for point in value['corners']:
                    self.assertTrue(-.01<=point['x']<=value['width']+.01)
                    self.assertTrue(-.01<=point['y']<=value['height']+.01)
                self.assertAlmostEqual(value['back']['x'],.3)
                self.assertAlmostEqual(value['back']['y'],.4)
                self.assertEqual(value['constraints']['aspectRatio']['ideal'],.75)

    def test_explicit_kiosk_can_exit_without_losing_results(self):
        value=self.page.evaluate('''async()=>{
          S.mode='mirror';S.source='camera';S.original=canvas(384,512);S.face=canvas(256,256);
          S.transform={inverse:[1,0,0,1,50,80]};S.age=35;S.targets=[20,60];S.results=new Map(S.targets.map(t=>[t,canvas(1024,1024)]));
          buildPages();goPage(1);
          const before={kiosk:S.kiosk,stream:S.stream,reset:kioskAutoReset()};
          const fixture=canvas(384,512);window.kioskFixtureTimer=setInterval(()=>fixture.getContext('2d').fillRect(0,0,384,512),70);
          const stream=fixture.captureStream(15);window.kioskTrack=stream.getVideoTracks()[0];
          navigator.mediaDevices.getUserMedia=async()=>stream;
          initDetector=async()=>true;await onKioskButton();
          const entered={kiosk:S.kiosk,camera:S.stream!==null,reset:kioskAutoReset()};
          await onKioskButton();clearInterval(kioskFixtureTimer);
          return {before,entered,after:{kiosk:S.kiosk,stream:S.stream,track:kioskTrack.readyState,results:S.results.size,page:S.pageIndex,state:S.state}};
        }''')
        self.assertEqual(value['before'],{'kiosk':False,'stream':None,'reset':False})
        self.assertEqual(value['entered'],{'kiosk':True,'camera':True,'reset':True})
        self.assertEqual(value['after'],{'kiosk':False,'stream':None,'track':'ended','results':2,'page':1,'state':'s-grid'})
        self.assertEqual(self.page.locator('#bKiosk').inner_text(),'进入展台')

    def test_lost_face_returns_to_manual_page_on_phone_and_desktop(self):
        for width,height in [(390,844),(1280,900)]:
            self.page.set_viewport_size({'width':width,'height':height})
            value=self.page.evaluate('''()=>{
              toWaiting();S.mode='mirror';S.source='camera';S.original=canvas(640,480);S.face=canvas(256,256);
              S.transform={inverse:[1,0,0,1,50,80]};S.age=35;S.targets=[20,60];
              S.results=new Map(S.targets.map(t=>[t,canvas(1024,1024)]));buildPages();goPage(1);
              S.kiosk=true;S.stream=canvas(640,480).captureStream(1);const track=S.stream.getVideoTracks()[0];
              startPlay();S.resultDetectionAt=S.resultFaceSeenAt=0;let left=false;
              for(let now=100;now<=5300;now+=200)left=resultFaceAway(null,now);
              if(left)returnToStillResults();
              return {left,state:S.state,results:S.results.size,page:S.pageIndex,original:!!S.original,
                kiosk:S.kiosk,stream:S.stream,track:track.readyState,playing:!!S.autoTimer,epoch:S.epoch};
            }''')
            self.assertTrue(value['left'])
            self.assertEqual({k:v for k,v in value.items() if k!='epoch'},dict(left=True,state='s-grid',results=2,page=1,original=True,kiosk=False,stream=None,track='ended',playing=False))
            before=self.page.evaluate('S.pageIndex');self.page.locator('#pageNext').click()
            self.assertEqual(self.page.evaluate('S.pageIndex'),before+1)

    def test_kiosk_reacquires_at_new_location_without_reusing_capture_id(self):
        value=self.page.evaluate('''()=>{
          S.mode='mirror';S.state='s-grid';S.source='camera';S.original=canvas(640,480);
          S.staticFaces=[{id:17,x:.05,y:.1,w:.2,h:.3,eyes:[{x:.1,y:.2},{x:.2,y:.2}]}];S.staticSelected=17;
          S.kiosk=true;resetTracking();resetKioskTracking();
          const face={x:.65,y:.3,w:.25,h:.4,eyes:[{x:.7,y:.4},{x:.85,y:.4}]};
          let chosen=updateTracks([face],100);const first=kioskFace(chosen,100);
          chosen=updateTracks([face],400);const acquired=kioskFace(chosen,400);
          updateTracks([],600);const missed=kioskFace(null,600);
          return {first:first?.id??null,acquired:acquired?.id,source:staticFace().id,track:KIOSK.trackId,missed:missed?.id??null,
            retained:KIOSK.lastFace?.id,message:document.querySelector('#kioskTracking span').textContent};
        }''')
        self.assertEqual(value['first'],None)
        self.assertEqual(value['acquired'],1)
        self.assertEqual(value['source'],17)
        self.assertEqual(value['track'],1)
        self.assertEqual(value['missed'],None)
        self.assertEqual(value['retained'],1)
        self.assertIn('中断',value['message'])

    def test_kiosk_does_not_auto_select_a_replacement_face(self):
        value=self.page.evaluate('''()=>{
          S.kiosk=true;S.mode='mirror';S.state='s-grid';S.source='camera';S.original=canvas(640,480);
          resetTracking();resetKioskTracking();
          const a={x:.1,y:.2,w:.2,h:.3},b={x:.65,y:.2,w:.2,h:.3};
          let f=updateTracks([a,b],100);const multiple=kioskFace(f,100);
          f=updateTracks([a],300);kioskFace(f,300);f=updateTracks([a],600);const acquired=kioskFace(f,600);
          f=updateTracks([b],800);const replacement=kioskFace(f,800);
          return {multiple:multiple?.id??null,acquired:acquired?.id,replacement:replacement?.id??null,track:KIOSK.trackId};
        }''')
        self.assertEqual(value,dict(multiple=None,acquired=1,replacement=None,track=1))

    def test_kiosk_permission_denial_keeps_still_results(self):
        value=self.page.evaluate('''async()=>{
          S.mode='mirror';S.source='camera';S.original=canvas(384,512);S.face=canvas(256,256);
          S.transform={inverse:[1,0,0,1,50,80]};S.age=35;S.targets=[20];S.results=new Map([[20,canvas(1024,1024)]]);buildPages();
          initDetector=async()=>true;navigator.mediaDevices.getUserMedia=async()=>{throw new DOMException('Denied','NotAllowedError')};
          await onKioskButton();
          return {kiosk:S.kiosk,stream:S.stream,results:S.results.size,state:S.state,buttonDisabled:document.querySelector('#bKiosk').disabled};
        }''')
        self.assertEqual(value,{'kiosk':False,'stream':None,'results':1,'state':'s-grid','buttonDisabled':False})

    def test_navigation_closes_kiosk_even_when_reusing_capture_stream(self):
        value=self.page.evaluate('''()=>{
          S.mode='mirror';S.source='camera';S.original=canvas(384,512);S.face=canvas(256,256);
          S.transform={inverse:[1,0,0,1,50,80]};S.age=35;S.targets=[20,60];S.results=new Map(S.targets.map(t=>[t,canvas(1024,1024)]));
          S.kiosk=true;S.gestureCamera=false;S.stream=canvas(384,512).captureStream(1);
          const track=S.stream.getVideoTracks()[0];buildPages();buildOverview();
          return {kiosk:S.kiosk,stream:S.stream,track:track.readyState,state:S.state,results:S.results.size};
        }''')
        self.assertEqual(value,{'kiosk':False,'stream':None,'track':'ended','state':'s-overview','results':2})

    def test_clearing_while_kiosk_permission_pending_discards_camera(self):
        value=self.page.evaluate('''async()=>{
          S.mode='mirror';S.source='camera';S.original=canvas(384,512);S.face=canvas(256,256);
          S.transform={inverse:[1,0,0,1,50,80]};S.age=35;S.targets=[20];S.results=new Map([[20,canvas(1024,1024)]]);buildPages();
          const stream=canvas(384,512).captureStream(1),track=stream.getVideoTracks()[0];let resolve;
          initDetector=async()=>true;navigator.mediaDevices.getUserMedia=()=>new Promise(r=>resolve=r);
          const pending=onKioskButton();await Promise.resolve();toWaiting();resolve(stream);await pending;
          return {kiosk:S.kiosk,stream:S.stream,track:track.readyState,state:S.state,results:S.results.size};
        }''')
        self.assertEqual(value,{'kiosk':False,'stream':None,'track':'ended','state':'s-mirror','results':0})

    def test_desktop_default_browsing_stops_camera_and_swipes(self):
        self.page.close()
        self.page=self.browser.new_page(viewport={'width':1280,'height':900})
        self.page.route('https://**/*',lambda route:route.abort())
        self.page.goto(f'http://127.0.0.1:{self.server.server_port}/人脸年龄变换原型_v5.html?experience=mirror')
        value=self.page.evaluate('''()=>{
          S.mode='mirror';S.source='camera';S.original=canvas(384,512);S.face=canvas(256,256);
          S.transform={inverse:[1,0,0,1,50,80]};S.age=35;S.targets=[20,60];S.results=new Map(S.targets.map(t=>[t,canvas(1024,1024)]));
          const stream=canvas(384,512).captureStream(1),track=stream.getVideoTracks()[0];S.stream=stream;
          buildPages();goPage(1);
          return {kiosk:S.kiosk,reset:kioskAutoReset(),camera:S.stream,track:track.readyState};
        }''')
        self.assertEqual(value,{'kiosk':False,'reset':False,'camera':None,'track':'ended'})
        stage=self.page.locator('#immersiveMirror').bounding_box()
        x=stage['x']+stage['width']*.8;y=stage['y']+stage['height']*.5
        self.page.mouse.move(x,y);self.page.mouse.down();self.page.mouse.move(x-90,y);self.page.mouse.up()
        self.assertEqual(self.page.evaluate('S.pageIndex'),2)

if __name__=='__main__':unittest.main()
