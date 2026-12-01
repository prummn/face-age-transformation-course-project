"""Browser regression for the frontend merge, using recorded PNG/API fixtures.

No inference server or GPU is started. This verifies UI/API control compatibility,
not new generation quality, physical hand recognition or real webcam tracking.
Run with the existing Playwright environment; fixtures remain outside Git.
"""
import argparse
import base64
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import struct
import threading
from urllib.parse import quote

from playwright.sync_api import sync_playwright

SCALES = [-10, -5, 0, 2.5, 5, 7.5, 10]


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--fixtures', type=Path, required=True, help='Existing 20261129 real e4e acceptance directory')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--chrome', default='/tmp/face-age-chrome/chrome')
    args = parser.parse_args()
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    fixtures = args.fixtures.resolve()
    encoded = lambda path: 'data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()
    reference = encoded(fixtures/'aligned-reference.png')
    raw = {scale: encoded(fixtures/f'scale_{scale:g}_raw.png') for scale in SCALES}
    color = {scale: encoded(fixtures/f'scale_{scale:g}_color.png') for scale in SCALES}
    server = ThreadingHTTPServer(('127.0.0.1', 0), partial(QuietHandler, directory=str(args.repo.resolve()/'原型')))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{server.server_port}'
    reports = []
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(executable_path=args.chrome, args=['--no-sandbox', '--disable-dev-shm-usage', '--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream'])
            for kind in ['strength', 'target_age']:
                print('CHECK',kind,flush=True)
                context = browser.new_context(viewport={'width':1440,'height':1050}, accept_downloads=True, permissions=['camera'])
                page = context.new_page(); errors = []; requests = []; deletes = []
                page.on('pageerror', lambda error: errors.append(str(error)))
                def api(route):
                    path = route.request.url.split('/api/', 1)[1]
                    data = {}
                    if path == 'health':
                        control = {'kind':kind, 'defaults':SCALES, 'target_age_supported':kind=='target_age'}
                        data = {'ready':True, 'control':control, 'features':{'source_color_preservation':True}}
                    elif path == 'prepare':
                        data = {'session_id':'frontend-fixture', 'alignment':'sam_ffhq', 'aligned_image':aligned,
                                'reference_image':reference, 'transform':{'inverse':[4,0,0,4,0,0]}, 'age':{'age':40}}
                    elif path == 'transform':
                        body = route.request.post_data_json; requests.append(body)
                        if kind == 'strength':
                            assert 'target_scale' in body and 'target_age' not in body, body
                            scale = body['target_scale']; assert scale in SCALES
                        else:
                            assert 'target_age' in body and 'target_scale' not in body, body
                            assert 5 <= body['target_age'] <= 90
                            scale = 0  # Recorded pixels test rendering; they are not a new age prediction.
                        data = {'image':color[scale], 'raw_image':raw[scale], 'width':1024, 'height':1024,
                                'meta':{'output_kind':'native', 'color_preservation':{'applied':False, 'reason':'already_close'}}}
                    elif path.startswith('sessions/') and route.request.method == 'DELETE':
                        deletes.append(True)
                    else:
                        raise AssertionError(path)
                    route.fulfill(status=200, content_type='application/json', body=json.dumps(data))
                # Derive the 256 model-input fixture in Chromium, retaining actual 1024 source PNGs.
                page.goto(base)
                aligned = page.evaluate('''async src=>{const im=new Image();im.src=src;await im.decode();const c=document.createElement('canvas');c.width=c.height=256;c.getContext('2d').drawImage(im,0,0,256,256);return c.toDataURL('image/png');}''', reference)
                page.route('**/api/**', api)
                suffix = '&editor=e4e' if kind == 'strength' else ''
                page.goto(base+'/'+quote('人脸年龄变换原型_v5.html')+'?mode=live&experience=mirror'+suffix)
                page.wait_for_function('AgeMirrorAPI.state.ready')
                page.evaluate('stopCamera()')
                # Seed the already selected source, then run the production prepare/generate adapter.
                page.evaluate('''async src=>{const im=new Image();im.src=src;await im.decode();S.original=canvas(1024,1024);S.original.getContext('2d').drawImage(im,0,0);S.source='upload';S.staticFaces=[{id:1,x:.2,y:.15,w:.6,h:.7}];S.staticSelected=1;await confirmFace();}''', reference)
                if page.evaluate("S.state==='s-input'"):
                    page.locator('#bContinue').click()
                page.wait_for_function("S.state==='s-grid'&&!S.generating")
                assert not page.evaluate('S.demonstration')
                expected = SCALES if kind == 'strength' else [10,20,25,30,50,55,60,70]
                assert page.evaluate('S.targets') == expected
                assert len(requests) == len(expected)
                page.evaluate('stopPlay()')
                page.evaluate('goPage(S.pages.findIndex(p=>p.t===5))' if kind=='strength' else 'goPage(S.pages.findIndex(p=>p.t===50))')
                page.wait_for_timeout(700)
                assert ('强度' in page.locator('#mirrorAge').text_content()) == (kind=='strength')
                # All result controls must remain reachable at phone/landscape/portrait sizes.
                layout = []
                for width,height in [(1600,900),(1080,1920),(720,2560),(390,844)]:
                    page.set_viewport_size({'width':width,'height':height})
                    page.wait_for_timeout(80)
                    check = page.evaluate('''()=>{const ids=['bNineGrid','bGesture','bPlay','bCompareNow','bShare','bRetakeResults','pagePrev','pageNext'];return {overflow:document.documentElement.scrollWidth>innerWidth,controls:ids.map(id=>{const el=document.getElementById(id),r=el.getBoundingClientRect(),hit=document.elementFromPoint(r.x+r.width/2,r.y+r.height/2);return {id,visible:r.width>0&&r.height>0,hit:!!hit&&(hit===el||el.contains(hit)),inside:r.top>=0&&r.bottom<=innerHeight,rect:{x:r.x,y:r.y,w:r.width,h:r.height},hitElement:hit?.outerHTML.slice(0,180)}})}}''')
                    page.screenshot(path=str(out/f'{kind}-results-{width}x{height}.png'),full_page=True)
                    assert not check['overflow'] and all(c['visible'] and c['hit'] and c['inside'] for c in check['controls']), (width,height,check)
                    layout.append({'width':width,'height':height,**check})
                page.set_viewport_size({'width':1440,'height':1050})
                # Nine cells, source in the middle, truthful labels and no duplicated model result.
                page.locator('#bNineGrid').click()
                page.wait_for_function("document.querySelectorAll('#overviewGrid .in').length===9 && !!overviewTimer")
                assert page.locator('#overviewGrid .overview-card').count() == 9
                assert page.locator('#overviewGrid .overview-card').nth(4).get_attribute('class').find('is-current') >= 0
                assert page.locator('#overviewGrid .is-empty').count() == (1 if kind=='strength' else 0)
                captions = page.locator('#overviewGrid .overview-card:not(.is-current) span').all_text_contents()
                if kind == 'strength':
                    assert all('强度' in value for value in captions)
                before = page.locator('#overviewGrid .is-active').evaluate('(el)=>[...el.parentNode.children].indexOf(el)')
                page.wait_for_timeout(1500)
                assert page.locator('#overviewGrid .is-active').count() == 1
                assert page.locator('#overviewGrid .is-active').evaluate('(el)=>[...el.parentNode.children].indexOf(el)') != before
                page.locator('#bOverviewPlay').click()
                assert page.evaluate('overviewTimer===0')
                page.wait_for_timeout(1500)
                assert page.evaluate('overviewTimer===0')
                # Grid remains a 3x3 arrangement with all actions clickable on a phone.
                page.set_viewport_size({'width':390,'height':844})
                assert page.evaluate("getComputedStyle(document.querySelector('#overviewGrid')).gridTemplateColumns.split(' ').length===3")
                for selector in ['#bOverviewBack','#bOverviewPlay','#bOverviewSave']:
                    assert page.locator(selector).is_visible()
                page.screenshot(path=str(out/f'{kind}-grid-mobile.png'),full_page=True)
                page.set_viewport_size({'width':1440,'height':1050})
                page.screenshot(path=str(out/f'{kind}-grid-desktop.png'),full_page=True)
                # Displayed nine-grid export and native model download are separate products.
                with page.expect_download() as event:
                    page.locator('#bOverviewSave').click()
                grid_path = out/f'{kind}-grid.png';event.value.save_as(grid_path)
                assert struct.unpack('>II',grid_path.read_bytes()[16:24]) == (900,1124)
                page.locator('#overviewGrid .overview-card:not(.is-empty):not(.is-current)').first.click()
                assert page.locator('#s-detail').is_visible()
                assert ('强度' in page.locator('#lblB').text_content()) == (kind=='strength')
                page.locator('#detailColorView [data-color-view="raw"]').click()
                selected = page.evaluate('S.pick')
                with page.expect_download() as event:
                    page.locator('#bDetailNativeSave').click()
                path = out/f'{kind}-native.png';event.value.save_as(path)
                assert struct.unpack('>II',path.read_bytes()[16:24]) == (1024,1024)
                expected_pixels = raw[selected] if kind=='strength' else raw[0]
                assert page.evaluate('''async pair=>{const pix=async src=>{const i=new Image();i.src=src;await i.decode();const c=document.createElement('canvas');c.width=c.height=1024;c.getContext('2d').drawImage(i,0,0);return new Uint8Array(await crypto.subtle.digest('SHA-256',c.getContext('2d').getImageData(0,0,1024,1024).data));};const [a,b]=await Promise.all(pair.map(pix));return a.every((v,i)=>v===b[i]);}''', [encoded(path), expected_pixels])
                page.locator('#bBack').click();assert page.locator('#s-overview').is_visible()
                page.locator('#bOverviewBack').click();page.evaluate('stopPlay()')
                # Pause during the entrance must not be undone by a delayed intro callback.
                page.locator('#bNineGrid').click();page.locator('#bOverviewPlay').click()
                page.wait_for_timeout(3300)
                assert page.evaluate('overviewTimer===0')
                page.locator('#bOverviewBack').click()
                # Open-hand landmark samples exercise both directions, jitter and cooldown.
                gestures = page.evaluate('''()=>{
                    stopPlay();resetGestures();S.gestureEnabled=true;S.facing='user';
                    const hand=x=>{const landmarks=Array.from({length:21},()=>({x,y:.7}));landmarks[0]={x,y:.9};landmarks[9]={x,y:.65};for(const t of [8,12,16,20]){landmarks[t]={x,y:.3};landmarks[t-2]={x,y:.6};}return {landmarks};};
                    const swipe=(xs,start)=>xs.map((x,i)=>processGesture(hand(x),start+i*150));
                    const younger=swipe([.65,.62,.48],1000);resetGestures();
                    const older=swipe([.35,.38,.52],3000);
                    const cooldown=processGesture(hand(.8),3500);resetGestures();
                    const jitter=swipe([.5,.5,.51,.5],5000);resetGestures();
                    S.mode='phone';const phone=swipe([.65,.62,.48],7000);S.mode='mirror';resetGestures();
                    const fist={landmarks:Array.from({length:21},()=>({x:.5,y:.8})),pose:'fist'};
                    const closed=[0,150,300].map(dt=>processGesture(fist,9000+dt));
                    goPage(S.pages.findIndex(p=>p.t===null));const index=S.pageIndex;ageSwipe(1);const next=S.pageIndex;
                    return {younger,older,cooldown,jitter,phone,closed,index,next};
                }''')
                assert 'swipeYounger' in gestures['younger'] and 'swipeOlder' in gestures['older'],gestures
                assert gestures['cooldown']=='none' and set(gestures['jitter']+gestures['phone']+gestures['closed'])=={'none'},gestures
                assert gestures['next'] > gestures['index'],gestures
                # User pause cancels a queued auto-resume from a gesture.
                page.evaluate('S.autoWanted=true;scheduleGestureResume();startPlay(true)')
                page.locator('#bPlay').click();page.wait_for_timeout(5200)
                assert page.evaluate('!S.autoTimer&&!S.autoWanted')
                # Custom selections survive continue, editing cancellation and late result invalidation.
                page.evaluate('showInput()')
                page.locator('#targetEditor').evaluate('(el)=>el.open=true')
                page.locator('#agePresets [data-scales="older"]' if kind=='strength' else '#agePresets [data-preset="decades"]').click()
                custom = [0,2.5,5,7.5,10] if kind=='strength' else [10,20,30,40,50,60,70,80]
                assert page.evaluate('S.targets') == custom
                page.evaluate('navigateBack();stopPlay()')
                assert page.evaluate('S.targets') == expected
                page.evaluate('showInput()')
                page.locator('#targetEditor').evaluate('(el)=>el.open=true')
                page.locator('#agePresets [data-scales="older"]' if kind=='strength' else '#agePresets [data-preset="decades"]').click()
                page.locator('#bContinue').click();page.wait_for_function("S.state==='s-grid'&&!S.generating")
                assert page.evaluate('S.targets') == custom
                # Alias slots may reuse only an explicitly labelled source photo in age mode.
                if kind == 'target_age':
                    page.evaluate("showInput();S.targetsTouched=false;document.querySelector('#currentAgeInput').value=10")
                    page.locator('#bContinue').click();page.wait_for_function("S.state==='s-grid'&&!S.generating")
                    assert page.evaluate('S.alias===10 && !S.results.has(10)')
                    page.evaluate('goPage(S.pages.findIndex(p=>p.alias))')
                    assert page.locator('#bNativeSave').is_hidden() and page.locator('#bCompareNow').is_disabled()
                    assert '未进行模型生成' in page.locator('#resultDisclosure').text_content()
                # Start camera for gestures on an uploaded source; closing it must release the stream.
                page.evaluate('stopCamera();S.gestureCamera=false;S.gestureEnabled=false')
                page.locator('#bGesture').click();page.wait_for_function('!!S.stream && S.gestureCamera')
                page.locator('#bGesture').click();page.wait_for_function('!S.stream')
                # A late permission result after clear must not reopen the camera.
                late_camera = page.evaluate('''async()=>{
                    const get=navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
                    let complete;const pendingStream=await get({video:true,audio:false});
                    navigator.mediaDevices.getUserMedia=()=>new Promise(resolve=>complete=resolve);
                    const pending=startGestureCamera();document.querySelector('#bInfo').click();document.querySelector('#bReset').click();document.querySelector('#bClearConfirm').click();complete(pendingStream);
                    const accepted=await pending;navigator.mediaDevices.getUserMedia=get;
                    return !accepted&&!S.stream&&pendingStream.getTracks().every(t=>t.readyState==='ended');
                }''')
                assert late_camera
                page.wait_for_function('S.results.size===0 && S.original===null && !AgeMirrorAPI.state.session')
                assert page.evaluate('!S.autoTimer&&!overviewTimer&&!S.stream&&G.swipe.length===0')
                assert deletes and not errors,errors
                # Lost-face reset applies to camera captures, not an upload with a gesture camera.
                page.evaluate('''async()=>{
                    window.originalDetect=detectFaces;window.originalStart=startCamera;
                    detectFaces=()=>[];startCamera=async()=>{window.faceTimeoutRestart=true;};
                    S.original=canvas(1024,1024);S.face=canvas();S.source='upload';show('s-grid');
                    await startGestureCamera();DET.ready=true;F.lastSeen=performance.now()-5100;F.lastTick=0;F.lastVideoTime=-1;
                }''')
                page.wait_for_timeout(250)
                assert page.evaluate("S.original!==null&&S.state==='s-grid'")
                page.evaluate("S.source='camera';F.lastSeen=performance.now()-4500;F.lastTick=0;F.lastVideoTime=-1")
                page.wait_for_timeout(120)
                assert page.evaluate('S.original!==null')
                page.evaluate('F.lastSeen=performance.now()-5100;F.lastTick=0;F.lastVideoTime=-1')
                page.wait_for_function("S.state==='s-mirror'&&S.original===null&&!!window.faceTimeoutRestart")
                assert page.evaluate('!S.stream&&S.results.size===0')
                page.evaluate('detectFaces=window.originalDetect;startCamera=window.originalStart')
                # A disconnected health endpoint must never select the historical filter fallback.
                page.route('**/api/health',lambda r:r.fulfill(status=503,content_type='application/json',body='{"detail":"fixture offline"}'))
                page.evaluate('AgeMirrorAPI.health()')
                assert page.evaluate('!AgeMirrorAPI.state.ready && !!AgeMirrorAdapters.live && !!AgeMirrorAdapters.generate')
                reports.append({'control':kind,'layout':layout,'grid_cells':9,'empty_cells':1 if kind=='strength' else 0,
                    'native_download_pixels_exact':True,'grid_export':[900,1124], 'gestures':gestures,
                    'pause_respected':True,'custom_targets_preserved':True,'clear_releases_stream_and_session':True,'late_camera_released':late_camera,'lost_face_camera_only_5s':True,
                    'disconnected_no_filter_fallback':True,'errors':errors})
                context.close()
            browser.close()
        result = {'passed':True,'validation':'Frontend regression with recorded API/PNG fixtures; no new real inference or physical-camera/hand accuracy claim.',
                  'new_gpu_jobs':0,'reports':reports}
        (out/'browser.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
        print(json.dumps({'passed':True,'controls':[r['control'] for r in reports],'new_gpu_jobs':0,'report':str(out/'browser.json')},ensure_ascii=False))
    finally:
        server.shutdown();server.server_close()


if __name__ == '__main__':
    main()
