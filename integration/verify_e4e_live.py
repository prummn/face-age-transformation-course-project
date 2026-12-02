"""Acceptance of the actual e4e mirror API and browser; no fake engine."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import struct
import time
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import build_opener, ProxyHandler, Request

ROOT = Path(__file__).resolve().parents[1]
PHOTO = ROOT/'deployment/training-runs/e4e-schedule-cpu-20261128-094856/evaluation/ffhq_64376/reference.png'
SCALES = [-10,-5,-2.5,0,2.5,5,7.5,10]


def api(url, out):
    from PIL import Image
    opener = build_opener(ProxyHandler({}))
    def request(path, method='GET', data=None):
        started=time.monotonic()
        req=Request(url+path, data=json.dumps(data).encode() if data is not None else None,
                    method=method, headers={'Content-Type':'application/json'})
        try: response=opener.open(req,timeout=120)
        except HTTPError as error: response=error
        with response:
            return response.status,json.load(response),time.monotonic()-started
    def png(value, path):
        assert value.startswith('data:image/png;base64,')
        data=base64.b64decode(value.split(',',1)[1],validate=True)
        with Image.open(io.BytesIO(data)) as image:
            image.load();assert image.size==(1024,1024) and image.format=='PNG'
        path.write_bytes(data)
        return hashlib.sha256(data).hexdigest()
    status,health,_=request('/api/health')
    assert status==200 and health['ready'] and health['engine']=='e4e / StyleGAN2'
    assert health['control']['kind']=='strength' and not health['control']['target_age_supported']
    payload={'image':'data:image/png;base64,'+base64.b64encode(PHOTO.read_bytes()).decode(),
             'face':{'x':.2,'y':.15,'w':.6,'h':.7,'id':'public-ffhq-64376'}}
    status,prepared,prepare_seconds=request('/api/prepare','POST',payload);assert status==200,prepared
    session=prepared['session_id'];outputs=[]
    try:
        png(prepared['reference_image'],out/'aligned-reference.png')
        for scale in SCALES:
            status,result,elapsed=request('/api/transform','POST',{'session_id':session,'target_scale':scale,'preserve_color':True,'request_id':str(scale)})
            assert status==200,result
            meta=result['meta'];assert meta['engine']==health['engine'] and meta['target_scale']==scale and meta['target_age'] is None
            outputs.append({'scale':scale,'request_seconds':elapsed,'model_seconds':meta['elapsed_seconds'],
                'raw_sha256':png(result['raw_image'],out/f'scale_{scale:g}_raw.png'),
                'color_sha256':png(result['image'],out/f'scale_{scale:g}_color.png')})
        invalid=[]
        for extra in [{'target_age':75},{'target_scale':11},{'target_scale':2.5,'target_age':40},{'target_scale':0,'enhance':True}]:
            status,_,_=request('/api/transform','POST',dict(session_id=session,**extra));assert status==422;invalid.append(extra)
    finally:
        status,_,_=request('/api/sessions/'+session,'DELETE');assert status==200
    status,_,_=request('/api/transform','POST',{'session_id':session,'target_scale':0});assert status==410
    status,prepared,_=request('/api/prepare','POST',payload);assert status==200
    session=prepared['session_id']
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures=[pool.submit(request,'/api/transform','POST',{'session_id':session,'target_scale':s}) for s in [0,7.5,10]]
        time.sleep(.03)
        status,_,_=request('/api/sessions/'+session,'DELETE');assert status==200
        race_statuses=[f.result()[0] for f in futures]
    assert 410 in race_statuses and set(race_statuses)<={200,410},race_statuses
    status,_,_=request('/api/transform','POST',{'session_id':session,'target_scale':0});assert status==410
    result={'health':health,'photo':'ffhq_64376 (KRWonders; CC BY2.0)','prepare_seconds':prepare_seconds,
            'reference_age':prepared['age'],'outputs':outputs,'invalid_controls_rejected':invalid,
            'deleted_session_status':410,'inflight_delete_statuses':race_statuses,'passed':True}
    (out/'api.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False))


def browser(url, out):
    from playwright.sync_api import sync_playwright
    errors=[]
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path='/tmp/face-age-chrome/chrome',args=['--no-sandbox','--disable-dev-shm-usage'])
        p=b.new_page(viewport={'width':1440,'height':1050},accept_downloads=True)
        p.on('pageerror',lambda error:errors.append(str(error)))
        p.goto(url+'/'+quote('人脸年龄变换原型_v5.html')+'?mode=live&experience=mirror&editor=e4e',wait_until='domcontentloaded')
        p.wait_for_function('window.AgeMirrorAPI?.state.ready',timeout=30000)
        assert p.evaluate('strengthMode()')
        p.locator('#file').set_input_files(str(PHOTO))
        for _ in range(4):
            p.wait_for_function("S.state==='s-grid'||S.state==='s-input'||(S.state==='s-select'&&!document.querySelector('#bSelectConfirm').disabled)",timeout=120000)
            state=p.evaluate('S.state')
            if state=='s-grid':break
            if state=='s-select':p.locator('#bSelectConfirm').click()
            else:
                assert not p.locator('.age-edit').is_visible()
                assert '强度' in p.locator('#targetEditor summary').text_content()
                p.locator('#bContinue').click()
        p.wait_for_function("S.state==='s-grid'&&S.results.size===8",timeout=120000)
        state=p.evaluate("({mode:S.mode,targets:S.targets,pages:S.pages.length,model:AgeMirrorAPI.state.health.model,playing:!!S.autoTimer,raw:S.colorView})")
        (out/'browser-state.json').write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n')
        assert state['targets']==SCALES and state['pages']==9 and state['mode']=='mirror' and state['raw']=='raw',state
        before=p.evaluate('S.pageIndex');p.wait_for_function('(i)=>S.pageIndex!==i',arg=before,timeout=7000)
        p.evaluate('stopPlay();goPage(5)')
        assert '强度' in p.locator('#mirrorAge').text_content()
        p.wait_for_function('mirrorAnimation===0')
        p.screenshot(path=str(out/'mirror-upload.png'),full_page=True)
        p.locator('#bCompareNow').click()
        assert '强度' in p.locator('#lblB').text_content()
        p.locator('#detailColorView [data-color-view="preserved"]').click()
        p.locator('#detailColorView [data-color-view="raw"]').click()
        with p.expect_download() as download:p.locator('#bDetailNativeSave').click()
        download.value.save_as(out/'browser-native.png')
        data=(out/'browser-native.png').read_bytes()
        assert data[:8]==b'\x89PNG\r\n\x1a\n' and struct.unpack('>II',data[16:24])==(1024,1024)
        assert 'e4e' in download.value.suggested_filename and '强度' in download.value.suggested_filename
        p.locator('#bBack').click()
        p.set_viewport_size({'width':390,'height':844})
        assert p.evaluate('document.documentElement.scrollWidth<=innerWidth')
        p.screenshot(path=str(out/'mirror-mobile.png'),full_page=True)
        p.locator('#bInfo').click();p.locator('#bReset').click();p.locator('#bClearConfirm').click()
        p.wait_for_function('S.original===null && S.results.size===0 && AgeMirrorAPI.state.session===null')
        assert not errors,errors
        b.close()
    result=dict(passed=True,state=state,carousel=True,compare=True,color_toggle=True,native_download=[1024,1024],mobile_width=390,clear=True,errors=errors)
    (out/'browser.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False))


def camera(url, out):
    """A prerecorded public portrait drives Chromium's camera; GAN stays real."""
    from playwright.sync_api import sync_playwright
    fixture=out/'camera-fixture.y4m'
    if not fixture.is_file():
        raise ValueError('Prepare the documented public-photo Y4M fixture first')
    errors=[]
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path='/tmp/face-age-chrome/chrome',args=[
            '--no-sandbox','--disable-dev-shm-usage','--use-fake-device-for-media-stream',
            '--use-fake-ui-for-media-stream','--use-file-for-fake-video-capture='+str(fixture)])
        context=b.new_context(viewport={'width':1280,'height':960},permissions=['camera'])
        p=context.new_page();p.on('pageerror',lambda error:errors.append(str(error)))
        p.goto(url+'/'+quote('人脸年龄变换原型_v5.html')+'?mode=live&experience=mirror&editor=e4e',wait_until='domcontentloaded')
        p.wait_for_function('window.AgeMirrorAPI?.state.ready',timeout=30000)
        if not p.evaluate('!!S.stream') and p.locator('#bStartCamera').is_visible():
            p.locator('#bStartCamera').click()
        p.wait_for_function("S.state==='s-grid'||S.state==='s-input'",timeout=120000)
        if p.evaluate("S.state==='s-input'"):p.locator('#bContinue').click()
        p.wait_for_function("S.state==='s-grid'&&S.results.size===8",timeout=120000)
        state=p.evaluate("({source:S.source,stream:!!S.stream,mode:S.mode,targets:S.targets,pages:S.pages.length,playing:!!S.autoTimer,reflection:document.querySelector('#immersiveMirror').classList.contains('camera-reflection')})")
        assert state['source']=='camera' and state['stream'] and state['reflection'] and state['targets']==SCALES,state
        p.evaluate('stopPlay();goPage(5)')
        p.wait_for_function("document.querySelector('#mirrorBase').width>0 && !!selectedFace()")
        p.wait_for_function('performance.now()-changedAt>900')
        p.screenshot(path=str(out/'mirror-camera.png'),full_page=True)
        p.locator('#bInfo').click();p.locator('#bReset').click();p.locator('#bClearConfirm').click()
        p.wait_for_function('!S.stream && S.original===null && S.results.size===0 && !AgeMirrorAPI.state.session')
        assert not errors,errors
        b.close()
    result={'passed':True,'state':state,'input':'Prerecorded FFHQ64376 public portrait as camera; real detection, alignment and e4e inference. Not a physical webcam test or head-motion accuracy validation.','clear_stops_stream_and_session':True,'errors':errors}
    (out/'camera.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['api','browser','camera']);p.add_argument('output',type=Path);p.add_argument('--url',default='http://127.0.0.1:65512');a=p.parse_args()
    a.output.mkdir(exist_ok=True,parents=True)
    globals()[a.action](a.url.rstrip('/'),a.output.resolve())
