"""Browser progress acceptance using explicit transport fixtures, no GPU allocation.

Run with Playwright/Pillow available. Images are repeated reference fixtures, not GAN output.
"""
from pathlib import Path
import argparse
import base64
import io
import json
import mimetypes
import time
from PIL import Image
from playwright.sync_api import sync_playwright

ROOT=Path(__file__).resolve().parents[2]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--chrome',default='/tmp/face-age-chrome/chrome')
    parser.add_argument('--photo',type=Path,default=ROOT/'deployment/training-runs/e4e-schedule-cpu-20261128-094856/evaluation/ffhq_64376/reference.png')
    parser.add_argument('--output',type=Path,default=ROOT/'deployment/cloud-progress-preview/acceptance')
    parser.add_argument('--experience',choices=['upload','mirror'],default='upload')
    parser.add_argument('--camera',action='store_true',help='Use the project camera fixture; no actual user camera')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    def png(size):
        b=io.BytesIO();Image.open(args.photo).convert('RGB').resize((size,size)).save(b,format='PNG')
        return 'data:image/png;base64,'+base64.b64encode(b.getvalue()).decode()
    aligned,reference=png(256),png(1024)
    health={'ready':False,'engine':'e4e / StyleGAN2','control':{'kind':'target_age','min':5,'max':90,'defaults':[5,10,20,30,40,50,60,75]},'features':{'raw_model_output':True,'source_color_preservation':True},'cloud':{'accepting_requests':True,'compute_state':'sleeping','detail':'生成时准备GPU','progress':{'phase':'idle'}}}
    scenario={'phase':'gpu_request','outcome':None};jobs={};requests=[];clears=[];errors=[];changes=[]
    labels={'gpu_request':'正在申请GPU','platform_queue':'等待计算平台分配GPU','loading_model':'正在加载模型','aligning':'正在对齐人脸','generating':'正在生成目标年龄图像','failed':'平台内存配额不足'}
    issue={'code':'quota_memory','title':'平台内存配额不足','reason':'GPU 尚未分配，年龄生成还没有开始。','action':'稍后重新检查资源，或联系服务管理员。','blocks_generation':True}
    started=time.time()
    report={'scope':'Explicit browser transport fixture, not real model inference','gpu_allocated':False,'checks':[]}
    with sync_playwright() as p:
        browser_args=['--no-sandbox','--use-angle=swiftshader','--enable-unsafe-swiftshader']
        if args.camera:browser_args+=['--use-fake-device-for-media-stream','--use-fake-ui-for-media-stream','--use-file-for-fake-video-capture='+str(ROOT/'tmp/mirror-camera.y4m')]
        browser=p.chromium.launch(executable_path=args.chrome,headless=True,args=browser_args)
        context=browser.new_context(viewport={'width':1280,'height':980},accept_downloads=True)
        context.grant_permissions(['clipboard-read','clipboard-write']+(['camera'] if args.camera else []))
        page=context.new_page();page.on('pageerror',lambda e:errors.append(str(e)))
        def route(r):
            from urllib.parse import urlsplit,unquote
            path=unquote(urlsplit(r.request.url).path);method=r.request.method
            if path=='/api/health':r.fulfill(json=health);return
            if path=='/api/cloud/me':r.fulfill(json={'role':'user'});return
            if path in ('/api/prepare','/api/transform'):
                operation=path.rsplit('/',1)[1];body=r.request.post_data_json;requests.append((operation,body))
                jid='fixture_'+str(len(requests));jobs[jid]={'operation':operation,'payload':body}
                r.fulfill(status=202,json={'job_id':jid,'session_id':'cloud_fixture_session_1234','state':'queued'});return
            if path.startswith('/api/cloud/jobs/'):
                if method=='DELETE':clears.append(path);r.fulfill(json={'deleted':True});return
                j=jobs[path.rsplit('/',1)[1]];phase=scenario['phase']
                if j['operation']=='transform' and scenario['outcome']=='success':phase='generating'
                if scenario['outcome']=='failure' or scenario.get('fail_transform') and j['operation']=='transform':
                    progress={'phase':'failed','elapsed_seconds':43,'retry_at':time.time()+300,'error':issue,'timeline':[{'phase':'queued','label':'应用已接收请求','at':started},{'phase':'platform_queue','label':'等待平台分配 GPU','at':started+1},{'phase':'failed','label':'平台内存配额不足','at':time.time()}]}
                    r.fulfill(json={'state':'failed','detail':'平台内存配额不足','http_status':503,'progress':progress});return
                if scenario['outcome']=='success':
                    if j['operation']=='prepare':
                        output={'session_id':'cloud_fixture_session_1234','aligned_image':aligned,'reference_image':reference,'alignment':'sam_ffhq','age':{'age':37,'source':'model'},'transform':{'matrix':[.25,0,0,.25,0,0],'inverse':[4,0,0,4,0,0]},'meta':{}}
                    else:
                        age=j['payload']['target_age'];output={'image':reference,'raw_image':reference,'width':1024,'height':1024,'request_id':j['payload'].get('request_id'),'meta':{'output_kind':'native','target_age':age,'raw_model_size':1024,'color_preservation':{'applied':True}}}
                    r.fulfill(json={'state':'succeeded','result':output,'progress':{'phase':'succeeded','elapsed_seconds':2,'timeline':[]}});return
                if phase not in changes:changes.append(phase)
                progress={'phase':phase,'elapsed_seconds':time.time()-started,'worker_update_age_seconds':0,'timeline':[{'phase':'queued','label':'应用已接收请求','at':started}]+[{'phase':x,'label':labels[x],'at':started+1+i} for i,x in enumerate(changes)]}
                r.fulfill(json={'state':'starting' if phase in ('gpu_request','platform_queue') else 'loading','detail':labels[phase],'progress':progress});return
            if path.startswith(('/api/cloud/requests/','/api/sessions/')):clears.append(path);r.fulfill(json={'deleted':True});return
            if path=='/cloud-ui.js':file=ROOT/'integration/cloud/web/cloud-ui.js'
            elif path=='/cloud-progress.css':file=ROOT/'integration/cloud/web/cloud-progress.css'
            else:file=ROOT/'原型'/path.lstrip('/')
            if file.is_file():
                mime='text/javascript' if file.suffix in ('.js','.mjs') else 'application/wasm' if file.suffix=='.wasm' else mimetypes.guess_type(file.name)[0] or 'application/octet-stream'
                if file.suffix=='.html':r.fulfill(body=file.read_text().replace('<head>','<head><script src="/cloud-ui.js"></script>'),content_type='text/html')
                else:r.fulfill(body=file.read_bytes(),content_type=mime)
            else:r.fulfill(status=404,body='Not found')
        page.route('https://process.test/**',route)
        page.goto('https://process.test/人脸年龄变换原型_v5.html?mode=live&editor=e4e_age'+('&experience=mirror' if args.experience=='mirror' else ''))
        page.wait_for_function('window.AgeMirrorAPI?.state.ready === true')
        if args.camera and not requests:
            page.locator('#bInfo').click();page.locator('#autoCapture').uncheck();page.locator('#bInfoClose').click()
            page.wait_for_function('!!S.stream && F.faces.length>0',timeout=30000)
            page.locator('#bCapture').click()
        else:page.locator('#file').set_input_files(str(args.photo))
        page.wait_for_function('document.querySelector("#cloudProcess")?.hidden===false && document.querySelector(".cp-title").textContent.includes("申请")',timeout=30000)
        report['checks'].append('Visible upload/application stage before real GPU readiness')
        scenario['phase']='platform_queue'
        page.wait_for_function('document.querySelector(".cp-title").textContent.includes("等待平台")')
        assert '平台未提供预计等待时长' in page.locator('#cloudProcess').inner_text()
        assert page.locator('[data-action=cancel]').evaluate("el=>{const r=el.getBoundingClientRect();return el.contains(document.elementFromPoint(r.x+r.width/2,r.y+r.height/2))}")
        assert page.locator('.cp-title').evaluate("el=>{const r=el.getBoundingClientRect();return el.contains(document.elementFromPoint(r.x+r.width/2,r.y+r.height/2))}")
        report['checks'].append('Progress title and cancel button actually receive screen hit tests')
        page.screenshot(path=str(args.output/'before-record.png'))
        page.locator('.cp-record summary').click()
        page.screenshot(path=str(args.output/'queue-desktop.png'))
        elapsed=page.locator('[data-metric-value=time]').inner_text();page.wait_for_timeout(1150)
        assert page.locator('[data-metric-value=time]').inner_text()!=elapsed
        assert not page.locator('.cp-count-track').is_visible()
        page.set_viewport_size({'width':390,'height':844});page.screenshot(path=str(args.output/'queue-mobile.png'),full_page=True)
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        report['checks'].append('Honest elapsed clock, unknown queue ETA, no artificial percentage, mobile layout')
        scenario['outcome']='failure'
        page.wait_for_function('document.querySelector(".cp-title").textContent.includes("配额不足")')
        page.wait_for_function('document.body.dataset.view === "s-select"')
        assert page.locator('#cloudProcess').is_visible()
        assert '照片仍保留' in page.locator('.cp-retention').inner_text()
        assert page.locator('[data-action=retry]').inner_text()=='重新检查资源'
        page.locator('[data-action=copy]').click()
        clipboard=page.evaluate('navigator.clipboard.readText()')
        assert 'quota_memory' in clipboard and 'data:image/' not in clipboard
        page.screenshot(path=str(args.output/'failure-mobile.png'),full_page=True)
        page.set_viewport_size({'width':1280,'height':980});page.screenshot(path=str(args.output/'failure-desktop.png'))
        report['checks'].append('Failure preserved with photo, recovery action and image-free diagnosis')
        count=len(requests);scenario.update(outcome=None,phase='platform_queue')
        page.locator('[data-action=retry]').click();page.wait_for_function('document.querySelector("[data-action=retry]").textContent==="重试本次照片"')
        assert len(requests)==count,'Checking availability must not submit GPU work'
        page.locator('[data-action=retry]').click()
        page.wait_for_function('document.querySelector("#cloudProcess").dataset.active==="true"')
        page.locator('[data-action=cancel]').click()
        page.wait_for_function('document.querySelector(".cp-title").textContent.includes("取消")')
        assert page.evaluate('!!S.original')
        page.wait_for_timeout(700)
        assert any('/api/cloud/requests/' in x for x in clears)
        report['checks'].append('Status check does not resubmit, explicit retry and cancel retain photo')
        scenario.update(outcome=None,phase='loading_model');page.locator('[data-action=retry]').click()
        page.wait_for_function('document.querySelector(".cp-title").textContent.includes("加载")')
        scenario['phase']='aligning'
        page.wait_for_function('document.querySelector(".cp-title").textContent.includes("对齐")')
        report['checks'].append('Model loading and face-alignment are separate reported stages')
        scenario['outcome']='success'
        for _ in range(80):
            page.wait_for_timeout(300)
            if page.locator('#s-input').is_visible():page.locator('#bContinue').click()
            if page.evaluate('S.results.size===8 && !S.generating'):break
        assert page.evaluate('S.results.size===8 && !S.generating')
        report['checks'].append('Eight ages complete through existing asynchronous bridge')
        page.locator('#bInfo').click()
        page.get_by_role('button',name='查看服务状态',exact=True).click()
        assert page.locator('.cloud-status-dialog').is_visible()
        page.screenshot(path=str(args.output/'completed-dialog.png'))
        assert len(page.locator('.cp-age[data-status=done]').all())==8
        page.locator('.cp-dialog-close').click()
        assert not page.locator('#cloudProcess').is_visible()
        if args.experience=='upload':
            page.locator('#pageDots button').nth(1).click()
            with page.expect_download() as event:page.locator('#bNativeSave').click()
            event.value.save_as(args.output/'native-fixture.png')
            with Image.open(args.output/'native-fixture.png') as image:assert image.size==(1024,1024)
        page.locator('#bInfo').click();page.locator('#bReset').click()
        if page.locator('#clearDialog').is_visible():page.locator('#bClearConfirm').click()
        page.wait_for_function('!AgeMirrorAPI.state.session && !S.original && S.results.size===0')
        assert not page.locator('#cloudProcess').is_visible()
        report['checks'].append('Completed ages, output PNG and clearing remain functional')
        # A resource failure during one age must not enqueue the remaining seven.
        before=sum(op=='transform' for op,_ in requests)
        scenario.update(outcome='success',fail_transform=True)
        page.locator('#file').set_input_files(str(args.photo))
        for _ in range(80):
            page.wait_for_timeout(200)
            if page.locator('#s-input').is_visible():page.locator('#bContinue').click()
            if page.evaluate('S.tasks.size===8 && !S.generating && [...S.tasks.values()].some(t=>t.state==="failed")'):break
        assert sum(op=='transform' for op,_ in requests)-before==1
        assert page.evaluate('[...S.tasks.values()].filter(t=>t.state==="cancelled").length')==7
        assert page.locator('#cloudProcess').is_visible()
        assert '配额不足' in page.locator('.cp-title').inner_text()
        report['checks'].append('A compute failure stops the remaining seven age requests')

        report['experience']=args.experience;report['camera_fixture']=args.camera
        report['errors']=errors;assert not errors,errors
        report['passed']=True;(args.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
        browser.close();print(json.dumps(report,ensure_ascii=False))

if __name__=='__main__':main()
