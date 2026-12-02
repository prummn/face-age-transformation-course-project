"""Real e4e camera acceptance with a client stall on the final response.

Uses an authorized prerecorded portrait as Chromium's camera and the running
production API. No API mocking, model substitution, or GPU allocation occurs.
"""
import argparse
import json
from pathlib import Path
from urllib.parse import quote

from playwright.sync_api import sync_playwright

SCALES = [-10, -5, -2.5, 0, 2.5, 5, 7.5, 10]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:65512')
    parser.add_argument('--fixture', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--control',choices=['strength','target_age'],default='strength')
    parser.add_argument('--stall-ms', type=int, default=1600)
    parser.add_argument('--hold-seconds', type=float, default=12)
    args = parser.parse_args()
    assert args.fixture.is_file() and 1200 < args.stall_ms < 4000 and args.hold_seconds >= 6
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    report = {'passed': False, 'new_gpu_jobs': 0, 'stall_ms': args.stall_ms,
              'hold_seconds': args.hold_seconds, 'input': 'Authorized prerecorded portrait as camera; actual e4e API.',
              'physical_camera_or_hand_accuracy_claim': False, 'errors': [], 'requests': [], 'deletes': [], 'samples': []}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path='/tmp/face-age-chrome/chrome', args=[
            '--no-sandbox', '--disable-dev-shm-usage', '--use-fake-device-for-media-stream',
            '--use-fake-ui-for-media-stream', '--use-file-for-fake-video-capture=' + str(args.fixture.resolve())])
        context = browser.new_context(viewport={'width':1280, 'height':960}, permissions=['camera'])
        page = context.new_page()
        page.on('pageerror', lambda error: report['errors'].append(str(error)))
        page.on('request', lambda request: report['requests'].append(request.post_data_json)
                if request.url.endswith('/api/transform') and request.method == 'POST' else None)
        page.on('response', lambda response: report['deletes'].append(response.status)
                if '/api/sessions/' in response.url and response.request.method == 'DELETE' else None)
        # A modest UI pause reproduces slow decoding/composition on the user's
        # computer. The actual final GAN response and pixels are passed through.
        page.add_init_script('''window.__completionViews=[];window.__completionStalled=false;
            const originalFetch=window.fetch;window.fetch=async(...args)=>{
                const response=await originalFetch(...args);
                if(String(args[0]).endsWith('/api/transform')&&(JSON.parse(args[1]?.body||'{}').target_scale===10||JSON.parse(args[1]?.body||'{}').target_age===75)&&!window.__completionStalled){
                    window.__completionStalled=true;const until=performance.now()+STALL;
                    while(performance.now()<until){}
                }return response;
            };
            document.addEventListener('DOMContentLoaded',()=>new MutationObserver(()=>{
                window.__completionViews.push({time:performance.now(),view:document.body.dataset.view});
            }).observe(document.body,{attributes:true,attributeFilter:['data-view']}));
        '''.replace('STALL', str(args.stall_ms)))
        snapshot = '''()=>({time:performance.now(),state:S.state,results:S.results.size,pages:S.pages.length,
            generating:S.generating,selected:F.selectedId,visible:F.faces.map(face=>face.id),
            lastSeenAgo:performance.now()-F.lastSeen,session:!!AgeMirrorAPI.state.session})'''
        try:
            page.goto(args.url.rstrip('/') + '/' + quote('人脸年龄变换原型_v5.html') +
                      ('?mode=live&experience=mirror&editor='+('e4e_age' if args.control=='target_age' else 'e4e')), wait_until='domcontentloaded')
            page.wait_for_function('AgeMirrorAPI.state.ready', timeout=30000)
            if not page.evaluate('!!S.stream') and page.locator('#bStartCamera').is_visible():
                page.locator('#bStartCamera').click()
            page.wait_for_function("S.state==='s-grid'||S.state==='s-input'", timeout=120000)
            if page.evaluate("S.state==='s-input'"):
                page.locator('#bContinue').click()
            page.wait_for_function("S.state==='s-grid'&&S.results.size===8&&!S.generating", timeout=120000)
            assert page.evaluate('window.__completionStalled')
            assert [request['target_scale' if args.control=='strength' else 'target_age'] for request in report['requests']] == (SCALES if args.control=='strength' else [5,10,20,30,40,50,60,75])
            subject = page.evaluate('S.staticSelected')
            for _ in range(int(args.hold_seconds * 2)):
                page.wait_for_timeout(500)
                state = page.evaluate(snapshot)
                report['samples'].append(state)
                assert state['state'] == 's-grid' and state['results'] == 8 and state['pages'] == 9, state
                assert state['selected'] == subject and subject in state['visible'], state
            page.screenshot(path=str(out/'stable-result.png'), full_page=True)
            page.locator('#bNineGrid').click()
            page.wait_for_function("document.querySelectorAll('#overviewGrid .in').length===9")
            assert page.locator('#overviewGrid [data-generated="true"]').count() == 8
            assert page.locator('#overviewGrid .is-empty').count() == 0
            page.screenshot(path=str(out/'complete-grid.png'), full_page=True)
            page.locator('#bOverviewBack').click()
            # Deliberately remove detections to check the genuine five-second
            # absence rule after result viewing; never change the GAN outputs.
            page.evaluate('''window.__originalDetect=detectFaces;detectFaces=()=>[];
                F.lastSeen=performance.now();F.lastTick=0;F.lastVideoTime=-1;''')
            page.wait_for_timeout(3500)
            assert page.evaluate("S.state==='s-grid'&&S.results.size===8")
            page.wait_for_function("S.state==='s-mirror'&&S.original===null&&S.results.size===0&&!AgeMirrorAPI.state.session", timeout=4000)
            page.wait_for_timeout(300)
            assert report['deletes'] and all(status == 200 for status in report['deletes'])
            assert not report['errors'], report['errors']
            report.update(passed=True, generated_results=8, grid_cells=9, early_reset=False,
                          lost_face_five_second_clear=True, no_repeated_generation=True)
        finally:
            report['views'] = page.evaluate('window.__completionViews||[]')
            report['last_state'] = page.evaluate(snapshot)
            page.evaluate('toWaiting()')
            browser.close()
            (out/'completion.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({key:value for key,value in report.items() if key not in ['samples','requests','views']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
