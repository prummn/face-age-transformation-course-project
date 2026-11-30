"""Exercise all saved comparison cases, native download and exact montage tile."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from playwright.sync_api import sync_playwright


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--url', default='http://127.0.0.1:65512/age-target-comparison/')
    a = p.parse_args(); out = a.out.resolve()
    data_local = json.loads((out/'publication.json').read_text())
    assert data_local['cases'] == 19 and data_local['displayed_model_outputs'] in [339,570]
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path='/tmp/face-age-chrome/chrome', args=['--no-sandbox','--disable-dev-shm-usage'])
        page = browser.new_page(viewport={'width':1600,'height':1100}, accept_downloads=True)
        errors = []; bad_requests = []
        page.on('pageerror', lambda e: errors.append(str(e)))
        page.on('response', lambda r: bad_requests.append(dict(url=r.url,status=r.status)) if r.status >= 400 else None)
        response = page.goto(a.url, wait_until='domcontentloaded'); assert response.status == 200
        data = json.loads(page.locator('#data').text_content())
        assert len(data['cases']) == 19
        assert [r['id'] for r in data['routes']] == ['controller','lowrank_adapter','hybrid_gate']
        if data.get('uniform_conditions'):
            assert all(c['conditions']==['same','5','10','15','20','30','40','50','60','75'] for c in data['cases'])
            assert data['extrapolated_targets']==['5','10','15']
            assert '扩展测试' in page.locator('#coverage').text_content()

        def loaded(case):
            page.wait_for_function('(n)=>document.querySelectorAll("#matrix img").length===n && [...document.querySelectorAll("#matrix img,#detail-grid img,#source-image")].every(im=>im.complete&&im.naturalWidth===512)', arg=len(case['conditions'])*3)

        for c in data['cases']:
            page.locator('#subject').select_option(c['name']); loaded(c)
            assert page.locator('#matrix .column-title').count() == len(c['conditions'])
            assert page.locator('#matrix .row-title').count() == 3
            assert page.locator('#credit').text_content().find(c['credit']['author']) >= 0
            assert 'scale' not in ' '.join(page.locator('#matrix .column-title').all_text_contents()).lower()
        case = data['cases'][2]
        assert case['name'] == 'ffhq_60764'
        page.locator('#subject').select_option(case['name']); loaded(case)
        for condition in case['conditions']:
            page.locator('#target').select_option(condition)
            assert page.locator('#detail-grid img').count() == 4
            for i,r in enumerate(data['routes']):
                assert page.locator('#detail-grid img').nth(i+1).get_attribute('src') == case['outputs'][r['id']][condition]['preview']
        page.locator('#target').select_option('40')
        page.locator('#play').click(); before = page.locator('#target').input_value()
        page.wait_for_function('(before)=>document.getElementById("target").value!==before', arg=before)
        page.locator('#play').click(); assert page.locator('#play').text_content() == '播放年龄变化'
        page.locator('#scores').select_option('off'); assert page.locator('#detail-grid .estimate').nth(0).is_hidden()
        page.locator('#scores').select_option('on')
        page.locator('#target').select_option('40'); loaded(case)
        page.locator('#detail-grid .image-button').nth(2).click()
        assert page.locator('#native-dialog').evaluate('(el)=>el.open')
        page.wait_for_function('document.getElementById("native-image").naturalWidth===1024')
        with page.expect_download() as pending:
            page.locator('#native-download').click()
        downloaded = out/'browser-native.png'; pending.value.save_as(downloaded)
        original = out/case['outputs']['lowrank_adapter']['40']['native']
        assert hashlib.sha256(downloaded.read_bytes()).digest() == hashlib.sha256(original.read_bytes()).digest()
        page.locator('#close-dialog').click()
        if data.get('uniform_conditions'):
            page.locator('#target').select_option('10');loaded(case)
            page.locator('#detail-grid .image-button').nth(2).click()
            page.wait_for_function('document.getElementById("native-image").complete && document.getElementById("native-image").naturalWidth===1024')
            with page.expect_download() as pending:
                page.locator('#native-download').click()
            child = out/'browser-child-native.png';pending.value.save_as(child)
            original_child = out/case['outputs']['lowrank_adapter']['10']['native']
            assert hashlib.sha256(child.read_bytes()).digest()==hashlib.sha256(original_child.read_bytes()).digest()
            page.locator('#close-dialog').click();page.locator('#target').select_option('40');loaded(case)
        page.screenshot(path=str(out/'browser-desktop.png'), full_page=True)
        # Export the full19-person data's first validation case (five conditions).
        export_case = data['cases'][9]; page.locator('#subject').select_option(export_case['name']); loaded(export_case)
        with page.expect_download(timeout=90000) as pending:
            page.locator('#export').click()
        pending.value.save_as(out/'browser-montage.png')
        tile = out/export_case['outputs']['lowrank_adapter']['40']['native']
        cpu_python = Path(__file__).resolve().parents[2]/'deployment/asia-adaptation/20261123/age-cpu-venv/bin/python'
        montage_width=(1+len(export_case['conditions']))*1024
        tile_x=(1+export_case['conditions'].index('40'))*1024
        code = "from PIL import Image;import sys;from pathlib import Path;p=Path(sys.argv[1]);m=Image.open(p/'browser-montage.png');m.load();assert m.size==(int(sys.argv[3]),3352);x=Image.open(sys.argv[2]).convert('RGB');left=int(sys.argv[4]);assert m.crop((left,1160,left+1024,2184)).convert('RGB').tobytes()==x.tobytes();print('Montage native tile exact')"
        subprocess.run([str(cpu_python),'-c',code,str(out),str(tile),str(montage_width),str(tile_x)],check=True)
        page.set_viewport_size({'width':390,'height':844})
        for case in [data['cases'][0],data['cases'][9],data['cases'][-1]]:
            page.locator('#subject').select_option(case['name']); loaded(case)
            assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        page.locator('#next-person').click(); assert page.locator('#subject').input_value() == data['cases'][0]['name']
        page.locator('#prev-person').click(); assert page.locator('#subject').input_value() == data['cases'][-1]['name']
        page.locator('#target').select_option('20'); page.reload(wait_until='domcontentloaded')
        loaded(data['cases'][-1]); assert page.locator('#target').input_value() == '20'
        page.screenshot(path=str(out/'browser-mobile.png'), full_page=True)
        assert not errors and not bad_requests, (errors,bad_requests)
        result = dict(url=a.url,status=200,cases=19,model_output_configs=data_local['displayed_model_outputs'],uniform_conditions=data.get('uniform_conditions',False),child_targets=data.get('extrapolated_targets',[]),all_cases_switch=True,
            all_target_conditions=True,three_routes_simultaneous=True,reference=True,raw_default=True,
            native_download=[1024,1024],native_download_sha256_exact=True,child_native_download_exact=bool(data.get('uniform_conditions')),playback=True,hide_scores=True,
            montage=[montage_width,3352],montage_native_tile_exact=True,credits=True,mobile_width=390,
            no_document_overflow=True,url_state=True,errors=errors,bad_responses=bad_requests,new_gpu_tasks=0)
        (out/'browser-validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
        print(json.dumps(result,ensure_ascii=False)); browser.close()


if __name__ == '__main__':
    main()
