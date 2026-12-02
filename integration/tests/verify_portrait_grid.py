"""Actual-browser portrait grid acceptance against a running e4e backend.

Requires a source-authorized landscape photo; no API mocking or new GPU job.
"""
import argparse
import json
from pathlib import Path
import struct
from urllib.parse import quote
from playwright.sync_api import sync_playwright

SCALES=[-10,-5,-2.5,0,2.5,5,7.5,10]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url',default='http://127.0.0.1:65512')
    parser.add_argument('--photo',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path='/tmp/face-age-chrome/chrome',args=['--no-sandbox','--disable-dev-shm-usage'])
        page=browser.new_page(viewport={'width':1440,'height':1050},accept_downloads=True)
        errors=[];requests=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.on('request',lambda r:requests.append(r.post_data_json) if r.url.endswith('/api/transform') and r.method=='POST' else None)
        page.goto(args.url+'/'+quote('人脸年龄变换原型_v5.html')+'?mode=live&experience=mirror&editor=e4e',wait_until='domcontentloaded')
        page.wait_for_function('AgeMirrorAPI.state.ready')
        kind=page.evaluate('AgeMirrorAdapters.control.kind')
        targets=page.evaluate('AgeMirrorAdapters.control.defaults')
        field='target_scale' if kind=='strength' else 'target_age'
        page.locator('#file').set_input_files(str(args.photo.resolve()))
        for _ in range(4):
            page.wait_for_function("S.state==='s-grid'||S.state==='s-input'||(S.state==='s-select'&&!document.querySelector('#bSelectConfirm').disabled)",timeout=120000)
            state=page.evaluate('S.state')
            if state=='s-grid':break
            page.locator('#bSelectConfirm' if state=='s-select' else '#bContinue').click()
        page.wait_for_function("S.state==='s-grid'&&S.results.size===8&&!S.generating",timeout=90000)
        assert page.evaluate('S.targets')==targets
        assert [r[field] for r in requests]==targets,requests
        assert all(('target_age' if kind=='strength' else 'target_scale') not in r for r in requests)
        source=page.evaluate('({size:[S.original.width,S.original.height],page:[S.pages[0].image.width,S.pages[0].image.height]})')
        assert source['size'][0]>source['size'][1],source
        page.locator('#bNineGrid').click()
        page.wait_for_function("document.querySelectorAll('#overviewGrid .in').length===9&&!!overviewTimer")
        assert page.locator('#overviewGrid [data-generated="true"]').count()==8
        assert page.locator('#overviewGrid .is-empty').count()==0
        assert page.locator('#overviewGrid .overview-card').nth(4).get_attribute('data-target')=='source'
        assert page.evaluate("[...document.querySelectorAll('#overviewGrid canvas')].every(c=>c.width===1024&&c.height===1024)")
        # Every tile is exactly its aligned source/native output, never a landscape pasteback.
        assert page.evaluate('''()=>[...document.querySelectorAll('#overviewGrid .overview-card')].every(card=>{
            const key=card.dataset.target,expected=key==='source'?S.referenceFace:resultImage(Number(key));
            const actual=card.querySelector('canvas');const a=actual.getContext('2d').getImageData(0,0,actual.width,actual.height).data;
            const b=expected.getContext('2d').getImageData(0,0,expected.width,expected.height).data;
            return a.length===b.length&&a.every((v,i)=>v===b[i]);
        })''')
        if kind=='target_age':
            assert '强度' not in page.locator('#s-overview').inner_text()
            assert page.evaluate("[...document.querySelectorAll('#overviewGrid [data-generated=\"true\"]')].every(card=>card.querySelector('strong').textContent===`${card.dataset.target} 岁`&&card.querySelector('small').textContent==='目标年龄')")
        page.locator('#bOverviewPlay').click()
        layouts=[]
        for w,h in [(1600,900),(1440,1050),(1080,1920),(720,2560),(390,844),(320,568)]:
            page.set_viewport_size({'width':w,'height':h});page.wait_for_timeout(100)
            r=page.evaluate('''()=>{const rect=el=>{const r=el.getBoundingClientRect();return {x:r.x,y:r.y,w:r.width,h:r.height,bottom:r.bottom};};
                return {overflow:document.documentElement.scrollWidth>innerWidth,grid:rect(document.querySelector('#overviewGrid')),
                    cards:[...document.querySelectorAll('#overviewGrid .overview-card')].map(rect),
                    buttons:['bOverviewBack','bOverviewPlay','bOverviewSave'].map(id=>{const e=document.getElementById(id),r=rect(e),hit=document.elementFromPoint(r.x+r.w/2,r.y+r.h/2);return {id,...r,hit:!!hit&&(hit===e||e.contains(hit))};})};}''')
            page.screenshot(path=str(out/f'grid-{w}x{h}.png'),full_page=True)
            assert not r['overflow'] and all(abs(c['w']-c['h'])<2 for c in r['cards']),(w,h,r)
            assert all(c['hit'] and c['bottom']<=h for c in r['buttons']),(w,h,r)
            layouts.append({'width':w,'height':h,**r})
        page.set_viewport_size({'width':1440,'height':1050})
        with page.expect_download() as d:page.locator('#bOverviewSave').click()
        target=out/'nine-grid-export.png';d.value.save_as(target)
        size=struct.unpack('>II',target.read_bytes()[16:24]);assert size==(3264,3408),size
        inspect=targets[2]
        page.locator(f'#overviewGrid [data-target="{inspect}"]').click()
        assert page.locator('#s-detail').is_visible()
        assert str(inspect) in page.locator('#lblB').text_content()
        with page.expect_download() as d:page.locator('#bDetailNativeSave').click()
        native=out/'native-selected.png';d.value.save_as(native)
        assert struct.unpack('>II',native.read_bytes()[16:24])==(1024,1024)
        page.locator('#detailColorView [data-color-view="preserved"]').click()
        page.locator('#detailColorView [data-color-view="raw"]').click()
        page.locator('#bBack').click();assert page.locator('#s-overview').is_visible()
        page.locator('#bOverviewBack').click();assert page.locator('#s-grid').is_visible()
        page.evaluate('stopPlay()')
        # Phone view uses the same face-first grid and all eight real outputs.
        page.locator('#bInfo').click();page.locator('#experienceMode').select_option('phone');page.locator('#bInfoClose').click()
        page.locator('#bNineGrid').click();page.wait_for_timeout(100)
        assert page.locator('#overviewGrid [data-generated="true"]').count()==8
        page.set_viewport_size({'width':390,'height':844})
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        page.screenshot(path=str(out/'phone-grid.png'),full_page=True)
        page.locator('#bOverviewBack').click()
        page.locator('#bInfo').click();page.locator('#bReset').click();page.locator('#bClearConfirm').click()
        page.wait_for_function('S.original===null&&S.results.size===0&&!AgeMirrorAPI.state.session')
        assert page.evaluate('!overviewTimer&&!S.autoTimer&&!S.stream')
        assert not errors,errors
        browser.close()
    result=dict(passed=True,actual_inference_requests=8,control=kind,targets=targets,native_tiles_pixel_exact=True,source=source,
                generated_tiles=8,center_source=1,empty_tiles=0,layouts=layouts,export_size=list(size),native_download=[1024,1024],
                compare_color_return=True,phone_view=True,clear=True,errors=errors,new_gpu_jobs=0)
    (out/'browser.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='layouts'},ensure_ascii=False))


if __name__=='__main__':main()
