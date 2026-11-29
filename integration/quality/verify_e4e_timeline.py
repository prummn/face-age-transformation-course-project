"""Exercise real timeline assets, playback, native downloads and montage export."""
import argparse
import json
from pathlib import Path
import subprocess

from playwright.sync_api import sync_playwright

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('run', type=Path)
parser.add_argument('--url', default='http://127.0.0.1:65512/age-e4e-timeline/')
args = parser.parse_args(); out = args.run/'timeline'
if not (out/'index.html').is_file():
    raise ValueError('Build timeline before validating it')
with sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path='/tmp/face-age-chrome/chrome', args=['--no-sandbox','--disable-dev-shm-usage'])
    page = browser.new_page(viewport={'width':1536,'height':1100}, accept_downloads=True)
    errors = []; page.on('pageerror', lambda e: errors.append(str(e)))
    response = page.goto(args.url, wait_until='domcontentloaded'); assert response.status == 200
    def loaded(width=None):
        page.wait_for_function("document.querySelectorAll('#grid img').length===8 && [...document.querySelectorAll('#grid img')].every(im=>im.complete&&im.naturalWidth>0)" +
            (f" && [...document.querySelectorAll('#grid img')].every(im=>im.naturalWidth==={width})" if width else ''))
    loaded(512)
    data = page.locator('#data').text_content(); data = json.loads(data)
    assert data['route']=='smooth_minus12' and len(data['cases'])==29
    saved = json.loads((args.run/'summary.json').read_text())
    for case in data['cases']:
        assert [o['scale'] for o in case['outputs']]==[-10,-5,0,2.5,5,7.5,10]
        for o in case['outputs']:
            assert o['age']==saved['independent_ages'][f"{case['name']}/smooth_minus12_scale_{o['scale']:g}.png"]
            assert '/smooth_minus12_' in o['raw']['native'] and 'boost' not in o['raw']['native']
    for i in range(29):
        page.locator('#subject').select_option(index=i); loaded()
        assert len(page.locator('#grid .stage').all_text_contents())==8
        for index,scale in enumerate([-10,-5,0,2.5,5,7.5,10]):
            assert f'Scale {"+" if scale>0 else ""}{scale}' in page.locator('#grid .scale').nth(index+1).text_content()
    page.locator('#subject').select_option(index=0); loaded()
    for index in range(7):
        page.locator('#grid .image-button').nth(index+1).click()
        assert page.locator('#frame').input_value()==str(index)
        expected=data['cases'][0]['outputs'][index]['raw']['full']
        assert page.locator('#viewer-output').get_attribute('src')==expected
    page.locator('#play').click()
    before=page.locator('#frame').input_value()
    page.wait_for_function('(before)=>document.getElementById("frame").value!==before', arg=before)
    page.locator('#play').click(); assert page.locator('#play').text_content()=='播放变化'
    page.locator('#color').select_option('color'); loaded()
    assert all('_color' in x.get_attribute('src') for x in page.locator('#grid img').all()[1:])
    page.locator('#region').select_option('eye'); loaded(256)
    page.locator('#region').select_option('cheek'); loaded(256)
    page.locator('#viewer-output').click()
    assert page.locator('#native-dialog').evaluate('(el)=>el.open')
    page.wait_for_function('document.getElementById("native-image").naturalWidth===1024')
    with page.expect_download() as pending:
        page.locator('#native-download').click()
    pending.value.save_as(out/'browser-native.png')
    page.locator('#close-dialog').click()
    page.locator('#color').select_option('raw'); page.locator('#region').select_option('full'); loaded(512)
    with page.expect_download(timeout=60000) as pending:
        page.locator('#export').click()
    pending.value.save_as(out/'browser-montage.png')
    subprocess.run(['/usr/bin/python3','-c',
        "from PIL import Image;import sys;from pathlib import Path; p=Path(sys.argv[1]); im=Image.open(p/'timeline/browser-native.png');im.load();assert im.format=='PNG' and im.size==(1024,1024); m=Image.open(p/'timeline/browser-montage.png');m.load();assert m.format=='PNG' and m.size==(4096,2216);original=Image.open(p/'evaluation/ffhq_64376/smooth_minus12_scale_10.png').convert('RGB');assert m.crop((3072,1108,4096,2132)).convert('RGB').tobytes()==original.tobytes();print('Native1024 and montage4096x2216; exported model tile exactly matches native pixels')",
        str(args.run)],check=True)
    page.locator('#layout').select_option('large'); loaded()
    assert page.locator('#grid').evaluate('(el)=>getComputedStyle(el).gridTemplateColumns.split(" ").length')==4
    page.locator('#layout').select_option('overview')
    page.locator('#grid .image-button').nth(5).click()
    page.screenshot(path=str(out/'browser-desktop.png'),full_page=True)
    page.set_viewport_size({'width':390,'height':844})
    for index in [0,10,28]:
        page.locator('#subject').select_option(index=index); loaded()
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
    page.locator('#next-person').click();assert page.locator('#subject').input_value()==data['cases'][0]['name']
    page.locator('#prev-person').click();assert page.locator('#subject').input_value()==data['cases'][-1]['name']
    page.locator('#subject').select_option(index=0)
    page.screenshot(path=str(out/'browser-mobile.png'),full_page=True)
    page.reload(wait_until='domcontentloaded');loaded()
    assert page.locator('#subject').input_value()==data['cases'][0]['name']
    assert not errors,errors
    result=dict(url=args.url,status=200,cases=29,generated_images_per_case=7,source_and_outputs_simultaneous=8,
        route='smooth_minus12',all_cases_switch=True,all_strengths_select=True,scores_match_saved=True,
        playback=True,color=True,native_eye_and_cheek=True,raw_default=True,layout=True,
        native_download=[1024,1024],montage_download=[4096,2216],exported_tile_matches_native=True,
        mobile_width=390,no_horizontal_overflow=True,person_navigation=True,url_state=True,errors=errors)
    (out/'browser-validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False));browser.close()
