"""Exercise every published numeric-age control and real native download."""
import argparse
import hashlib
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('run', type=Path)
p.add_argument('--url', default='http://127.0.0.1:65512/age-native-target-review/')
a = p.parse_args(); run = a.run.resolve()
if not (run/'gallery/index.html').is_file(): raise ValueError('Publish first')
with sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path='/tmp/face-age-chrome/chrome', args=['--no-sandbox', '--disable-dev-shm-usage'])
    page = browser.new_page(viewport={'width':1600, 'height':1000}, accept_downloads=True)
    errors = []; page.on('pageerror', lambda e: errors.append(str(e)))
    response = page.goto(a.url, wait_until='domcontentloaded'); assert response.status == 200
    saved = json.loads((run/'cpu-scores.json').read_text())['items']
    data = page.evaluate('data')
    assert len(data['cases']) == 6
    size = data['native_size']; conditions = data['conditions']; variants = data['variants']
    for c in data['cases']:
        for o in c['outputs']: assert o['age'] == saved[o['native']]['age']
    def loaded():
        page.locator('img').evaluate_all("imgs=>imgs.forEach(im=>im.loading='eager')")
        page.wait_for_function("document.images.length===data.cases.length*(data.conditions.length+1) && [...document.images].every(im=>im.complete&&im.naturalWidth===data.native_size&&im.naturalHeight===data.native_size)")
    for variant in variants:
        page.locator('#variant').select_option(variant); loaded()
        assert page.locator('#cases section').count() == 6
        for c, section in zip(data['cases'], page.locator('#cases section').all()):
            assert section.locator('figure').count() == len(conditions)+1
            for i, key in enumerate(conditions, start=1):
                expected = next(o for o in c['outputs'] if o['variant'] == variant and o['condition'] == key)
                assert section.locator('img').nth(i).get_attribute('src') == 'native/'+expected['native']
        page.locator('#color').check(); loaded()
        assert all('_color.png' in im.get_attribute('src') for section in page.locator('#cases section').all() for im in section.locator('img').all()[1:])
        page.locator('#color').uncheck(); loaded()
    page.locator('#variant').select_option(variants[0]); loaded()
    link = page.locator('#cases section').first.locator('figure').nth(2).locator('a[download]')
    expected = run/'evaluation'/next(o['native'] for o in data['cases'][0]['outputs'] if o['variant'] == variants[0] and o['condition'] == conditions[1])
    with page.expect_download() as pending: link.click()
    downloaded = run/'gallery/browser-native.png'; pending.value.save_as(downloaded)
    assert hashlib.sha256(downloaded.read_bytes()).hexdigest() == hashlib.sha256(expected.read_bytes()).hexdigest()
    page.screenshot(path=str(run/'gallery/browser-desktop.png'), full_page=True)
    page.set_viewport_size({'width':390, 'height':844}); loaded()
    assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
    page.screenshot(path=str(run/'gallery/browser-mobile.png'), full_page=True)
    assert not errors, errors
    result = dict(status=200, cases=6, variants=len(variants), target_conditions=[int(k) for k in conditions if k != 'same'], same_age_control=True,
        scores_match_saved=True, every_card_matches_direct_target_output=True, raw_color_toggle=True,
        all_displayed_native_png_size=[size,size], native_download_sha256_matches=True,
        mobile_width=390, no_document_horizontal_overflow=True, errors=errors)
    (run/'browser-validation.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(result, ensure_ascii=False)); browser.close()
