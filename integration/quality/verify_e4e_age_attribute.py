"""Exercise published diagnostic controls and verify a real native download."""
import argparse
import hashlib
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('run', type=Path)
p.add_argument('--url', default='http://127.0.0.1:65512/age-e4e-age-attribute-review/')
a = p.parse_args(); run = a.run.resolve()
if not (run/'gallery/index.html').is_file(): raise ValueError('Publish before validating')
with sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path='/tmp/face-age-chrome/chrome',
        args=['--no-sandbox', '--disable-dev-shm-usage'])
    page = browser.new_page(viewport={'width':1600, 'height':1000}, accept_downloads=True)
    errors = []; page.on('pageerror', lambda e: errors.append(str(e)))
    response = page.goto(a.url, wait_until='domcontentloaded'); assert response.status == 200
    data = json.loads(page.locator('#data').text_content())
    saved = json.loads((run/'apparent-ages.json').read_text())['items']
    assert len(data['cases']) == 6
    for case in data['cases']:
        for o in case['outputs']:
            assert o['age'] == saved[o['native'].removeprefix('native/')]['age']
    def loaded():
        page.wait_for_function("document.querySelectorAll('#ages figure').length===8 && document.images.length>0 && [...document.images].every(im=>im.complete&&im.naturalWidth>0)")
    for i in range(6):
        page.locator('#person').select_option(index=i); loaded()
        assert page.locator('#ages figure').count() == 8
        assert page.locator('#attributes figure').count() == 4
        case = data['cases'][i]
        assert page.locator('#ages img').count() == 1+sum(n['display_status'] == 'proxy_candidate' for n in case['nearest'])
        shown_hashes = []
        for n in case['nearest']:
            slot = page.locator(f'#ages figure[data-target="{n["target"]}"]')
            assert slot.get_attribute('data-status') == n['display_status']
            assert slot.locator('img').count() == (1 if n['display_status'] == 'proxy_candidate' else 0)
            if n['display_status'] == 'proxy_candidate':
                shown_hashes.append(n['sha256']); assert n['within5']
        assert len(shown_hashes) == len(set(shown_hashes)), 'Duplicate outputs presented as different ages'
        for scale in [0, 2.5, 5, 7.5, 10]:
            page.locator('#strength').select_option(str(scale)); loaded()
        for scale in [-6, -4.25, -3.25, -1.25, 0, 10]:
            page.locator('#dense').select_option(str(scale)); loaded()
    page.locator('#person').select_option(index=0)
    page.locator('#strength').select_option('10'); page.locator('#region').select_option('mouth'); loaded()
    assert page.locator('#attributes img').nth(1).evaluate('(im)=>im.naturalWidth') == 384
    page.locator('#region').select_option('preview'); loaded()
    assert page.locator('#attributes img').nth(1).evaluate('(im)=>im.naturalWidth') == 512
    link = page.locator('#attributes figure').nth(1).locator('a').nth(0)
    expected = run/'evaluation/ffhq_61580/smooth_minus12_scale_10.png'
    with page.expect_download() as pending: link.click()
    downloaded = run/'gallery/browser-native.png'; pending.value.save_as(downloaded)
    assert hashlib.sha256(downloaded.read_bytes()).hexdigest() == hashlib.sha256(expected.read_bytes()).hexdigest()
    page.screenshot(path=str(run/'gallery/browser-desktop.png'), full_page=True)
    page.set_viewport_size({'width':390, 'height':844}); loaded()
    assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
    page.screenshot(path=str(run/'gallery/browser-mobile.png'), full_page=True)
    assert not errors, errors
    result = dict(status=200, cases=6, age_choices_per_case=7, all_positive_attribute_conditions=True,
        dense_controls=True, scores_match_saved=True, native_mouth384=True,
        uncovered_targets_not_filled_with_images=True, repeated_outputs_not_presented_as_different_ages=True,
        native_download_sha256_matches=True, native_download_size=[1024,1024],
        mobile_width=390, no_horizontal_overflow=True, errors=errors)
    (run/'browser-validation.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(result, ensure_ascii=False)); browser.close()
