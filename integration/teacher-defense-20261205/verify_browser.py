"""Check slide fit, native-image navigation and downloads in Chromium."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

from playwright.sync_api import sync_playwright


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', default='http://127.0.0.1:18081/')
    parser.add_argument('--output', type=Path, default=Path('deployment/teacher-defense-redesign'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    errors, failed, layouts, galleries = [], [], [], []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path='/tmp/face-age-chrome/chrome', args=['--no-sandbox', '--disable-dev-shm-usage'])
        page = browser.new_page(viewport={'width': 1600, 'height': 900}, accept_downloads=True)
        page.on('pageerror', lambda e: errors.append(str(e)))
        page.on('response', lambda r: failed.append({'url': r.url, 'status': r.status}) if r.status >= 400 else None)
        page.goto(args.url, wait_until='networkidle')
        page.wait_for_selector('.candidate-grid .photo', state='attached')
        assert page.locator('.slide').count() == 15
        assert page.locator('details, summary, .card, .pill, .footer, .eyebrow').count() == 0
        assert [s.strip() for s in page.locator('.cover').inner_text().splitlines() if s.strip()] == ['时空镜', '人脸年龄变换']
        for width, height in [(1600, 900), (1366, 768), (1920, 1080)]:
            page.set_viewport_size({'width': width, 'height': height})
            page.keyboard.press('Home')
            for i in range(15):
                page.wait_for_function("[...document.querySelector('.slide.active').querySelectorAll('img')].every(i=>i.complete&&i.naturalWidth>0)")
                report = page.evaluate('''() => {
                    const s=document.querySelector('.slide.active'), r=s.getBoundingClientRect();
                    const bad=[...s.querySelectorAll('h2,h3,p,dt,dd,td,th,.row-label,.column-label,.photo,img')].filter(e=>{
                      const x=e.getBoundingClientRect(); return x.left<r.left-1||x.right>r.right+1||x.top<r.top-1||x.bottom>r.bottom+1;
                    }).map(e=>({tag:e.tagName,text:e.innerText?.slice(0,45),rect:e.getBoundingClientRect().toJSON()}));
                    return {title:s.dataset.title,bad};
                }''')
                layouts.append({'viewport': [width, height], 'slide': i + 1, **report})
                if report['bad']:
                    print('LAYOUT', json.dumps(layouts[-1], ensure_ascii=False), flush=True)
                if width == 1600 and i in [0, 2, 4, 7, 8, 9, 12, 14]:
                    page.screenshot(path=str(args.output / f'slide-{i+1:02d}.png'))
                page.keyboard.press('ArrowRight')
        page.set_viewport_size({'width': 1600, 'height': 900})
        for slide_number in [4, 5, 7, 8, 10, 11, 12]:
            page.goto(args.url + '#' + str(slide_number), wait_until='networkidle')
            grid = page.locator('.slide.active')
            count = grid.locator('.photo').count()
            sources = grid.locator('.photo img').evaluate_all('(imgs)=>imgs.map(i=>i.alt)')
            grid.locator('.photo').first.click()
            page.wait_for_function("document.querySelector('#viewer-image').complete&&document.querySelector('#viewer-image').naturalWidth===1024")
            initial_hash = page.evaluate('location.hash')
            for i in range(count):
                assert page.locator('#image-label').inner_text() == sources[i]
                page.wait_for_function("document.querySelector('#viewer-image').complete&&document.querySelector('#viewer-image').naturalWidth===1024")
                assert page.locator('#viewer-image').get_attribute('src').endswith('.png')
                assert page.evaluate('location.hash') == initial_hash
                page.keyboard.press('ArrowRight')
            assert page.locator('#image-label').inner_text() == sources[0]
            page.keyboard.press('ArrowDown')
            assert page.locator('#image-viewer').get_attribute('data-row') == ('1' if slide_number != 4 else '0')
            page.keyboard.press('ArrowUp')
            assert page.locator('#image-viewer').get_attribute('data-row') == '0'
            if slide_number == 10:
                page.wait_for_function("document.querySelector('#viewer-image').complete&&document.querySelector('#viewer-image').naturalWidth===1024")
                with page.expect_download() as info:
                    page.locator('#download-native').click()
                path = args.output / 'native-download.png'
                info.value.save_as(path)
                assert struct.unpack('>II', path.read_bytes()[16:24]) == (1024, 1024)
                manifest = json.loads((Path(__file__).parent / 'image-sources.json').read_text())
                assert hashlib.sha256(path.read_bytes()).hexdigest() in {im['sha256'] for photo in manifest['photos'] for row in photo['rows'] for im in row['images']}
                page.screenshot(path=str(args.output / 'native-viewer.png'))
            page.keyboard.press('Escape')
            assert not page.locator('#image-viewer').is_visible()
            galleries.append({'slide': slide_number, 'photos': count, 'native_1024': True, 'keyboard': True})
        page.set_viewport_size({'width': 390, 'height': 844})
        page.goto(args.url + '#10', wait_until='networkidle')
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        page.locator('.slide.active .photo').first.click()
        page.wait_for_function("document.querySelector('#viewer-image').complete&&document.querySelector('#viewer-image').naturalWidth===1024")
        box = page.locator('#viewer-image').bounding_box()
        assert box['x'] >= 0 and box['x'] + box['width'] <= 391
        page.keyboard.press('ArrowDown')
        assert page.locator('#image-viewer').get_attribute('data-row') == '1'
        page.keyboard.press('Escape')
        page.screenshot(path=str(args.output / 'mobile.png'), full_page=True)
        browser.close()
    result = {'passed': not errors and not failed and not any(l['bad'] for l in layouts), 'layouts': layouts, 'galleries': galleries, 'errors': errors, 'http_failures': failed, 'gpu_jobs': 0}
    (args.output / 'report.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'layouts'}, ensure_ascii=False), flush=True)
    assert result['passed']


if __name__ == '__main__':
    main()
