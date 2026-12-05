"""Recover individual, verified 1024 PNGs and build separate display previews.

This script reads existing outputs only; it never loads model weights or runs
inference. Source metadata and hashes are retained outside the slides.
"""
import hashlib
import json
from pathlib import Path
import shutil

from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / 'deployment/teacher-brief-20261202'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    manifest = json.loads((SOURCE / 'manifest.json').read_text())
    expected = {v['sha256'] for v in manifest['source_outputs']}
    full_dir = HERE / 'assets/native'
    preview_dir = HERE / 'assets/faces'
    full_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)
    records, processed = [], {}
    for panel in manifest['panels']:
        rows = []
        for group in panel['native_rows']:
            images = []
            for entry in group['images']:
                source = SOURCE / entry
                if source.name not in processed:
                    # Source outputs use original names; the teacher bundle
                    # renamed verified files. Match the digest against its
                    # recorded source inventory instead of trusting a rename.
                    actual = digest(source)
                    assert actual in expected, source
                    with Image.open(source) as image:
                        image.load()
                        assert image.size == (1024, 1024) and image.format == 'PNG', source
                        preview = image.convert('RGB').resize((420, 420), Image.Resampling.LANCZOS)
                        thumb = preview_dir / (source.stem + '.webp')
                        preview.save(thumb, 'WEBP', quality=86, method=5)
                    target = full_dir / source.name
                    if not target.exists():
                        shutil.copyfile(source, target)
                    assert digest(target) == actual, target
                    processed[source.name] = {
                        'preview': 'assets/faces/' + thumb.name,
                        'full': 'assets/native/' + target.name,
                        'sha256': actual,
                    }
                images.append(processed[source.name])
            rows.append({'route': group['route'], 'images': images})
        records.append({'person': panel['name'], 'kind': panel['kind'],
                        'credit': panel['credit'], 'rows': rows})
    candidates = []
    for run_name, route, conditions, label in [
        ('sfe-20261127-110920', 'sfe_age', ['scale_-5', 'scale_0', 'scale_10'], 'SFE'),
        ('sfe-20261127-110920', 'e4e_age', ['scale_-5', 'scale_0', 'scale_10'], 'e4e'),
        ('agetrans-cpu-20261127-113329', 'agetrans', ['group_1', 'group_5', 'group_9'], 'AgeTransGAN'),
    ]:
        run = ROOT / 'deployment/training-runs' / run_name
        report = json.loads((run / 'evaluation/report.json').read_text())
        entries = []
        for condition in conditions:
            item = next(o for o in report['outputs'] if o['name'] == 'ffhq_64376' and o['route'] == route and o['condition'] == condition)
            source = run / 'evaluation' / item['native']
            name = f'ffhq_64376_{route}_{condition}.png'
            assert digest(source) == item['sha256'], source
            dest = full_dir / name
            shutil.copyfile(source, dest)
            with Image.open(source) as image:
                image.load()
                assert image.format == 'PNG' and image.size == (1024, 1024)
                thumb = preview_dir / (Path(name).stem + '.webp')
                image.convert('RGB').resize((420, 420), Image.Resampling.LANCZOS).save(thumb, 'WEBP', quality=86, method=5)
            entries.append({'preview': 'assets/faces/' + thumb.name,
                            'full': 'assets/native/' + name, 'sha256': item['sha256'], 'condition': condition})
        candidates.append({'route': label, 'images': entries})
    (HERE / 'faces.js').write_text('window.DEFENSE_FACES = ' + json.dumps(records, ensure_ascii=False, separators=(',', ':')) + ';\nwindow.DEFENSE_CANDIDATES = ' + json.dumps(candidates, ensure_ascii=False, separators=(',', ':')) + ';\n')
    (HERE / 'image-sources.json').write_text(json.dumps({
        'original_bundle': str(SOURCE.relative_to(ROOT)),
        'native_size': [1024, 1024], 'native_format': 'PNG',
        'derivative_license': 'CC BY-NC-SA 4.0',
        'photos': records, 'candidates': candidates,
        'unique_native_images': len(processed) + sum(len(c['images']) for c in candidates),
    }, ensure_ascii=False, indent=2) + '\n')
    print(f'{len(processed) + sum(len(c["images"]) for c in candidates)} native PNGs verified; separate previews ready')


if __name__ == '__main__':
    main()
