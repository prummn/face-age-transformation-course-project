"""Handoff configuration checks: relocation, image hashes and collision handling."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from restore_current_demo import configure


class CurrentDeliveryTests(unittest.TestCase):
    def test_relocate_split_and_preserve_conflict(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);photo=root/'data/face.png';photo.parent.mkdir();photo.write_bytes(b'fixed bytes')
            row={}
            for field,key in [('image_path','sha256'),('reference_path','reference_sha256'),('reference512_path','reference512_sha256')]:
                row[field]='data/face.png';row[key]=hashlib.sha256(photo.read_bytes()).hexdigest()
            (root/'split.json').write_text(json.dumps([row]))
            manifest=dict(portable_splits=[dict(source='split.json',destination='resolved.json')])
            configure(root,manifest,['data']);result=json.loads((root/'resolved.json').read_text())[0]
            self.assertEqual(result['reference_path'],str(photo))
            configure(root,manifest,['data'])
            (root/'resolved.json').write_text('other result')
            with self.assertRaises(ValueError):configure(root,manifest,['data'])
            self.assertEqual((root/'resolved.json').read_text(),'other result')

    def test_tampered_split_photo_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'face.png').write_bytes(b'changed')
            row=dict(image_path='face.png',sha256='0'*64)
            (root/'split.json').write_text(json.dumps([row]))
            manifest=dict(portable_splits=[dict(source='split.json',destination='resolved.json')])
            with self.assertRaises(ValueError):configure(root,manifest,['data'])
            self.assertFalse((root/'resolved.json').exists())

    def test_gallery_relative_link_and_existing_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'saved').mkdir()
            manifest=dict(gallery_links=[dict(link='web/gallery',source='saved')])
            configure(root,manifest,['gallery']);link=root/'web/gallery'
            self.assertTrue(link.is_symlink());self.assertEqual(link.resolve(),(root/'saved').resolve())
            configure(root,manifest,['gallery']);link.unlink();link.mkdir()
            with self.assertRaises(ValueError):configure(root,manifest,['gallery'])
            self.assertTrue(link.is_dir())


if __name__=='__main__':unittest.main()
