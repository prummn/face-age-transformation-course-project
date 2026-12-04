"""Release validation must finish before any GitHub write is attempted."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import publish_client_preview as publish

class PublishPreviewTests(unittest.TestCase):
    def setUp(self):
        self.folder=tempfile.TemporaryDirectory();self.root=Path(self.folder.name)
        self.commit='a'*40
        self.argv=['publisher','--artifacts',str(self.root),'--commit',self.commit,'--tag','test-preview','--notes','notes.md']
        for platform in publish.PLATFORMS:
            folder=self.root/platform;folder.mkdir()
            artifact=folder/(platform+'.zip');artifact.write_bytes(platform.encode())
            sha=hashlib.sha256(artifact.read_bytes()).hexdigest()
            info=dict(platform=platform,artifact=artifact.name,commit=self.commit,sha256=sha,size_bytes=artifact.stat().st_size,executable_help_tested=platform!='android')
            (folder/(platform+'.build.json')).write_text(json.dumps(info),encoding='utf-8')
            (folder/(artifact.name+'.sha256')).write_text(sha+'  '+artifact.name+'\n',encoding='utf-8')
    def tearDown(self):self.folder.cleanup()
    def test_complete_set_checked_before_publish_without_clobber(self):
        with patch.object(sys,'argv',self.argv),patch.object(publish.subprocess,'run') as run:
            publish.main()
            args=run.call_args.args[0]
            self.assertEqual(args[:3],['gh','release','create'])
            self.assertIn('--prerelease',args);self.assertNotIn('--clobber',args)
            self.assertEqual(len((self.root/'SHA256SUMS.txt').read_text().splitlines()),5)
    def test_corrupt_artifact_never_publishes(self):
        next(self.root.rglob('*.zip')).write_bytes(b'bad')
        with patch.object(sys,'argv',self.argv),patch.object(publish.subprocess,'run') as run:
            with self.assertRaises(ValueError):publish.main()
            run.assert_not_called()
    def test_wrong_source_commit_never_publishes(self):
        manifest=next(self.root.rglob('*.build.json'));info=json.loads(manifest.read_text());info['commit']='b'*40;manifest.write_text(json.dumps(info))
        with patch.object(sys,'argv',self.argv),patch.object(publish.subprocess,'run') as run:
            with self.assertRaises(ValueError):publish.main()
            run.assert_not_called()

if __name__=='__main__':unittest.main()
