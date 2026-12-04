"""Reject incomplete, stale or corrupt product releases before publication."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import zipfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import product_launcher
import product_release as identity
import publish_product as release


class ProductReleaseTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.commit='a'*40
        self.config=identity.release_config();self.artifacts=self.root/'artifacts';self.artifacts.mkdir()
        for target in identity.PLATFORMS:
            folder=self.artifacts/target;folder.mkdir();path=folder/identity.artifact_name(target,self.config)
            if target=='linux-x64':
                with tarfile.open(path,'w:gz') as t:
                    for name in ['shikongjing','使用说明.txt','时空镜.desktop']:
                        item=tarfile.TarInfo('Shikongjing/'+name);item.size=3;item.mode=0o755;t.addfile(item,io.BytesIO(b'app'))
            else:
                with zipfile.ZipFile(path,'w') as z:
                    if target=='android':z.writestr('AndroidManifest.xml',b'manifest');z.writestr('classes.dex',b'https://api.prummn.site/')
                    elif target=='windows-x64':z.writestr('时空镜.exe',b'app');z.writestr('使用说明.txt',b'help')
                    else:z.writestr('时空镜.app/Contents/MacOS/shikongjing',b'app')
            info=dict(platform=target,artifact=path.name,version=self.config['version'],tag=self.config['tag'],
                      commit=self.commit,size_bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      entry='cloud_activation',signing='fixture')
            (folder/(path.name+'.build.json')).write_text(json.dumps(info))
    def tearDown(self):self.tmp.cleanup()
    def test_all_platforms_stage_together_and_only_user_files_are_public(self):
        out=self.root/'release';release.stage(self.artifacts,self.commit,out)
        manifest=json.loads((out/'release.json').read_text())
        self.assertEqual(len(manifest['platforms']),5)
        self.assertEqual(len((out/'SHA256SUMS.txt').read_text().splitlines()),5)
        self.assertFalse(list(out.glob('*.build.json')))
        self.assertEqual(len(list(out.iterdir())),9)
        page=(out/'index.html').read_text()
        for target in identity.PLATFORMS:self.assertIn(identity.artifact_name(target),page)
    def test_missing_platform_never_stages(self):
        next(self.artifacts.rglob('*.build.json')).unlink()
        with self.assertRaisesRegex(ValueError,'All five'):release.stage(self.artifacts,self.commit,self.root/'out')
        self.assertFalse((self.root/'out').exists())
    def test_corrupt_file_never_stages(self):
        file=next(self.artifacts.rglob('*.apk'));file.write_bytes(b'broken')
        with self.assertRaisesRegex(ValueError,'hash/length'):release.stage(self.artifacts,self.commit,self.root/'out')
    def test_wrong_source_or_version_never_stages(self):
        file=next(self.artifacts.rglob('*.build.json'));original=json.loads(file.read_text())
        for key,value in [('commit','b'*40),('version','0.1.0'),('entry','legacy'),('artifact','old.apk')]:
            info=dict(original);info[key]=value;file.write_text(json.dumps(info))
            with self.assertRaises(ValueError):release.stage(self.artifacts,self.commit,self.root/'out')
    def test_android_old_connector_is_rejected_even_with_new_name(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'renamed.apk'
            with zipfile.ZipFile(path,'w') as z:
                z.writestr('AndroidManifest.xml',b'manifest');z.writestr('classes.dex',b'https://api.prummn.site/'+ '服务令牌'.encode())
            with self.assertRaisesRegex(ValueError,'Legacy'):release.verify_archive(path,'android')
    def test_publication_is_draft_until_every_asset_uploaded(self):
        out=self.root/'release';config=release.stage(self.artifacts,self.commit,out)
        with patch.object(release.subprocess,'run') as run:
            release.publish(out,self.commit,config)
        calls=run.call_args_list
        self.assertIn('--draft',calls[0].args[0]);self.assertIn('--draft=false',calls[1].args[0]);self.assertIn('--latest',calls[1].args[0])
        self.assertNotIn('--clobber',calls[0].args[0]);self.assertFalse(any('.build.json' in x for x in calls[0].args[0]))
    def test_failed_upload_keeps_draft_unpublished(self):
        out=self.root/'release';config=release.stage(self.artifacts,self.commit,out)
        with patch.object(release.subprocess,'run',side_effect=RuntimeError('upload failed')) as run:
            with self.assertRaises(RuntimeError):release.publish(out,self.commit,config)
            self.assertEqual(run.call_count,1)
    def test_failed_mirror_keeps_github_release_draft(self):
        out=self.root/'release';config=release.stage(self.artifacts,self.commit,out)
        with patch.object(release.subprocess,'run') as run:
            with self.assertRaises(RuntimeError):
                release.publish(out,self.commit,config,before_public=lambda:(_ for _ in ()).throw(RuntimeError('mirror failed')))
            self.assertEqual(run.call_count,1)
            self.assertIn('--draft',run.call_args.args[0])

    def test_resume_rejects_public_different_source_or_incomplete_draft(self):
        out=self.root/'release';release.stage(self.artifacts,self.commit,out)
        assets=[dict(name=p.name,size=p.stat().st_size) for p in out.iterdir() if p.name!='index.html']
        cases=[dict(isDraft=False,targetCommitish=self.commit,assets=assets),
               dict(isDraft=True,targetCommitish='b'*40,assets=assets),
               dict(isDraft=True,targetCommitish=self.commit,assets=assets[:-1])]
        for existing in cases:
            with self.subTest(existing=existing),patch.object(sys,'argv',['publish_product.py','--publish-staged','--commit',self.commit,'--output',str(out)]):
                response=release.subprocess.CompletedProcess([],0,json.dumps(existing))
                with patch.object(release.subprocess,'run',return_value=response) as run:
                    with self.assertRaises(ValueError):release.main()
                    self.assertEqual(run.call_count,1)

    def test_complete_same_source_draft_resumes_without_replacing_assets(self):
        out=self.root/'release';release.stage(self.artifacts,self.commit,out)
        existing=dict(isDraft=True,targetCommitish=self.commit,
                      assets=[dict(name=p.name,size=p.stat().st_size) for p in out.iterdir() if p.name!='index.html'])
        response=release.subprocess.CompletedProcess([],0,json.dumps(existing))
        with patch.object(sys,'argv',['publish_product.py','--publish-staged','--commit',self.commit,'--output',str(out)]):
            with patch.object(release.subprocess,'run',return_value=response) as run:release.main()
        self.assertEqual(run.call_count,2)
        self.assertEqual(run.call_args.args[0][:3],['gh','release','edit'])
        self.assertIn('--draft=false',run.call_args.args[0])

    def test_default_product_opens_cloud_without_credentials(self):
        with patch.object(product_launcher.webbrowser,'open',return_value=True) as browser:
            self.assertEqual(product_launcher.main([]),0)
            browser.assert_called_once_with(self.config['cloud_url'])
    def test_packaged_identity_verification_does_not_open_browser(self):
        path=self.root/'identity.json'
        with patch.object(product_launcher.webbrowser,'open') as browser:
            self.assertEqual(product_launcher.main(['--verify-output',str(path)]),0)
            browser.assert_not_called();self.assertEqual(json.loads(path.read_text()),self.config)


class DownloadReceiverTests(unittest.TestCase):
    setUp=ProductReleaseTests.setUp
    tearDown=ProductReleaseTests.tearDown
    def transfer(self,folder,mutate=None):
        from receive_product_release import receive
        data=io.BytesIO()
        with tarfile.open(fileobj=data,mode='w:gz') as t:
            for file in folder.iterdir():t.add(file,arcname=file.name)
        data.seek(0);receive(data,self.root/'server')
    def test_receiver_swaps_only_verified_complete_sets(self):
        out=self.root/'release';release.stage(self.artifacts,self.commit,out);self.transfer(out)
        self.assertEqual((self.root/'server/current').readlink(),Path(self.config['tag']))
        self.transfer(out)
        (out/'index.html').write_text('changed')
        with self.assertRaisesRegex(ValueError,'immutable'):self.transfer(out)
    def test_receiver_rejects_bad_hash_without_changing_current(self):
        out=self.root/'release';release.stage(self.artifacts,self.commit,out);self.transfer(out)
        file=next(out.glob('*.apk'));file.write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError,'Hash/size'):self.transfer(out)
        self.assertEqual((self.root/'server/current').readlink(),Path(self.config['tag']))
    def test_cdn_ranges_reassemble_to_the_validated_files(self):
        from receive_product_release import pull_downloads
        out=self.root/'release';release.stage(self.artifacts,self.commit,out)
        manifest=json.loads((out/'release.json').read_text())
        content={item['filename']:(out/item['filename']).read_bytes() for item in manifest['platforms']}
        # Exercise a split range as well as a short final range.
        first=manifest['platforms'][0]
        content[first['filename']]=b'x'*(1024*1024+17)
        first['size_bytes']=len(content[first['filename']])
        incoming=self.root/'incoming';incoming.mkdir()
        sources=[dict(filename=name,url='https://release-assets.githubusercontent.com/'+name) for name in content]
        def fetch(request,timeout):
            name=request.full_url.rsplit('/',1)[-1]
            start,end=map(int,request.get_header('Range').removeprefix('bytes=').split('-'))
            response=io.BytesIO(content[name][start:end+1]);response.status=206
            response.headers={'Content-Range':f'bytes {start}-{end}/{len(content[name])}'}
            return response
        with patch('urllib.request.urlopen',side_effect=fetch):pull_downloads(incoming,manifest,sources)
        for name,data in content.items():self.assertEqual((incoming/name).read_bytes(),data)
    def test_invalid_cdn_range_never_changes_published_downloads(self):
        out=self.root/'release';release.stage(self.artifacts,self.commit,out);self.transfer(out)
        manifest=json.loads((out/'release.json').read_text())
        sources=[dict(filename=item['filename'],url='https://release-assets.githubusercontent.com/'+item['filename']) for item in manifest['platforms']]
        control=io.BytesIO()
        with tarfile.open(fileobj=control,mode='w:gz') as archive:
            for file in out.iterdir():
                if file.name not in {item['filename'] for item in manifest['platforms']}:archive.add(file,arcname=file.name)
            data=json.dumps(sources).encode();entry=tarfile.TarInfo('pull.json');entry.size=len(data)
            archive.addfile(entry,io.BytesIO(data))
        def fetch(request,timeout):
            response=io.BytesIO(b'wrong');response.status=206;response.headers={'Content-Range':'wrong'}
            return response
        from receive_product_release import receive
        control.seek(0)
        with patch('urllib.request.urlopen',side_effect=fetch):
            with self.assertRaisesRegex(RuntimeError,'CDN part transfer failed'):receive(control,self.root/'server')
        self.assertEqual((self.root/'server/current').readlink(),Path(self.config['tag']))
        self.assertEqual(list((self.root/'server').glob('.incoming-*')),[])

if __name__=='__main__':unittest.main()
