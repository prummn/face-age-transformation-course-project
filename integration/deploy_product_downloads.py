"""Mirror a verified release through a downloads-only restricted SSH identity."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile


def cdn_sources(manifest):
    import os
    from urllib.request import Request,build_opener,HTTPRedirectHandler
    from urllib.error import HTTPError
    class NoRedirect(HTTPRedirectHandler):
        def redirect_request(self,*args,**kwargs):return None
    token=os.environ.get('GH_TOKEN') or subprocess.check_output(['gh','auth','token'],text=True).strip()
    headers={'Authorization':'Bearer '+token,'Accept':'application/vnd.github+json'}
    base='https://api.github.com/repos/prummn/face-age-transformation-course-project'
    with build_opener().open(Request(base+'/releases?per_page=30',headers=headers),timeout=30) as response:
        releases=json.load(response)
    release=next(item for item in releases if item['tag_name']==manifest['tag'])
    if release['target_commitish']!=manifest['commit']:raise ValueError('CDN release source mismatch')
    assets={item['name']:item for item in release['assets']};result=[]
    for item in manifest['platforms']:
        asset=assets[item['filename']]
        if asset['size']!=item['size_bytes']:raise ValueError('CDN asset size mismatch')
        req=Request(asset['url'],headers={'Authorization':'Bearer '+token,'Accept':'application/octet-stream'})
        try:response=build_opener(NoRedirect()).open(req,timeout=30)
        except HTTPError as error:response=error
        with response:
            if response.status!=302:raise RuntimeError('CDN redirect unavailable')
            result.append(dict(filename=item['filename'],url=response.headers['Location']))
    return result


def deploy(folder,host,key,known_hosts,use_cdn=True):
    folder=Path(folder);manifest=json.loads((folder/'release.json').read_text(encoding='utf-8'))
    for item in manifest['platforms']:
        path=folder/item['filename']
        if path.name!=item['filename'] or hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:
            raise ValueError('Mirror input does not match the release manifest')
    sources=cdn_sources(manifest) if use_cdn else None
    with tempfile.TemporaryFile() as archive:
        with tarfile.open(fileobj=archive,mode='w:gz') as tar:
            for path in sorted(folder.iterdir()):
                if path.is_symlink() or not path.is_file():raise ValueError('Unexpected mirror member')
                if sources is not None and path.name in {item['filename'] for item in manifest['platforms']}:continue
                tar.add(path,arcname=path.name)
            if sources is not None:
                import io
                data=json.dumps(sources).encode();entry=tarfile.TarInfo('pull.json');entry.size=len(data);entry.mode=0o600
                tar.addfile(entry,io.BytesIO(data))
        archive.seek(0)
        subprocess.run(['ssh','-i',str(Path(key).resolve()),'-o','IdentitiesOnly=yes','-o','BatchMode=yes',
            '-o','StrictHostKeyChecking=yes','-o','UserKnownHostsFile='+str(Path(known_hosts).resolve()),
            '-o','ConnectTimeout=15',host],stdin=archive,check=True,timeout=900)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,required=True);p.add_argument('--host',required=True)
    p.add_argument('--key',type=Path,required=True);p.add_argument('--known-hosts',type=Path,required=True)
    p.add_argument('--direct',action='store_true',help='Use only for a local low-latency upload')
    a=p.parse_args();deploy(a.folder,a.host,a.key,a.known_hosts,use_cdn=not a.direct)

if __name__=='__main__':main()
