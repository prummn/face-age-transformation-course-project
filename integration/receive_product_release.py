"""Restricted SSH receiver: validate stdin tar and atomically publish downloads only."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tarfile
import tempfile

PLATFORMS={'android':'apk','windows-x64':'zip','linux-x64':'tar.gz','macos-arm64':'zip','macos-x64':'zip'}


def pull_downloads(staging, manifest, instructions):
    from concurrent.futures import ThreadPoolExecutor
    from urllib.parse import urlsplit
    from urllib.request import Request,urlopen
    sources={item['filename']:item['url'] for item in instructions}
    tasks=[];limit=1024*1024
    if len(sources)!=5:raise ValueError('Five CDN sources required')
    for item in manifest['platforms']:
        name=item['filename'];size=item['size_bytes'];url=sources.get(name,'');parsed=urlsplit(url)
        if not 0<size<300*1024*1024 or Path(name).name!=name:raise ValueError('Invalid CDN file')
        if parsed.scheme!='https' or parsed.hostname not in {'release-assets.githubusercontent.com','objects.githubusercontent.com'} or parsed.username:
            raise ValueError('Only GitHub release CDN URLs are accepted')
        with (staging/name).open('wb') as out:out.truncate(size)
        for start in range(0,size,limit):tasks.append((name,url,start,min(limit,size-start),size))
    def chunk(task):
        name,url,start,length,size=task
        for attempt in range(3):
            try:
                req=Request(url,headers={'Range':f'bytes={start}-{start+length-1}'})
                with urlopen(req,timeout=60) as response:
                    if response.status==206:
                        if response.headers.get('Content-Range')!=f'bytes {start}-{start+length-1}/{size}':raise ValueError('CDN range mismatch')
                    elif not(response.status==200 and start==0 and length==size):raise ValueError('CDN ignored range')
                    data=response.read(length+1)
                if len(data)!=length:raise ValueError('CDN response length mismatch')
                with (staging/name).open('r+b') as out:out.seek(start);out.write(data)
                return
            except Exception:
                if attempt==2:raise RuntimeError('CDN part transfer failed for '+name) from None
    with ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(chunk,tasks))


def receive(stream, root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.incoming-',dir=root) as tmp:
        staging=Path(tmp);seen=set();total=0
        with tarfile.open(fileobj=stream,mode='r|*') as archive:
            for member in archive:
                if not member.isfile() or Path(member.name).name!=member.name or member.name in seen:
                    raise ValueError('Only unique top-level regular files are accepted')
                total+=member.size
                if total>600*1024*1024 or len(seen)>=10:raise ValueError('Release exceeds limits')
                seen.add(member.name)
                with archive.extractfile(member) as src,(staging/member.name).open('wb') as out:shutil.copyfileobj(src,out)
        manifest=json.loads((staging/'release.json').read_text(encoding='utf-8'))
        version=manifest['version'];tag=manifest['tag']
        if not re.fullmatch(r'\d+\.\d+\.\d+',version) or tag!='v'+version:raise ValueError('Invalid version')
        if not re.fullmatch('[a-f0-9]{40}',manifest['commit']):raise ValueError('Invalid commit')
        if manifest['cloud_url']!='https://api.prummn.site/':raise ValueError('Wrong application')
        if 'pull.json' in seen:
            pull_downloads(staging,manifest,json.loads((staging/'pull.json').read_text()))
            (staging/'pull.json').unlink();seen.remove('pull.json')
            seen.update(item['filename'] for item in manifest['platforms'])
        expected={'index.html','release.json','UserGuide.txt','SHA256SUMS.txt'};platforms=set();checks=[]
        for item in manifest['platforms']:
            platform=item['id']
            if platform not in PLATFORMS or platform in platforms:raise ValueError('Duplicate or unknown platform')
            platforms.add(platform);name=f'Shikongjing-{version}-{platform}.{PLATFORMS[platform]}'
            if item['filename']!=name:raise ValueError('Filename/version mismatch')
            expected.add(name);path=staging/name
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            if digest!=item['sha256'] or path.stat().st_size!=item['size_bytes']:raise ValueError('Hash/size mismatch')
            checks.append(digest+'  '+name)
        if platforms!=set(PLATFORMS) or expected!=seen:raise ValueError('Incomplete or unexpected release files')
        if set((staging/'SHA256SUMS.txt').read_text().splitlines())!=set(checks):raise ValueError('Checksum index mismatch')
        target=root/tag
        if target.exists():
            if any(hashlib.sha256((target/name).read_bytes()).digest()!=hashlib.sha256((staging/name).read_bytes()).digest() for name in seen):
                raise ValueError('Published versions are immutable')
        else:
            for f in staging.iterdir():f.chmod(0o644)
            staging.chmod(0o755);os.rename(staging,target)
        link=root/('.current-'+str(os.getpid()))
        try:
            link.symlink_to(tag,target_is_directory=True);os.replace(link,root/'current')
        finally:
            if link.is_symlink():link.unlink()
        print('Published complete download set '+tag,flush=True)


if __name__=='__main__':receive(sys.stdin.buffer,'/opt/face-age-cloud/downloads')
