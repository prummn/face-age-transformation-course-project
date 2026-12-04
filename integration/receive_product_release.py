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
        expected={'index.html','release.json','使用说明.txt','SHA256SUMS.txt'};platforms=set();checks=[]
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
