"""Publish one explicitly requested preview after checking all native artifacts."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

PLATFORMS={'linux-x64','windows-x64','macos-arm64','macos-x64','android'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--artifacts',required=True,type=Path)
    p.add_argument('--commit',required=True)
    p.add_argument('--tag',required=True)
    p.add_argument('--notes',required=True,type=Path)
    a=p.parse_args();files=[];seen=set();sums=[]
    for manifest in sorted(a.artifacts.rglob('*.build.json')):
        info=json.loads(manifest.read_text(encoding='utf-8'))
        target=info['platform']
        if target not in PLATFORMS or target in seen:raise ValueError('Unexpected or duplicate platform')
        if info['commit']!=a.commit:raise ValueError('Artifact source commit mismatch')
        name=info['artifact']
        if Path(name).name!=name:raise ValueError('Invalid artifact path')
        archive=manifest.parent/name
        actual=hashlib.sha256(archive.read_bytes()).hexdigest()
        if actual!=info['sha256'] or archive.stat().st_size!=info['size_bytes']:raise ValueError('Artifact hash or length mismatch')
        if target!='android' and not info['executable_help_tested']:raise ValueError('Missing executable validation')
        sha=manifest.parent/(name+'.sha256')
        if sha.read_text(encoding='utf-8').strip()!=actual+'  '+name:raise ValueError('Checksum manifest mismatch')
        seen.add(target);sums.append(actual+'  '+name);files.extend([archive,manifest,sha])
    if seen!=PLATFORMS:raise ValueError('Incomplete platform set')
    combined=a.artifacts/'SHA256SUMS.txt';combined.write_text('\n'.join(sums)+'\n',encoding='utf-8');files.append(combined)
    # No --clobber or tag movement: existing releases require a new version.
    subprocess.run(['gh','release','create',a.tag,*map(str,files),'--target',a.commit,'--prerelease',
                    '--title','时空镜跨平台客户端 · 2026-12-04 测试版','--notes-file',str(a.notes)],check=True)


if __name__=='__main__':main()
