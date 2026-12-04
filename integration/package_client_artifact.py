"""Archive a native build with SHA256/provenance, without credentials or models."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import zipfile

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--platform',required=True,choices=['linux-x64','windows-x64','macos-arm64','macos-x64','android'])
    p.add_argument('--dist',type=Path,default=ROOT/'dist')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    name='face-age-client-'+a.platform
    help_checked=False
    if a.platform=='android':
        target=a.output/(name+'-test.apk')
        shutil.copyfile(ROOT/'android/app/build/outputs/apk/debug/app-debug.apk',target)
    else:
        exe=a.dist/('face-age-client.exe' if a.platform=='windows-x64' else 'face-age-client')
        subprocess.run([str(exe.resolve()),'--help'],check=True,timeout=60,stdout=subprocess.DEVNULL)
        help_checked=True
        if a.platform.startswith('macos'):
            target=a.output/(name+'.zip')
            subprocess.run(['ditto','-c','-k','--sequesterRsrc','--keepParent',str(a.dist/'FaceAgeClient.app'),str(target)],check=True)
        elif a.platform=='windows-x64':
            target=a.output/(name+'.zip')
            with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:z.write(exe,exe.name)
        else:
            target=a.output/(name+'.tar.gz')
            with tarfile.open(target,'w:gz') as t:t.add(exe,arcname=exe.name)
    digest=hashlib.sha256(target.read_bytes()).hexdigest()
    (a.output/(target.name+'.sha256')).write_text(digest+'  '+target.name+'\n',encoding='utf-8')
    info=dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
              platform=a.platform,artifact=target.name,size_bytes=target.stat().st_size,sha256=digest,
              python=sys.version.split()[0],builder=platform.platform(),
              executable_help_tested=help_checked,
              signing='Android debug test key' if a.platform=='android' else 'No distribution signature',
              validation_note='Build/transport validation only; camera and actual GPU generation require device acceptance.')
    (a.output/(name+'.build.json')).write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(target)


if __name__=='__main__':main()
