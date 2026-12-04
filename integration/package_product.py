"""Package only the product executable, user guide and required licenses."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import tarfile
import tempfile
import zipfile
from product_release import ROOT, artifact_name, release_config, PLATFORMS


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--platform',required=True,choices=PLATFORMS)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--dist',type=Path,default=ROOT/'dist')
    a=p.parse_args();config=release_config();a.output.mkdir(parents=True,exist_ok=True)
    dest=a.output/artifact_name(a.platform,config)
    if a.platform=='android':
        shutil.copyfile(ROOT/'android/app/build/outputs/apk/release/app-release.apk',dest)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            staging=Path(tmp)
            shutil.copyfile(ROOT/'product/使用说明.md',staging/'使用说明.txt')
            if a.platform.startswith('macos'):
                subprocess.run(['ditto',str(a.dist/'时空镜.app'),str(staging/'时空镜.app')],check=True)
                subprocess.run(['ditto','-c','-k','--sequesterRsrc',str(staging),str(dest.resolve())],check=True)
            elif a.platform=='windows-x64':
                shutil.copyfile(a.dist/'shikongjing.exe',staging/'时空镜.exe')
                with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
                    for f in staging.iterdir():z.write(f,f.name)
            else:
                shutil.copyfile(a.dist/'shikongjing',staging/'shikongjing');(staging/'shikongjing').chmod(0o755)
                (staging/'时空镜.desktop').write_text('[Desktop Entry]\nType=Application\nName=时空镜\nExec=xdg-open https://api.prummn.site/\nTerminal=false\nCategories=Graphics;\n',encoding='utf-8')
                (staging/'时空镜.desktop').chmod(0o755)
                with tarfile.open(dest,'w:gz') as t:
                    for f in staging.iterdir():t.add(f,arcname='Shikongjing/'+f.name)
    sha=hashlib.sha256(dest.read_bytes()).hexdigest()
    info=dict(platform=a.platform,artifact=dest.name,version=config['version'],tag=config['tag'],
              commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
              size_bytes=dest.stat().st_size,sha256=sha,builder=platform.platform(),
              entry='cloud_activation',signing='fixed Android test certificate' if a.platform=='android' else 'unsigned / not notarized')
    (a.output/(dest.name+'.build.json')).write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(dest)


if __name__=='__main__':main()
