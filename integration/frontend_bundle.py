"""Enumerate only committed UI assets. Never follow local research/gallery links."""
from pathlib import Path
import subprocess


def frontend_files(root):
    root=Path(root)
    entries=subprocess.check_output(['git','ls-files','-z','--','原型'],cwd=root).decode().split('\0')
    required={'人脸年龄变换原型_v5.html','age-api.js','age-mirror.js','age-mirror.css'}
    result=[]
    for rel in entries:
        if not rel:continue
        path=root/rel;inner=Path(rel).relative_to('原型')
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to((root/'原型').resolve()):continue
        if inner.as_posix().startswith('assets/') or inner.as_posix() in required:result.append((path,inner))
    if not required.issubset({p.as_posix() for _,p in result}):raise ValueError('Missing committed frontend assets')
    return result


if __name__ == '__main__':
    import argparse
    import shutil
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dest', required=True, type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    args.dest.mkdir(parents=True, exist_ok=True)
    for source, relative in frontend_files(root):
        target = args.dest / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
