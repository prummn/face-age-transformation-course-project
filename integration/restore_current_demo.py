"""Restore the current published handoff, without Torch or a GitHub account."""
import argparse
import json
from pathlib import Path
import os
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'integration/models'))
from restore_research import assemble, digest, install, installed, target


def configure(root, manifest, groups):
    if 'gallery' in groups:
        for row in manifest['gallery_links']:
            source=target(root,row['source']);link=target(root,row['link'])
            if not source.is_dir():raise ValueError('Gallery is missing: '+str(source))
            if link.is_symlink() and link.resolve()==source.resolve():continue
            if link.exists() or link.is_symlink():raise ValueError('Preserving existing gallery: '+str(link))
            link.parent.mkdir(parents=True,exist_ok=True)
            link.symlink_to(os.path.relpath(source,link.parent),target_is_directory=True)
    if 'data' in groups:
        for spec in manifest['portable_splits']:
            source=target(root,spec['source']);dest=target(root,spec['destination'])
            rows=json.loads(source.read_text())
            for row in rows:
                for field,key in [('image_path','sha256'),('reference_path','reference_sha256'),('reference512_path','reference512_sha256')]:
                    row[field]=str(target(root,row[field]))
                    if digest(row[field])!=row[key]:raise ValueError('Training input changed')
            body=json.dumps(rows,ensure_ascii=False,indent=2)+'\n'
            if dest.exists() and dest.read_text()!=body:raise ValueError('Preserving existing split: '+str(dest))
            dest.write_text(body)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile',choices=['live','gallery','research'],default='live')
    p.add_argument('--group',action='append',help='Explicit group, overrides profile; repeat to select more')
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--manifest',type=Path,default=ROOT/'integration/models/e4e-delivery-20261202.json')
    p.add_argument('--list',action='store_true');p.add_argument('--verify-only',action='store_true')
    a=p.parse_args();manifest=json.loads(a.manifest.read_text());groups=a.group or manifest['profiles'][a.profile]
    if a.list:
        for k,v in manifest['groups'].items():
            size=sum(i['bytes'] for i in manifest['items'] if i['group']==k)
            print(f'{k}: {size/1024**3:.3f} GiB — {v}')
        return
    if set(groups)-manifest['groups'].keys():p.error('Unknown group')
    root=a.root.resolve();cache=root/'deployment/release-cache'/manifest['release_tag'];cache.mkdir(parents=True,exist_ok=True)
    for item in manifest['items']:
        if item['group'] not in groups:continue
        if installed(root,item):print('VERIFIED',item['id'],flush=True);continue
        if a.verify_only:raise SystemExit('Missing item: '+item['id'])
        print('RESTORE',item['id'],flush=True)
        install(root,item,assemble(item,cache))
        if not installed(root,item):raise RuntimeError('Post-install verification failed')
    if not a.verify_only:configure(root,manifest,groups)
    print('READY '+','.join(groups)+'; SHA256 verified; different existing files preserved')


if __name__=='__main__':main()
