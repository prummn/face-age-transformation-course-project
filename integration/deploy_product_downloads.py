"""Mirror a verified release through a downloads-only restricted SSH identity."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile


def deploy(folder,host,key,known_hosts):
    folder=Path(folder);manifest=json.loads((folder/'release.json').read_text(encoding='utf-8'))
    for item in manifest['platforms']:
        path=folder/item['filename']
        if path.name!=item['filename'] or hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:
            raise ValueError('Mirror input does not match the release manifest')
    with tempfile.TemporaryFile() as archive:
        with tarfile.open(fileobj=archive,mode='w:gz') as tar:
            for path in sorted(folder.iterdir()):
                if path.is_symlink() or not path.is_file():raise ValueError('Unexpected mirror member')
                tar.add(path,arcname=path.name)
        archive.seek(0)
        subprocess.run(['ssh','-i',str(Path(key).resolve()),'-o','IdentitiesOnly=yes','-o','BatchMode=yes',
            '-o','StrictHostKeyChecking=yes','-o','UserKnownHostsFile='+str(Path(known_hosts).resolve()),
            '-o','ConnectTimeout=15',host],stdin=archive,check=True,timeout=180)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,required=True);p.add_argument('--host',required=True)
    p.add_argument('--key',type=Path,required=True);p.add_argument('--known-hosts',type=Path,required=True)
    a=p.parse_args();deploy(a.folder,a.host,a.key,a.known_hosts)

if __name__=='__main__':main()
