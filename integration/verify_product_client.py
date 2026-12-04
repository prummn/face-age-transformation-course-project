"""Check the native product binary with no repository or installed runtime in cwd."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
from product_release import release_config


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('executable',type=Path)
    a=p.parse_args()
    with tempfile.TemporaryDirectory() as clean:
        result=Path(clean)/'identity.json'
        subprocess.run([str(a.executable.resolve()),'--verify-output',str(result)],
                       cwd=clean,check=True,timeout=60)
        assert json.loads(result.read_text(encoding='utf-8'))==release_config()
    print('Packaged product identity and cloud entry verified')


if __name__=='__main__':main()
