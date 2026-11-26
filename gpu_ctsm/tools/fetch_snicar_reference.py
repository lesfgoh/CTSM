"""Fetch checksum-pinned snow tables named by this CTSM revision's defaults.

Uses curl's system certificate store; binary assets remain outside version
control. The manifest describes reconstructed CTSM defaults, not Cheng's
unarchived configuration. Existing files with a different hash are rejected.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[1]
MANIFEST=ROOT/'fixtures/snicar_assets.json'


def main():
    manifest=json.loads(MANIFEST.read_text())
    for asset in manifest['assets']:
        target=ROOT/asset['path']
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():
            print('Fetching '+target.name,flush=True)
            with tempfile.NamedTemporaryFile(dir=target.parent,prefix='.download-',delete=False) as f:
                temporary=Path(f.name)
            try:
                subprocess.run(['curl','--fail','--location','--silent','--show-error','--max-time','60',
                    '--output',str(temporary),asset['url']],check=True)
                if hashlib.sha256(temporary.read_bytes()).hexdigest()!=asset['sha256']:
                    raise ValueError('download checksum mismatch: '+target.name)
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
        if target.stat().st_size!=asset['bytes'] or hashlib.sha256(target.read_bytes()).hexdigest()!=asset['sha256']:
            raise ValueError('existing file does not match pinned snow table: '+str(target))
        print('Verified '+target.name,flush=True)


if __name__=='__main__':main()
