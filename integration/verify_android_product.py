"""Inspect the built APK rather than trusting its filename or source settings."""
import os
from pathlib import Path
import re
import subprocess
import zipfile
from product_release import ROOT, release_config
from publish_product import verify_archive

config=release_config()
path=ROOT/'android/app/build/outputs/apk/release/app-release.apk'
tools=Path(os.environ['ANDROID_HOME'])/'build-tools/35.0.0'
badging=subprocess.check_output([str(tools/'aapt'),'dump','badging',str(path)],text=True)
for field,value in [('name','org.faceage.client'),('versionName',config['version']),('versionCode',str(config['android_version_code']))]:
    if f"{field}='{value}'" not in badging.splitlines()[0]:raise ValueError('Actual Android identity mismatch: '+field)
if 'application-debuggable' in badging:raise ValueError('Product APK must not be debuggable')
cert=subprocess.check_output([str(tools/'apksigner'),'verify','--print-certs',str(path)],text=True)
expected='9ea051a27270166724cdbe5b5059cc64c4cfcc9e7856ee1fe62fb7146f97278d'
if expected not in cert.lower():raise ValueError('Android signer changed; update continuity would break')
verify_archive(path,'android')
print('APK version, persistent signer, release mode and cloud entry verified')
