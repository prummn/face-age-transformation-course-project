# Native builds only. Linux cannot produce tested Windows or macOS binaries.
from pathlib import Path
import sys
import certifi
from importlib.metadata import distribution
root=Path(SPECPATH).resolve().parent
sys.path.insert(0,str(root/'integration'))
from frontend_bundle import frontend_files
files=frontend_files(root)
datas=[(str(src),str(Path('原型')/rel.parent)) for src,rel in files]
datas.append((certifi.where(),'certs'))
cert_dist=distribution('certifi')
for item in cert_dist.files or []:
    if 'licenses/' in item.as_posix():
        datas.append((str(cert_dist.locate_file(item)),'certs/licenses'))
a=Analysis([str(root/'integration/client_launcher.py')],pathex=[str(root/'integration')],
           binaries=[],datas=datas,hiddenimports=['client_settings','tkinter'],excludes=['torch','numpy','cv2'],
           hookspath=[],hooksconfig={},runtime_hooks=[],noarchive=False)
pyz=PYZ(a.pure)
exe=EXE(pyz,a.scripts,a.binaries,a.datas,[],name='face-age-client',debug=False,
        bootloader_ignore_signals=False,strip=False,upx=False,console=True)
if sys.platform=='darwin':
    app=BUNDLE(exe,name='FaceAgeClient.app',bundle_identifier='org.faceage.client',
               info_plist={'NSCameraUsageDescription':'摄像头由系统浏览器获得授权，仅在确认后发送所选人脸。'})
