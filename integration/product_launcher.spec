from pathlib import Path
import sys
root=Path(SPECPATH).resolve().parent
sys.path.insert(0,str(root/'integration'))
from product_release import release_config
config=release_config(root)
version_resource=None
if sys.platform=='win32':
    from PyInstaller.utils.win32.versioninfo import VSVersionInfo, FixedFileInfo, StringFileInfo, StringTable, StringStruct, VarFileInfo, VarStruct
    number=tuple(map(int,config['version'].split('.')))+(0,)
    version_resource=VSVersionInfo(ffi=FixedFileInfo(filevers=number,prodvers=number,mask=0x3f,flags=0,OS=0x40004,fileType=1,subtype=0,date=(0,0)),
        kids=[StringFileInfo([StringTable('040904B0',[StringStruct('FileDescription','时空镜'),StringStruct('ProductName','时空镜'),StringStruct('FileVersion',config['version']),StringStruct('ProductVersion',config['version']),StringStruct('OriginalFilename','shikongjing.exe')])]),VarFileInfo([VarStruct('Translation',[1033,1200])])])
a=Analysis([str(root/'integration/product_launcher.py')],pathex=[str(root/'integration')],
           binaries=[],datas=[(str(root/'product/release.json'),'product')],
           hiddenimports=['tkinter'],excludes=['torch','numpy','cv2'],
           hookspath=[],hooksconfig={},runtime_hooks=[],noarchive=False)
pyz=PYZ(a.pure)
exe=EXE(pyz,a.scripts,a.binaries,a.datas,[],name='shikongjing',debug=False,
        bootloader_ignore_signals=False,strip=False,upx=False,console=sys.platform=='linux',
        version=version_resource,icon=str(root/'product/icon.ico') if sys.platform=='win32' else str(root/'product/icon.icns') if sys.platform=='darwin' else None)
if sys.platform=='darwin':
    app=BUNDLE(exe,name='时空镜.app',bundle_identifier='org.faceage.client',
               version=config['version'],icon=str(root/'product/icon.icns'),info_plist={'CFBundleShortVersionString':config['version'],
               'CFBundleVersion':config['version'],'NSHighResolutionCapable':True})
