"""Validate a complete cross-platform release, stage it, then publish as one draft."""
import argparse
import hashlib
import html
import json
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import zipfile
from product_release import ROOT, PLATFORMS, artifact_name, release_config


def verify_archive(path, target):
    if target=='android':
        with zipfile.ZipFile(path) as z:
            if z.testzip() is not None:raise ValueError('APK CRC mismatch')
            names=z.namelist()
            if 'AndroidManifest.xml' not in names or not any(n.endswith('.dex') for n in names):raise ValueError('Invalid APK')
            dex=b''.join(z.read(n) for n in names if n.endswith('.dex'))
            if b'https://api.prummn.site/' not in dex:raise ValueError('Cloud entry missing from APK')
            if '连接生成服务'.encode() in dex or '服务令牌'.encode() in dex:raise ValueError('Legacy connector included in APK')
    elif target=='linux-x64':
        with tarfile.open(path) as t:
            members=t.getmembers();names=[m.name for m in members]
            if set(names)!={'Shikongjing/shikongjing','Shikongjing/使用说明.txt','Shikongjing/时空镜.desktop'}:raise ValueError('Unexpected Linux package contents')
            if any(not m.isfile() for m in members):raise ValueError('Invalid Linux package member')
            if not t.getmember('Shikongjing/shikongjing').mode&0o111:raise ValueError('Linux executable bit missing')
    else:
        with zipfile.ZipFile(path) as z:
            if z.testzip() is not None:raise ValueError('ZIP CRC mismatch')
            names=z.namelist()
            if any(n.startswith('/') or '..' in Path(n).parts for n in names):raise ValueError('Unsafe archive member')
            if target=='windows-x64' and set(names)!={'时空镜.exe','使用说明.txt'}:raise ValueError('Unexpected Windows package contents')
            if target.startswith('macos') and not any('时空镜.app/Contents/MacOS/shikongjing' in n for n in names):raise ValueError('macOS app missing')
            if any('/integration/' in n or '/quality/' in n or n.endswith('.build.json') for n in names):raise ValueError('Internal files included in package')


def validate(artifacts, commit, config):
    if not re.fullmatch('[a-f0-9]{40}',commit):raise ValueError('A full source commit is required')
    found={}
    for file in sorted(Path(artifacts).rglob('*.build.json')):
        info=json.loads(file.read_text(encoding='utf-8'));target=info['platform']
        if target not in PLATFORMS or target in found:raise ValueError('Unexpected or duplicate platform')
        if info['commit']!=commit or info['version']!=config['version'] or info['tag']!=config['tag']:raise ValueError('Version/source mismatch')
        if info['artifact']!=artifact_name(target,config):raise ValueError('Artifact name/version mismatch')
        if info['entry']!='cloud_activation':raise ValueError('Legacy entry rejected')
        path=file.parent/info['artifact']
        if path.is_symlink() or not path.is_file():raise ValueError('Artifact missing')
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if digest!=info['sha256'] or path.stat().st_size!=info['size_bytes']:raise ValueError('Artifact hash/length mismatch')
        verify_archive(path,target)
        found[target]=(path,info)
    if set(found)!=set(PLATFORMS):raise ValueError('All five platform artifacts are required')
    return found


def download_size(size):
    for divisor,unit in ((1000000000,'GB'),(1000000,'MB'),(1000,'KB')):
        if size>=divisor:return f'{size/divisor:.1f} {unit}'
    return f'{size} B'


def download_page(manifest):
    rows=[]
    for item in manifest['platforms']:
        rows.append(f'''<article class="download" data-platform="{item['id']}"><div><h2>{html.escape(item['label'])}</h2><p>{html.escape(item['requirements'])}</p></div><a class="button" href="/downloads/{manifest['tag']}/{item['filename']}">下载 <span>{download_size(item['size_bytes'])}</span></a><details><summary>文件校验 SHA256</summary><code>{item['sha256']}</code></details></article>''')
    return '''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>下载时空镜</title><style>
*{box-sizing:border-box}body{margin:0;background:#f6f6f4;color:#191919;font:16px/1.65 system-ui,-apple-system,"Segoe UI",sans-serif}a{color:inherit}header,main,footer{width:min(100% - 40px,960px);margin:auto}header{display:flex;justify-content:space-between;padding:28px 0;border-bottom:1px solid #d9d9d6}.brand{text-decoration:none;font-size:20px;font-weight:650}nav{display:flex;gap:24px;align-items:center}nav a{text-decoration:none;font-size:14px}main{padding:60px 0}.eyebrow{font-size:12px;color:#62625f;letter-spacing:.12em}h1{font-size:clamp(34px,7vw,60px);line-height:1.15;letter-spacing:-.04em;margin:16px 0 24px}.intro{max-width:600px;color:#62625f}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;margin:40px 0}.download{background:white;border:1px solid #d7d7d3;border-radius:16px;padding:24px;display:flex;flex-direction:column;gap:20px}.download h2{font-size:20px;margin:0}.download p{font-size:13px;color:#62625f;margin:8px 0 0}.download.recommended{border:2px solid #191919;padding:23px}.recommend{font-size:12px;display:inline-block;margin-left:12px;color:#62625f}.button{display:flex;justify-content:space-between;align-items:center;background:#191919;color:#fff;text-decoration:none;border-radius:9px;padding:12px 16px;font-weight:550}.button span{font-size:12px;color:#d0d0ce}details{font-size:12px;color:#62625f}summary{cursor:pointer}code{display:block;overflow-wrap:anywhere;margin-top:10px}section.help{padding:28px;background:#ecece8;border-radius:16px}.help h2{margin:0;font-size:20px}.help p{font-size:14px;max-width:760px}footer{padding:28px 0;border-top:1px solid #d9d9d6;font-size:12px;color:#62625f}.links{display:flex;gap:20px;flex-wrap:wrap;margin-top:20px}a:focus-visible,summary:focus-visible{outline:3px solid #666;outline-offset:4px}@media(max-width:620px){.grid{grid-template-columns:1fr}main{padding:36px 0}.download{gap:16px}nav{gap:16px}header,main,footer{width:calc(100% - 32px)}}
</style></head><body><header><a class="brand" href="/">时空镜</a><nav><a href="/">打开网页版</a><a href="#help">使用帮助</a></nav></header><main><div class="eyebrow">SHIKONGJING · VERSION '''+manifest['version']+'''</div><h1>一张照片，<br>看见时间的变化。</h1><p class="intro">选择你的设备，下载同一版本的时空镜。打开后使用个人激活码登录，即可拍摄、生成和保存年龄外观变化。</p><div class="grid">'''+''.join(rows)+'''</div><section class="help" id="help"><h2>下载后，直接打开。</h2><p>电脑端解压后打开时空镜启动程序，在默认浏览器中使用；macOS 可将应用拖入“应用程序”。Linux 可双击启动文件。Android 安装后打开应用。所有平台首次仅需个人激活码，后续在同一设备自动登录。生成需要联网。</p><p>从旧 Android 版本升级，如系统提示签名冲突，再卸载旧版后安装；卸载会清除本机登录数据。当前 Windows 安装包尚无发行签名，macOS 尚未开发者公证，Android 使用固定测试签名；系统可能提示发布者未经验证。也可直接使用网页版。</p><p>请使用本人或已获同意的照片。生成结果仅模拟年龄外观，不是真实年龄判定或未来容貌预测。</p><div class="links"><a href="/downloads/'''+manifest['tag']+'''/UserGuide.txt">使用说明</a><a href="/downloads/'''+manifest['tag']+'''/SHA256SUMS.txt">完整性校验</a><a href="/">直接使用网页版 →</a></div></section></main><footer>时空镜 · '''+manifest['version']+''' · 各平台同步发布</footer><script>
const ua=navigator.userAgent,platform=/Android/i.test(ua)?'android':/Windows/i.test(ua)?'windows-x64':/Linux/i.test(ua)?'linux-x64':null;
if(platform){const row=document.querySelector('[data-platform="'+platform+'"]');if(row){row.classList.add('recommended');const badge=document.createElement('span');badge.className='recommend';badge.textContent='适合当前设备';row.querySelector('h2').append(badge)}}
</script></body></html>'''


def stage(artifacts, commit, output):
    config=release_config();found=validate(artifacts,commit,config)
    output=Path(output)
    if output.exists() and any(output.iterdir()):raise ValueError('Staging directory must be empty')
    output.mkdir(parents=True,exist_ok=True)
    manifest=dict(name=config['name'],version=config['version'],tag=config['tag'],commit=commit,
                  cloud_url=config['cloud_url'],platforms=[])
    sums=[]
    for target,(label,_,requirements) in PLATFORMS.items():
        path,info=found[target];shutil.copyfile(path,output/path.name)
        sums.append(info['sha256']+'  '+path.name)
        manifest['platforms'].append(dict(id=target,label=label,requirements=requirements,filename=path.name,
            size_bytes=info['size_bytes'],size_mb=round(info['size_bytes']/1024/1024,1),sha256=info['sha256'],signing=info['signing']))
    (output/'release.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (output/'SHA256SUMS.txt').write_text('\n'.join(sums)+'\n',encoding='utf-8')
    (output/'UserGuide.txt').write_text((ROOT/'product/使用说明.md').read_text(encoding='utf-8').replace('# 时空镜使用说明','时空镜使用说明'),encoding='utf-8')
    (output/'index.html').write_text(download_page(manifest),encoding='utf-8')
    return config


def publish(output, commit, config, before_public=None, resume=False):
    files=[str(p) for p in sorted(Path(output).iterdir()) if p.name!='index.html']
    # Draft stays private until the entire validated platform set uploads. Never replace assets or move tags.
    if not resume:
        subprocess.run(['gh','release','create',config['tag'],*files,'--draft','--target',commit,
            '--title','时空镜 '+config['version'],'--notes-file',str(ROOT/'product/发布说明.md')],check=True)
    if before_public:before_public()
    subprocess.run(['gh','release','edit',config['tag'],'--draft=false','--latest'],check=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--artifacts',type=Path);p.add_argument('--commit',required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--publish',action='store_true')
    p.add_argument('--publish-staged',action='store_true');p.add_argument('--mirror-host')
    p.add_argument('--mirror-key',type=Path);p.add_argument('--known-hosts',type=Path)
    a=p.parse_args()
    if not a.publish_staged and not a.artifacts:p.error('--artifacts is required for staging')
    config=release_config() if a.publish_staged else stage(a.artifacts,a.commit,a.output)
    if a.publish or a.publish_staged:
        mirror=None
        if a.mirror_host:
            if not a.mirror_key or not a.known_hosts:p.error('Mirror key and verified host keys are required')
            from deploy_product_downloads import deploy
            mirror=lambda:deploy(a.output,a.mirror_host,a.mirror_key,a.known_hosts)
        lookup=subprocess.run(['gh','release','view',config['tag'],'--json','isDraft,targetCommitish,assets'],capture_output=True,text=True)
        resume=lookup.returncode==0
        if resume:
            existing=json.loads(lookup.stdout)
            if not existing['isDraft'] or existing['targetCommitish']!=a.commit:raise ValueError('Cannot replace a public release or a different source commit')
            expected={p.name:p.stat().st_size for p in a.output.iterdir() if p.name!='index.html'}
            actual={item['name']:item['size'] for item in existing['assets']}
            if expected!=actual:raise ValueError('Existing draft is incomplete or does not match this staged release')
        publish(a.output,a.commit,config,before_public=mirror,resume=resume)
    print('Complete release staged: '+config['tag'])


if __name__=='__main__':main()
