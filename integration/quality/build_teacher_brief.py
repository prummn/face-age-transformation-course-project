"""Build a short teacher-facing visual history from existing verified raw outputs.

No inference or training. Historic SAM rows already include per-photo W+ fitting;
they must not be labelled untouched release outputs. Portraits are selected to
cover source age and glasses, not selected for a better latest-model score.
"""
import argparse
import hashlib
from functools import lru_cache
import html
import json
import os
from pathlib import Path
import re
import shutil
import zipfile

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT/'deployment/training-runs'
CASES = [
    ('ffhq_64376','年轻源图','观察：皮肤、五官和高龄变化'),
    ('ffhq_67140','年长源图 A','观察：年轻化后是否过幼，成年阶段是否分得开'),
    ('ffhq_60764','年长源图 B','观察：白发、面部年龄和本人特征是否一致'),
    ('ffhq_65817','戴镜源图','观察：年龄变化时，原有眼镜是否保留'),
]
FONT = '/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'
BG = '#f5f3ed'; INK = '#213e39'; MUTED = '#52635f'
BRIEF = '''# 给老师的简短说明

- GAN（生成对抗网络）：用“生成器画图、判别器辨真伪”的方式训练模型。
- StyleGAN2：GAN的一种，负责把模型内部的一组数字画成人脸。
- e4e：把输入照片转成StyleGAN能编辑的数字表示，本身不指定年龄。
- SAM：原来采用的完整年龄编辑方案，结合编码器和StyleGAN2，接收目标年龄。

最初：用SAM变龄，但部分人物不像本人，高龄皮肤有刻画感。
后来：补高清数据、改训练与逐图重建；局部有效，没有稳定解决全部问题。
现在：用e4e＋StyleGAN2改善自然度，修正老化时新增眼镜，再训练目标年龄控制模块。
结果：有可展示的改善，准确岁数、相邻年龄差异和部分属性仍不稳定。

看图：01—04是同一原照、同一组请求年龄的路线演变；05—06单独看e4e眼镜修正。
01—04的旧SAM已经包含当时的逐图重建优化，不是最初未改动的Release。
最新一行是11月30日低秩控龄研究方案；05—06的当前演示是强度控制，两者不同。
图中均为已有原始模型输出，未加保色、修脸、超分；570份完整对照仍保留原入口。
'''


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


@lru_cache(maxsize=32)
def font(size, latin=False):
    path='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf' if latin else FONT
    return ImageFont.truetype(path, size)


def runs(value):
    # Droid CJK covers Chinese but lacks Latin/digits on this host.
    # Keep Latin names, age numbers and Vietnamese attribution in DejaVu.
    return [(part, not ('\u2e80' <= part[0] <= '\uffef')) for part in re.findall(r'[\u2e80-\uffef]+|[^\u2e80-\uffef]+',value)]


def measure(draw,value,size):
    return sum(draw.textlength(part,font=font(size,latin)) for part,latin in runs(value))


def line_text(draw,xy,value,size,fill):
    x,y=xy
    for part,latin in runs(value):
        draw.text((x,y),part,font=font(size,latin),fill=fill)
        x+=draw.textlength(part,font=font(size,latin))


def text(draw,xy,value,size=30,fill=INK,width=None):
    if width is None:
        line_text(draw,xy,value,size,fill)
        return
    x,y=xy;line=''
    for char in value:
        if line and measure(draw,line+char,size)>width:
            line_text(draw,(x,y),line,size,fill);y+=int(size*1.5);line=''
        line+=char
    if line:line_text(draw,(x,y),line,size,fill)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'deployment/teacher-brief-20261202')
    args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    panels=out/'panels';panels.mkdir(exist_ok=True)
    assets=out/'native';assets.mkdir(exist_ok=True)
    old_run=RUNS/'original-delta-20261124-160055'
    new_run=RUNS/'e4e-demo-complete-20261130-023759'
    eye_run=RUNS/'e4e-schedule-cpu-20261128-094856'
    reports={key:read(run/'evaluation/report.json') for key,run in [('old',old_run),('new',new_run),('eye',eye_run)]}
    records={key:{r['name']:r for r in report['records']} for key,report in reports.items()}
    lookups={key:{(o['name'],o['route'],o['condition']):o for o in report['outputs']} for key,report in reports.items()}
    evidence=[];verified={};rows=[];board_checks=[]
    def asset(key,name,route=None,condition=None):
        run={'old':old_run,'new':new_run,'eye':eye_run}[key]
        record=records[key][name]
        if route is None:
            source=Path(record['reference_path']);expected=record['reference_sha256'];label='reference'
        else:
            item=lookups[key][name,route,condition]
            source=run/'evaluation'/item['native'];expected=item['sha256'];label=f'{key}_{route}_{condition}'
        if source not in verified:
            assert sha(source)==expected,source
            with Image.open(source) as im:
                im.load();assert im.size==(1024,1024) and im.format=='PNG',source
            verified[source]=expected
            evidence.append(dict(file=str(source.relative_to(ROOT)),sha256=expected))
        dest=assets/f'{name}_{label}.png'
        if dest.exists():assert sha(dest)==expected,dest
        else:
            try:os.link(source,dest)
            except OSError:shutil.copyfile(source,dest)
        return dest
    def photo(board,source,position,size):
        with Image.open(source) as im:
            small=im.convert('RGB').resize((size,size),Image.Resampling.LANCZOS)
        board.paste(small,position)
        # Source panels are display resizes only: no enhancement or compositing.
        assert board.crop((*position,position[0]+size,position[1]+size)).tobytes()==small.tobytes()
        board_checks.append(dict(source=source.name,size=size,resize_pixel_exact=True))
    def save_board(board,filename):
        full=panels/(filename+'.png');board.save(full,optimize=True)
        preview=panels/(filename+'.jpg');small=board.copy();small.thumbnail((1920,1160),Image.Resampling.LANCZOS);small.save(preview,quality=94,subsampling=0)
        return dict(file=str(full.relative_to(out)),preview=str(preview.relative_to(out)),size=list(board.size),sha256=sha(full),preview_sha256=sha(preview))
    def credit(draw,record,y,width):
        meta=record['source_metadata']
        text(draw,(40,y),f"照片：{meta['author']}  |  {meta['photo_url']}",23,MUTED,width)
        text(draw,(40,y+39),f"原照许可：{meta['license_url']}  |  FFHQ衍生：CC BY-NC-SA 4.0；本页含模型编辑",23,MUTED,width)
    # Four complete curves: exactly the same source pixels across all three routes.
    cell=480;left=330;gap=14;top=230;row_gap=34
    for idx,(name,title,focus) in enumerate(CASES,1):
        hashes={records[key][name]['reference_sha256'] for key in reports}
        assert len(hashes)==1,('Source changed across runs',name)
        record=records['new'][name];meta=record['source_metadata']
        assert meta['license_url'].startswith(('https://creativecommons.org/licenses/by/','https://creativecommons.org/publicdomain/')),meta
        width=left+6*(cell+gap)+40;height=top+3*(cell+row_gap)+180
        board=Image.new('RGB',(width,height),BG);draw=ImageDraw.Draw(board)
        text(draw,(40,30),f'{idx:02d}  {title}：从SAM到最新控龄',58)
        text(draw,(40,115),focus,32,MUTED)
        columns=['原照','同龄重建','请求20岁','请求40岁','请求60岁','请求75岁']
        for j,label in enumerate(columns):text(draw,(left+j*(cell+gap)+12,180),label,32)
        route_specs=[('old','wplus_base','早期SAM','微调年龄差值\n＋逐图重建约束'),
                     ('old','original_delta_constrained','中期SAM改进','原SAM年龄差值\n＋逐图重建约束'),
                     ('new','lowrank_adapter','最新e4e控龄','e4e＋StyleGAN2\n＋低秩年龄分支')]
        native_rows=[]
        for i,(key,route,label,detail) in enumerate(route_specs):
            y=top+i*(cell+row_gap);text(draw,(40,y+125),label,38)
            for k,line in enumerate(detail.split('\n')):text(draw,(40,y+193+k*47),line,27,MUTED)
            entries=[asset('new',name)]+[asset(key,name,route,c) for c in ['same','20','40','60','75']]
            native_rows.append(dict(label=label,route=route,images=[str(x.relative_to(out)) for x in entries]))
            for j,src in enumerate(entries):photo(board,src,(left+j*(cell+gap),y),cell)
        y=top+3*(cell+row_gap)
        text(draw,(40,y+5),'同一原照，各方案独立生成。列标题是请求年龄，不表示已准确达到；早期SAM行已经含当时的重建优化。',27,MUTED,width-80)
        credit(draw,record,y+61,width-80)
        panel=save_board(board,f'{idx:02d}_{name}_timeline')
        rows.append(dict(id=f'case-{idx}',title=f'{idx:02d} · {title}',focus=focus,kind='age',name=name,credit=meta,native_rows=native_rows,**panel))
    # Keep editing-strength comparisons separate; do not relabel scales as ages.
    for idx,name in enumerate(['ffhq_64376','ffhq_67140'],5):
        record=records['eye'][name];cell=540;left=330;top=240;width=left+4*(cell+gap)+40
        height=top+2*(cell+row_gap)+205
        board=Image.new('RGB',(width,height),BG);draw=ImageDraw.Draw(board)
        text(draw,(40,30),f'{idx:02d}  老化时新增眼镜：修正前后',52)
        text(draw,(40,110),'相同e4e底座、相同编辑强度；看眼镜是否凭空出现，也看修正后的副作用。',29,MUTED,width-80)
        for j,label in enumerate(['原照','强度 +5','强度 +7.5','强度 +10']):text(draw,(left+j*(cell+gap)+12,190),label,32)
        native_rows=[]
        for i,(route,label,detail) in enumerate([('projected_e4e','修正前','年龄方向已投影\n未加渐进眼镜修正'),('smooth_minus12','当前演示方案','同一年龄方向\n加入渐进眼镜修正')]):
            y=top+i*(cell+row_gap);text(draw,(40,y+160),label,38)
            for k,line in enumerate(detail.split('\n')):text(draw,(40,y+232+k*48),line,27,MUTED)
            entries=[asset('eye',name)]+[asset('eye',name,route,'scale_'+v) for v in ['5','7.5','10']]
            native_rows.append(dict(label=label,route=route,images=[str(x.relative_to(out)) for x in entries]))
            for j,src in enumerate(entries):photo(board,src,(left+j*(cell+gap),y),cell)
        y=top+2*(cell+row_gap)
        text(draw,(40,y+4),'强度不是岁数。这组只说明已有样例的局部收益；原有眼镜、胡须及个体身份仍可能变化。',27,MUTED,width-80)
        credit(draw,record,y+62,width-80)
        panel=save_board(board,f'{idx:02d}_{name}_glasses')
        rows.append(dict(id=f'glasses-{idx}',title=f'{idx:02d} · 眼镜修正 / {name[5:]}',focus='独立看自然度和属性修正；不要与指定年龄图混为一组。',kind='strength',name=name,credit=record['source_metadata'],native_rows=native_rows,**panel))
    (out/'简短说明.md').write_text(BRIEF)
    # Printable portable pack: a short role explanation followed by six image plates.
    cover=Image.new('RGB',(3200,1800),BG);draw=ImageDraw.Draw(cover)
    text(draw,(150,130),'我们最近做了什么',90)
    explanations=[('StyleGAN2','负责画出人脸。'),('e4e','把输入照片翻译成StyleGAN能编辑的表示。'),('SAM','原来的完整变龄方法，接收目标年龄。'),('GAN','生成器画图，判别器在训练时帮助判断真假。')]
    for i,(label,desc) in enumerate(explanations):
        text(draw,(150,360+i*190),label,66);text(draw,(760,368+i*190),desc,49)
    text(draw,(150,1220),'SAM变龄 → 改重建、数据和训练 → e4e改善自然度 → 增加指定年龄控制',49,INK,2900)
    text(draw,(150,1390),'接下来六页直接看同一人物的结果。自然度有局部改善，准确控龄仍未完全解决。',42,MUTED,2900)
    text(draw,(150,1570),'已有真实模型输出整理；本次无新训练、无新推理。完整来源见图片页与网页。',32,MUTED,2900)
    cover_file=panels/'00_intro.png';cover.save(cover_file)
    pdf_pages=[cover]
    for row in rows:
        with Image.open(out/row['file']) as im:
            page=Image.new('RGB',(3200,1800),BG);photo_im=im.convert('RGB');photo_im.thumbnail((3160,1760),Image.Resampling.LANCZOS)
            page.paste(photo_im,((3200-photo_im.width)//2,(1800-photo_im.height)//2));pdf_pages.append(page)
    pdf=out/'teacher-comparison.pdf';pdf_pages[0].save(pdf,'PDF',save_all=True,append_images=pdf_pages[1:],resolution=160,quality=94)
    data=dict(panels=rows,source_outputs=evidence,resized_tile_checks=board_checks,new_gpu_jobs=0,new_inference=False,new_training=False,
              raw_outputs=True,cases=[x[0] for x in CASES],full_native_size=1024,
              explanation='Visual history with the same source photos; different pipelines and historical fitting protocols, not a single-variable ablation or blind benchmark.')
    (out/'manifest.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    body=[]
    for row in rows:
        sources=[]
        for group in row['native_rows']:
            links=' '.join(f'<a href="{html.escape(path)}" download>第{i+1}列</a>' for i,path in enumerate(group['images']))
            sources.append('<p>'+html.escape(group['label'])+'：'+links+'</p>')
        body.append(f'''<section id="{row['id']}"><h2>{html.escape(row['title'])}</h2><p>{html.escape(row['focus'])}</p><a class="board" href="{row['file']}" target="_blank"><img loading="lazy" src="{row['preview']}" alt="{html.escape(row['title'])}完整对照图谱"></a><p><a href="{row['file']}" download>下载高清图谱 PNG</a> · <a href="{row['file']}" target="_blank">放大查看</a></p><details><summary>原生1024单图与照片来源</summary>{''.join(sources)}<p>{html.escape(row['credit']['author'])} · <a href="{html.escape(row['credit']['photo_url'])}" target="_blank" rel="noopener">原照片</a> · <a href="{html.escape(row['credit']['license_url'])}" target="_blank" rel="noopener">原照许可</a> · FFHQ衍生 CC BY-NC-SA 4.0</p></details></section>''')
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>给老师看：从SAM到最新年龄编辑</title><style>
:root{color-scheme:light}*{box-sizing:border-box}body{margin:0;background:#f5f3ed;color:#213e39;font:16px/1.7 system-ui,sans-serif}main{max-width:1720px;margin:auto;padding:30px 24px 80px}h1{font-size:clamp(25px,3vw,40px);margin:15px 0}h2{font-size:24px;margin:0 0 7px}p{margin:8px 0}a{color:#215f56;text-underline-offset:3px}nav,.downloads{display:flex;flex-wrap:wrap;gap:10px 20px}.downloads{margin:22px 0}.downloads a{background:#213e39;color:#fff;padding:10px 16px;border-radius:8px}.terms{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:22px 0}.terms p{background:#fffdf8;padding:15px;border-radius:9px;margin:0}.terms strong{display:block;font-size:20px}.note{color:#52635f;font-size:14px}section{margin:35px 0 0;padding:25px 0 0;border-top:1px solid #cbd4cc}.board{display:block;overflow:auto;background:white;border-radius:10px}.board img{display:block;width:100%;height:auto}summary{cursor:pointer}details p{font-size:13px}details a{margin-right:10px}@media(max-width:750px){main{padding:18px 14px 50px}.terms{grid-template-columns:repeat(2,minmax(0,1fr))}.board img{min-width:850px}h2{font-size:21px}}
</style><main><nav><a href="/age-target-comparison/">19人完整研究对照</a><a href="/age-e4e-timeline/">e4e自然度轨迹</a></nav><h1>少讲术语，直接看同一个人的变化</h1><div class="terms"><p><strong>StyleGAN2</strong>负责画出人脸。</p><p><strong>e4e</strong>把照片变成StyleGAN能编辑的表示。</p><p><strong>SAM</strong>原来的完整变龄方法，可接收目标年龄。</p><p><strong>GAN</strong>生成器画图，判别器在训练时帮助辨真假。</p></div><p><strong>我们做了什么：</strong>先改善SAM的重建、数据与训练，再转向e4e改善自然度，最后增加指定年龄控制和眼镜修正。</p><p><strong>现在怎样：</strong>有可展示的局部改善；准确岁数、相邻年龄差异和部分人物的身份保持仍不稳定。</p><div class="downloads"><a href="teacher-comparison.zip" download>下载整套汇报图片 ZIP</a><a href="teacher-comparison.pdf" download>下载7页图文 PDF</a><a href="简短说明.md" download>下载一分钟说明</a></div><nav>__NAV__</nav><p class="note">01—04按相同请求年龄比较三条路线，旧SAM已含当时的逐图重建优化。05—06另看眼镜修正，使用编辑强度，不能换算成岁数。全部来自已有原始模型输出，无保色、修脸或超分；是开发样例展示，并非人群盲测。</p>__BODY__</main></html>'''
    page=page.replace('__NAV__',''.join(f'<a href="#{r["id"]}">{html.escape(r["title"])}</a>' for r in rows)).replace('__BODY__',''.join(body))
    (out/'index.html').write_text(page)
    offline=page.replace('<nav><a href="/age-target-comparison/">19人完整研究对照</a><a href="/age-e4e-timeline/">e4e自然度轨迹</a></nav>','')
    offline=re.sub(r'<details>.*?</details>','',offline,flags=re.S)
    offline=offline.replace('<a href="teacher-comparison.zip" download>下载整套汇报图片 ZIP</a>','')
    with zipfile.ZipFile(out/'teacher-comparison.zip','w',zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
        archive.writestr('index.html',offline)
        for path in [out/'简短说明.md',pdf,out/'manifest.json',*panels.glob('*')]:archive.write(path,str(path.relative_to(out)))
    link=ROOT/'原型/teacher-brief'
    if link.is_symlink():assert link.resolve()==out,'Preserve different existing page'
    elif link.exists():raise ValueError('Preserve existing page')
    else:link.symlink_to(out,target_is_directory=True)
    print(json.dumps(dict(url='/teacher-brief/',panels=len(rows),verified_native_files=len(verified),resized_tiles_checked=len(board_checks),pdf_pages=len(pdf_pages),zip_bytes=(out/'teacher-comparison.zip').stat().st_size,new_gpu_jobs=0),ensure_ascii=False))


if __name__=='__main__':main()
