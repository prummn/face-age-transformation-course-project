"""Exercise actual target-age inference; request ages are not accuracy claims."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import build_opener, ProxyHandler, Request

from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
AGES=[5,10,20,30,40,50,60,75]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url',default='http://127.0.0.1:65512')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    opener=build_opener(ProxyHandler({}))
    def request(path,method='GET',body=None):
        started=time.monotonic()
        req=Request(args.url+path,data=json.dumps(body).encode() if body is not None else None,method=method,headers={'Content-Type':'application/json'})
        try:response=opener.open(req,timeout=90)
        except HTTPError as error:response=error
        with response:return response.status,json.load(response),time.monotonic()-started
    def save_png(value,path):
        data=base64.b64decode(value.split(',',1)[1],validate=True)
        with Image.open(io.BytesIO(data)) as image:
            image.load();assert image.size==(1024,1024) and image.format=='PNG'
        path.write_bytes(data)
        return hashlib.sha256(data).hexdigest()
    status,health,_=request('/api/health')
    assert status==200 and health['ready'] and health['control']['kind']=='target_age'
    assert health['engine']=='e4e / StyleGAN2' and health['control']['defaults']==AGES
    photo=ROOT/'deployment/training-runs/e4e-schedule-cpu-20261128-094856/evaluation/ffhq_64376/reference.png'
    payload={'image':'data:image/png;base64,'+base64.b64encode(photo.read_bytes()).decode(),'face':{'x':.2,'y':.15,'w':.6,'h':.7}}
    status,prepared,prepare_seconds=request('/api/prepare','POST',payload);assert status==200,prepared
    session=prepared['session_id'];outputs=[]
    try:
        for age in AGES+[37]:
            status,result,elapsed=request('/api/transform','POST',{'session_id':session,'target_age':age,'preserve_color':True})
            assert status==200,result
            meta=result['meta']
            assert meta['target_age']==age and meta['control_kind']=='target_age' and meta['age_control']=='conditional_e4e_lowrank'
            assert 'target_scale' not in meta and meta['experimental']
            outputs.append(dict(target_age=age,model_seconds=meta['elapsed_seconds'],request_seconds=elapsed,
                raw_sha256=save_png(result['raw_image'],out/f'age_{age}_raw.png'),
                color_sha256=save_png(result['image'],out/f'age_{age}_color.png')))
        assert len({row['raw_sha256'] for row in outputs})==len(outputs)
        for invalid in [{'target_scale':5},{'target_age':40,'target_scale':5},{'target_age':40,'enhance':True},{'target_age':20.5}]:
            status,_,_=request('/api/transform','POST',dict(session_id=session,**invalid));assert status==422
    finally:
        status,_,_=request('/api/sessions/'+session,'DELETE');assert status==200
    status,_,_=request('/api/transform','POST',{'session_id':session,'target_age':40});assert status==410
    status,p,_=request('/api/prepare','POST',payload);assert status==200
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures=[pool.submit(request,'/api/transform','POST',{'session_id':p['session_id'],'target_age':age}) for age in [20,40,75]]
        time.sleep(.03);request('/api/sessions/'+p['session_id'],'DELETE')
        cancelled=[f.result()[0] for f in futures]
    assert 410 in cancelled and set(cancelled)<={200,410}
    report=dict(passed=True,health=health,targets=AGES,extra_uncached_integer_age=37,outputs=outputs,prepare_seconds=prepare_seconds,
                invalid_requests_rejected=422,deleted_session_status=410,inflight_delete_statuses=cancelled,new_training=False,
                source='FFHQ64376 / KRWonders / CC BY2.0',age_accuracy_claim=False)
    (out/'api.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ['outputs','health']},ensure_ascii=False))


if __name__=='__main__':main()
