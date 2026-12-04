"""CPU-only invitation gateway, isolated task queue and outbound-worker API."""
from __future__ import annotations
import argparse
import asyncio
import json
import os
from pathlib import Path
import re
import secrets
import time
from urllib.parse import urlsplit
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from pydantic import BaseModel, Field
from .store import Accounts, Queue
from .providers import PROVIDERS, public_provider
from .transport import CAPABILITIES, compact_images, expand_images, read_gzip

ACCESS='__Host-face_age_access'
REFRESH='__Host-face_age_refresh'
CONTROL=dict(kind='target_age',target_age_supported=True,min=5,max=90,defaults=[5,10,20,30,40,50,60,75],experimental=True)

class Activate(BaseModel):
    code: str=Field(min_length=10,max_length=160)
class Refresh(BaseModel):
    refresh_token: str | None=Field(default=None,max_length=200)
class Face(BaseModel):
    x: float=Field(ge=0,le=1)
    y: float=Field(ge=0,le=1)
    w: float=Field(gt=0,le=1)
    h: float=Field(gt=0,le=1)
    id: str | int | None=None
    manual: bool=False
class Prepare(BaseModel):
    image: str=Field(max_length=21*1024*1024)
    face: Face
class Transform(BaseModel):
    session_id: str=Field(min_length=16,max_length=128)
    target_age: int=Field(ge=5,le=90,strict=True)
    request_id: str | int | None=None
    enhance: bool=False
    preserve_color: bool=True
class Invite(BaseModel):
    label: str=Field(default='演示用户',max_length=80)
    quota: int=Field(default=200,ge=1,le=10000)
    hours: int=Field(default=24,ge=1,le=720)
class Heartbeat(BaseModel):
    state: str=Field(max_length=30)
    detail: str=Field(default='',max_length=160)
    health: dict=Field(default_factory=dict)
    active: dict | None=None
    progress: dict=Field(default_factory=dict)
class Complete(BaseModel):
    lease: str=Field(min_length=16,max_length=160)
    status: int=Field(ge=100,le=599)
    result: dict
    error_code: str | None=Field(default=None,max_length=40)
class ProviderChoice(BaseModel):
    provider: str=Field(max_length=30)


def create_app(db_path,web_dir,public_url='https://api.prummn.site'):
    accounts=Accounts(db_path);queue=Queue(accounts)
    web=Path(web_dir).resolve();ui=Path(__file__).with_name('web')
    login_attempts={}
    epoch=secrets.token_urlsafe(24)

    @asynccontextmanager
    async def lifespan(app):
        async def sweep():
            while True:
                await asyncio.sleep(20);queue.sweep()
        task=asyncio.create_task(sweep())
        try:yield
        finally:task.cancel()
    app=FastAPI(docs_url=None,redoc_url=None,openapi_url=None,lifespan=lifespan)
    app.state.accounts=accounts;app.state.queue=queue

    def user_for(request):
        auth=request.headers.get('Authorization','')
        token=auth[7:] if auth.startswith('Bearer ') else request.cookies.get(ACCESS,'')
        return accounts.user(token)
    def worker_for(request):
        auth=request.headers.get('Authorization','')
        return accounts.worker(auth[7:] if auth.startswith('Bearer ') else '')
    def admin(request):
        user=request.state.user
        if user['role']!='admin':raise HTTPException(403,'需要管理员身份。')
        return user
    def nonce(request):
        value=request.headers.get('X-Request-ID','')
        if not re.fullmatch(r'[A-Za-z0-9_-]{16,100}',value):raise HTTPException(422,'缺少有效请求标识，请更新客户端。')
        return value
    def set_login(tokens):
        response=JSONResponse({'ok':True,'expires_in':tokens['expires_in']})
        response.set_cookie(ACCESS,tokens['access_token'],max_age=900,secure=True,httponly=True,samesite='strict',path='/')
        response.set_cookie(REFRESH,tokens['refresh_token'],max_age=tokens['refresh_expires_in'],secure=True,httponly=True,samesite='strict',path='/')
        return response

    @app.middleware('http')
    async def guard(request,call_next):
        path=request.url.path
        try:
            if request.method in ('POST','DELETE','PUT','PATCH'):
                origin=request.headers.get('Origin')
                if origin and origin.rstrip('/')!=public_url.rstrip('/'):
                    raise HTTPException(403,'请从本应用页面操作。')
                if request.headers.get('Sec-Fetch-Site')=='cross-site':raise HTTPException(403,'请从本应用页面操作。')
            if path.startswith('/api/'):
                request.state.user=user_for(request)
            elif path.startswith('/worker/'):
                request.state.worker=worker_for(request)
            if request.method in ('POST','PUT','PATCH'):
                limit=40*1024*1024 if path.startswith('/worker/v1/jobs/') else 21*1024*1024 if path.endswith('/prepare') else 32*1024
                try:declared=int(request.headers.get('Content-Length','0'))
                except ValueError:raise HTTPException(400,'请求长度无效。')
                if declared<0 or declared>limit:raise HTTPException(413,'请求过大。')
                parts=[];length=0
                async for part in request.stream():
                    length+=len(part)
                    if length>limit:raise HTTPException(413,'请求过大。')
                    parts.append(part)
                body=b''.join(parts)
                encoding=request.headers.get('Content-Encoding','identity').lower()
                if encoding=='gzip':
                    try:body=read_gzip(body,limit)
                    except OverflowError:raise HTTPException(413,'解压后的请求过大。') from None
                    except ValueError:raise HTTPException(400,'压缩请求内容无效。') from None
                elif encoding!='identity':raise HTTPException(415,'请求压缩格式不支持。')
                request._body=body
            response=await call_next(request)
        except HTTPException as exc:
            response=JSONResponse({'detail':exc.detail},status_code=exc.status_code)
        response.headers['Cache-Control']='public, max-age=604800' if path.startswith('/assets/vision/') else 'no-store'
        response.headers['X-Content-Type-Options']='nosniff'
        response.headers['X-Frame-Options']='DENY'
        response.headers['Referrer-Policy']='no-referrer'
        response.headers['Content-Security-Policy']="default-src 'self' data: blob:; script-src 'self' 'unsafe-inline' 'unsafe-eval'; style-src 'self' 'unsafe-inline'; worker-src 'self' blob:; frame-src 'none'; object-src 'none'; base-uri 'self'; form-action 'self'"
        return response

    @app.get('/healthz')
    def healthz():return {'service':'face-age-cloud','status':'ok','api_version':'1'}

    @app.post('/auth/activate')
    def activate(payload:Activate,request:Request):
        ip=request.client.host if request.client else 'local';now=time.time()
        recent=[t for t in login_attempts.get(ip,[]) if t>now-600]
        if len(login_attempts)>10000:
            for old in list(login_attempts):
                if not login_attempts[old] or login_attempts[old][-1]<now-600:login_attempts.pop(old,None)
        login_attempts[ip]=recent
        if len(recent)>=12:raise HTTPException(429,'尝试过于频繁，请稍后再试。')
        recent.append(now)
        response=set_login(accounts.activate(payload.code.strip()))
        login_attempts.pop(ip,None)
        return response

    @app.post('/auth/refresh')
    def refresh(payload:Refresh,request:Request):
        value=payload.refresh_token or request.cookies.get(REFRESH,'')
        return set_login(accounts.refresh(value))

    @app.post('/auth/logout')
    def logout(request:Request):
        auth=request.headers.get('Authorization','')
        token=auth[7:] if auth.startswith('Bearer ') else request.cookies.get(ACCESS,'')
        owner=accounts.logout(token,request.cookies.get(REFRESH,''))
        if owner:
            for session in list(queue.sessions.values()):
                if session.owner==owner:queue.delete_session(owner,session.id)
        response=JSONResponse({'ok':True})
        for name in (ACCESS,REFRESH):response.delete_cookie(name,path='/',secure=True,httponly=True,samesite='strict')
        return response

    @app.get('/api/cloud/me')
    def me(request:Request):
        u=request.state.user
        return {k:u[k] for k in ('id','label','role','quota')}

    @app.get('/api/cloud/providers')
    def providers(request:Request):
        choices=[]
        for key in PROVIDERS:
            status=queue.status(key)
            choices.append(dict(public_provider(key),online=status['online'],state=status['state'],
                                ready=bool(status['online'] and status['health'].get('ready')),detail=status['detail']))
        return dict(selected=accounts.selected_provider(),can_select=request.state.user['role']=='admin',
                    scope='new_sessions',providers=choices,automatic_fallback=False)

    @app.post('/api/cloud/admin/provider')
    def select_provider(payload:ProviderChoice,request:Request):
        admin(request)
        # Only new photographs change route. Existing model sessions stay pinned.
        with queue.lock:accounts.select_provider(payload.provider)
        return dict(selected=accounts.selected_provider(),scope='new_sessions',automatic_fallback=False)

    @app.get('/api/health')
    @app.get('/api/v1/health')
    def health(request:Request):
        status=queue.status();ready=status['state'] in ('ready','running') and bool(status['health'].get('ready'))
        return dict(ready=ready,api_version='1',status='ready' if ready else status['state'],
                    engine='e4e / StyleGAN2',model='front_layer16 + lowrank_adapter',native_size=1024,
                    control=CONTROL,features={'raw_model_output':True,'source_color_preservation':True,**CAPABILITIES},authentication='personal_session',
                    cloud=dict(provider=public_provider(accounts.selected_provider()),automatic_fallback=False,accepting_requests=status['online'] and status['state'] not in ('limited','failed'),compute_ready=ready,compute_state=status['state'],detail=status['detail'],queued=status['queued'],progress=status['progress'],worker_update_age_seconds=status['update_age_seconds']))

    @app.get('/api/v1/capabilities')
    def capabilities():return dict(api_version='1',engine='e4e / StyleGAN2',native_size=1024,control=CONTROL,authentication='personal_session')

    def submit(operation,payload,request):
        if operation=='transform' and payload.enhance:raise HTTPException(422,'当前服务提供原生1024输出。')
        with queue.lock:
            provider=queue.provider_for(request.state.user['id'],operation,payload.model_dump())
            availability=queue.status(provider)
            if not availability['online'] or availability['state'] in ('limited','failed'):
                from .progress import issue
                detail=availability['detail'] if availability['online'] else public_provider(provider)['label']+'计算节点暂未连接，请稍后再试。'
                progress=dict(availability['progress'],provider=provider,error=issue(detail,availability['progress'].get('error',{}).get('code') if availability['online'] else 'worker_offline'))
                return JSONResponse({'detail':detail,'progress':progress},status_code=503)
            job=queue.enqueue(request.state.user,operation,payload.model_dump(),nonce(request))
        return JSONResponse({'job_id':job.id,'session_id':job.session,'state':job.state},status_code=202)

    @app.post('/api/prepare')
    @app.post('/api/v1/prepare')
    def prepare(payload:Prepare,request:Request):return submit('prepare',payload,request)

    @app.post('/api/transform')
    @app.post('/api/v1/transform')
    def transform(payload:Transform,request:Request):return submit('transform',payload,request)

    @app.get('/api/cloud/jobs/{jid}')
    def result(jid:str,request:Request):
        queue.sweep()
        with queue.lock:
            j=queue.owned_job(request.state.user['id'],jid)
            detail=j.detail;state=j.state
            if state=='leased':
                worker=queue.workers.get(j.worker,{})
                state=worker.get('state','running')
                detail=worker.get('detail','正在生成')
                if state=='ready':state='running';detail='正在生成原生1024图像'
            images=j.result if j.state=='succeeded' else None
            if images is not None and request.query_params.get('png_deltas')=='1':images=compact_images(images,deltas=True)
            if images is not None and request.query_params.get('image_aliases')!='1':images=expand_images(images)
            return dict(job_id=j.id,state=state,detail=detail,http_status=j.status,result=images,progress=queue.progress(j))

    @app.delete('/api/cloud/jobs/{jid}/result')
    def acknowledge(jid:str,request:Request):
        with queue.lock:
            job=queue.owned_job(request.state.user['id'],jid)
            if job.state=='succeeded':job.result=None
        return {'deleted':True}

    @app.delete('/api/cloud/requests/{request_nonce}')
    def cancel(request_nonce:str,request:Request):
        if not re.fullmatch(r'[A-Za-z0-9_-]{16,100}',request_nonce):raise HTTPException(422,'请求标识无效。')
        queue.cancel(request.state.user['id'],request_nonce);return {'deleted':True}

    @app.delete('/api/sessions/{sid}')
    @app.delete('/api/v1/sessions/{sid}')
    def delete_session(sid:str,request:Request):
        queue.delete_session(request.state.user['id'],sid);return {'deleted':True}

    @app.get('/api/cloud/admin/users')
    def users(request:Request):admin(request);return accounts.list_users()

    @app.post('/api/cloud/admin/invites')
    def invite(payload:Invite,request:Request):
        admin(request);return dict(code=accounts.invite(payload.label,quota=payload.quota,hours=payload.hours))

    @app.delete('/api/cloud/admin/users/{uid}')
    def revoke(uid:str,request:Request):
        actor=admin(request)
        if uid==actor['id']:raise HTTPException(409,'请保留当前管理员访问。')
        accounts.revoke(uid)
        for s in list(queue.sessions.values()):
            if s.owner==uid:queue.delete_session(uid,s.id)
        return {'revoked':True}

    @app.post('/worker/v1/heartbeat')
    def heartbeat(payload:Heartbeat,request:Request):
        if payload.state not in ('sleeping','starting','loading','ready','running','offline','limited','failed'):
            raise HTTPException(422,'节点状态无效。')
        return dict(queue.heartbeat(request.state.worker['id'],payload.state,payload.detail,payload.health,payload.active,payload.progress),epoch=epoch,transport=CAPABILITIES)

    @app.post('/worker/v1/lease')
    async def lease(request:Request):
        worker=request.state.worker['id']
        for _ in range(20):
            task=queue.lease(worker)
            if task:return task
            await asyncio.sleep(1)
        return Response(status_code=204)

    @app.post('/worker/v1/jobs/{jid}/complete')
    def complete(jid:str,payload:Complete,request:Request):
        queue.complete(request.state.worker['id'],jid,payload.lease,payload.status,payload.result,payload.error_code)
        return {'accepted':True}

    @app.get('/login',response_class=HTMLResponse)
    def login():return HTMLResponse((ui/'login.html').read_text(encoding='utf-8'))

    @app.get('/admin',response_class=HTMLResponse)
    def admin_page(request:Request):
        try:
            u=user_for(request)
            if u['role']!='admin':raise HTTPException(403,'需要管理员身份。')
        except HTTPException as exc:
            if exc.status_code==401:return RedirectResponse('/login',status_code=302)
            raise
        return HTMLResponse((ui/'admin.html').read_text(encoding='utf-8'))

    @app.get('/cloud-progress.css')
    def cloud_css():return FileResponse(ui/'cloud-progress.css',media_type='text/css')

    @app.get('/cloud-ui.js')
    def cloud_js():return FileResponse(ui/'cloud-ui.js',media_type='text/javascript')

    @app.get('/')
    def index(request:Request):
        try:user_for(request)
        except HTTPException:return RedirectResponse('/login',status_code=302)
        return RedirectResponse('/人脸年龄变换原型_v5.html?mode=live&experience=mirror&editor=e4e_age',status_code=302)

    @app.get('/{path:path}')
    def frontend(path:str,request:Request):
        file=(web/path).resolve()
        if not file.is_relative_to(web) or not file.is_file():raise HTTPException(404,'页面不存在。')
        if path.endswith('.html'):
            try:user_for(request)
            except HTTPException:return RedirectResponse('/login',status_code=302)
            html=file.read_text(encoding='utf-8').replace('<head>','<head><script src="/cloud-ui.js"></script>')
            return HTMLResponse(html)
        mime='text/javascript' if file.suffix in ('.js','.mjs') else 'application/wasm' if file.suffix=='.wasm' else None
        return FileResponse(file,media_type=mime)
    return app


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--db',default=os.environ.get('FACE_AGE_CLOUD_DB','/var/lib/face-age-cloud/accounts.sqlite'))
    sub=p.add_subparsers(dest='action',required=True)
    serve=sub.add_parser('serve');serve.add_argument('--web',required=True);serve.add_argument('--port',type=int,default=18780)
    serve.add_argument('--public-url',default='https://api.prummn.site')
    invite=sub.add_parser('invite');invite.add_argument('--label',default='演示用户');invite.add_argument('--admin',action='store_true');invite.add_argument('--quota',type=int,default=200)
    worker=sub.add_parser('worker');worker.add_argument('--label',default='yicloud-development');worker.add_argument('--provider',choices=list(PROVIDERS),default='yicloud')
    a=p.parse_args()
    if a.action=='serve':
        import uvicorn
        uvicorn.run(create_app(a.db,a.web,a.public_url),host='127.0.0.1',port=a.port,workers=1,access_log=False,proxy_headers=True,forwarded_allow_ips='127.0.0.1')
    elif a.action=='invite':print(Accounts(a.db).invite(a.label,role='admin' if a.admin else 'user',quota=a.quota))
    elif a.action=='worker':print(json.dumps(Accounts(a.db).worker_create(a.label,a.provider)))

if __name__=='__main__':main()
