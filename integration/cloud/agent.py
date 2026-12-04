"""Outbound CPU agent. Platform credentials never leave this host."""
from __future__ import annotations
import argparse
import fcntl
import gzip
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener, ProxyHandler, HTTPRedirectHandler

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'integration'))
from cloud.progress import phase_for, issue
from cloud.transport import compact_images, read_gzip

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):return None
OPENER=build_opener(ProxyHandler({}),NoRedirect())


def exchange(url,path,method='GET',body=None,token='',timeout=15,compress_request=False):
    headers={'Content-Type':'application/json','Accept-Encoding':'gzip'}
    if token:headers['Authorization']='Bearer '+token
    data=json.dumps(body,ensure_ascii=False).encode() if body is not None else None
    if compress_request and data is not None and len(data)>=65536:
        compressed=gzip.compress(data,compresslevel=3)
        if len(compressed)<len(data):data=compressed;headers['Content-Encoding']='gzip'
    req=Request(url+path,method=method,headers=headers,data=data)
    try:response=OPENER.open(req,timeout=timeout)
    except HTTPError as error:response=error
    with response:
        raw=response.read(42*1024*1024+1)
        if len(raw)>42*1024*1024:raise RuntimeError('Response exceeds limit')
        encoding=response.headers.get('Content-Encoding','identity').lower()
        if encoding=='gzip':
            try:raw=read_gzip(raw,42*1024*1024)
            except (ValueError,OverflowError):raise RuntimeError('Invalid or oversized gzip response') from None
        elif encoding!='identity':raise RuntimeError('Unsupported response encoding')
        try:payload=json.loads(raw) if raw else {}
        except (ValueError,UnicodeError):payload={'detail':'服务返回内容无效。'}
        return response.status,payload


class Agent:
    def __init__(self,config):
        self.config=config;self.stop=threading.Event();self.cancelled=threading.Event()
        self.lock=threading.RLock();self.active=None;self.state='sleeping';self.detail='生成时自动准备GPU';self.health={}
        self.backend=config.get('backend','http://127.0.0.1:18765')
        self.cloud=config['url'].rstrip('/');self.token=config['token']
        self.provider=config.get('provider','yicloud');self.transport={}
        if self.provider not in ('yicloud','suanjia'):raise ValueError('Unknown provider')
        if not self.cloud.startswith('https://'):raise ValueError('Agent requires HTTPS')
        self.run_dir=ROOT/'deployment/cloud-agent';self.run_dir.mkdir(parents=True,exist_ok=True)
        self.statefile=self.run_dir/'runtime.json';self.owned=None;self.known_sessions=set();self.epoch=None
        self.last_work=time.monotonic();self.platform_polled=0;self.platform_client=None;self.blocked_until=0;self.blocked_detail=''
        if self.statefile.exists():
            state=json.loads(self.statefile.read_text());self.owned=state.get('owned_job_id');self.daily=state.get('daily',{});self.blocked_until=state.get('blocked_until',0);self.blocked_detail=state.get('blocked_detail','')
        else:self.daily={}
        self.accounted=time.monotonic()
        self.phase='idle';self.phase_started_at=time.time()

    def save(self):
        path=self.statefile.with_suffix('.tmp')
        path.write_text(json.dumps(dict(owned_job_id=self.owned,daily=self.daily,blocked_until=self.blocked_until,blocked_detail=self.blocked_detail)),encoding='utf-8');path.chmod(0o600);path.replace(self.statefile)

    def set_state(self,state,detail,health=None,phase=None):
        with self.lock:
            current=phase or phase_for(state,detail)
            if current!=self.phase:self.phase=current;self.phase_started_at=time.time()
            self.state=state;self.detail=detail
            if health is not None:self.health=health

    def api(self,path,body,timeout=30):return exchange(self.cloud,path,'POST',body,self.token,timeout,compress_request=self.transport.get('gzip_requests') is True)

    def delete_backend(self,sid):
        if not re.fullmatch(r'[A-Za-z0-9_-]{16,128}',sid):return
        try:exchange(self.backend,'/api/v1/sessions/'+sid,'DELETE',token=self.config.get('backend_token',''),timeout=6)
        except (OSError,RuntimeError):pass
        self.known_sessions.discard(sid)

    def heartbeat(self):
        while not self.stop.is_set():
            try:
                with self.lock:
                    progress=dict(phase=self.phase,phase_started_at=self.phase_started_at,retry_at=self.blocked_until or None)
                    if self.state in ('limited','failed'):progress['error_code']=issue(self.detail)['code']
                    payload=dict(state=self.state,detail=self.detail,health=self.health,active=self.active,progress=progress)
                status,result=self.api('/worker/v1/heartbeat',payload,timeout=12)
                if status!=200:raise RuntimeError('Worker authentication or service unavailable')
                self.transport=result.get('transport',{}) if isinstance(result.get('transport'),dict) else {}
                if self.epoch and result.get('epoch')!=self.epoch:
                    for sid in list(self.known_sessions):self.delete_backend(sid)
                    if self.active:self.cancelled.set()
                self.epoch=result.get('epoch')
                if self.active and self.active['id'] in result.get('cancelled',[]):self.cancelled.set()
                for sid in result.get('delete_sessions',[]):self.delete_backend(sid)
                # A private, credential-free receipt lets the recovery monitor
                # distinguish a live process from an acknowledged cloud link.
                receipt=self.run_dir/'connection.json'
                temporary=receipt.with_suffix('.tmp')
                temporary.write_text(json.dumps(dict(pid=os.getpid(),acknowledged_at=time.time(),active=bool(self.active),transport=dict(gzip_requests=self.transport.get('gzip_requests') is True,image_aliases=self.transport.get('image_aliases')==1,png_deltas=self.transport.get('png_deltas')==1))))
                temporary.chmod(0o600);temporary.replace(receipt)
            except (OSError,RuntimeError,ValueError):
                # No credentials, image bodies or sensitive URLs are logged.
                print('Cloud heartbeat unavailable; retrying.',flush=True)
            self.stop.wait(5)

    def read_health(self):
        try:
            status,result=exchange(self.backend,'/api/v1/health',token=self.config.get('backend_token',''),timeout=3)
            if status==404:status,result=exchange(self.backend,'/api/health',token=self.config.get('backend_token',''),timeout=3)
            return result if status==200 else {}
        except (OSError,RuntimeError,ValueError):return {}

    def receipt(self):
        path=ROOT/'deployment/current.json'
        return json.loads(path.read_text()) if path.exists() else {}

    def stop_owned(self):
        if not self.owned:return
        if self.receipt().get('job_id')==self.owned:
            log=self.run_dir/'platform-stop.log'
            with log.open('ab') as out:
                subprocess.run([sys.executable,str(ROOT/'integration/deploy_yicloud.py'),'stop'],cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,timeout=90,check=True)
        self.owned=None;self.known_sessions.clear();self.save();self.set_state('sleeping','GPU已释放，生成时自动准备',{})

    def account_runtime(self):
        now=time.monotonic();delta=now-self.accounted;self.accounted=now
        if self.owned:
            day=time.strftime('%Y-%m-%d',time.gmtime())
            self.daily={day:self.daily.get(day,0)+delta};self.save()

    def idle_expired(self):
        return self.provider=='yicloud' and bool(self.owned) and self.active is None and time.monotonic()-self.last_work>=3600

    def ensure_ready(self):
        if self.blocked_until>time.time():raise RuntimeError(self.blocked_detail)
        health=self.read_health()
        if health.get('ready'):
            if health.get('engine')!='e4e / StyleGAN2' or health.get('control',{}).get('kind')!='target_age':
                raise RuntimeError('现有服务配置不符，请联系管理员')
            self.set_state('ready','模型已就绪',health);return
        if self.provider=='suanjia':
            # Paid capacity is enabled manually in the platform console. Never
            # call Yicloud scheduling or a rental API on this fixed backend.
            self.set_state('failed','算家云模型服务未就绪，请管理员开卡并启动模型',{},phase='blocked')
            raise RuntimeError(self.detail)
        self.set_state('starting','正在向计算平台提交单张GPU申请',{},phase='gpu_request')
        before=self.receipt().get('job_id')
        logfile=self.run_dir/'platform-start.log'
        with logfile.open('ab') as out:
            result=subprocess.run([sys.executable,str(ROOT/'integration/deploy_yicloud.py'),'start','--engine','e4e_target_age','--stable-numerics','--max-running-duration','none'],
                                  cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,timeout=180)
        after=self.receipt().get('job_id')
        if after and after!=before:self.owned=after;self.save()
        if result.returncode:raise RuntimeError('平台暂时无法分配GPU，请稍后重试')
        deadline=time.monotonic()+self.config.get('queue_timeout_seconds',660)
        while time.monotonic()<deadline:
            if self.stop.is_set() or self.cancelled.is_set():raise InterruptedError('Task cancelled')
            health=self.read_health();self.account_runtime()
            if health.get('ready'):
                self.set_state('ready','模型已就绪',health);return
            if health.get('status') in ('failed','error'):raise RuntimeError('模型启动失败，请联系管理员')
            if health:self.set_state('loading','计算服务已启动，正在加载并预热模型',health,phase='loading_model')
            elif time.monotonic()-self.platform_polled>15:
                self.platform_polled=time.monotonic();phase=None
                try:
                    from deploy_yicloud import client,recorded_job
                    if self.platform_client is None:self.platform_client=client()
                    api,ctx=self.platform_client
                    record=recorded_job(api,ctx,self.receipt()['job_id']);phase=record.Phase
                    # Quota messages can be a transient queue snapshot. Keep
                    # the same job queued until the configured deadline/cancel.
                except Exception:pass
                if phase in ('Failed','Stopped','Deleted','Succeeded'):
                    raise RuntimeError('平台GPU任务未能就绪，请稍后重试。')
                if phase in ('Running','Starting'):self.set_state('loading','平台正在启动计算任务与推理环境',{},phase='starting_backend')
                elif phase in ('Inqueue','Pending'):self.set_state('starting','计算平台排队中，分配到GPU后自动继续',{},phase='platform_queue')
            self.stop.wait(2)
        self.blocked_until=time.time()+300
        self.blocked_detail='平台排队或模型准备超时，请稍后再试';self.save()
        raise RuntimeError(self.blocked_detail)

    def process(self,job):
        with self.lock:self.active={'id':job['id'],'lease':job['lease']}
        self.cancelled.clear();self.last_work=time.monotonic();remote=job.get('session_id');status=503;result={}
        try:
            self.ensure_ready()
            if self.cancelled.is_set():raise InterruptedError('Task cancelled')
            self.set_state('running','正在对齐人脸并获取参考年龄' if job['operation']=='prepare' else '正在生成原生1024年龄图像',phase='aligning' if job['operation']=='prepare' else 'generating')
            if job['operation'] not in ('prepare','transform'):raise RuntimeError('任务类型无效')
            status,result=exchange(self.backend,'/api/v1/'+job['operation'],'POST',job['payload'],self.config.get('backend_token',''),timeout=160)
            if status==200 and job['operation']=='prepare':
                remote=result.get('session_id')
                if not isinstance(remote,str) or not re.fullmatch(r'[A-Za-z0-9_-]{16,128}',remote):raise RuntimeError('Invalid model session')
                self.known_sessions.add(remote)
            if self.cancelled.is_set():
                if remote:self.delete_backend(remote)
                status=410;result={'detail':'本次处理已取消。'}
        except InterruptedError:
            status=410;result={'detail':'本次处理已取消。'}
        except RuntimeError as error:
            allowed={'算家云模型服务未就绪，请管理员开卡并启动模型','仪电任务池内存配额不足，请稍后重试或联系管理员','仪电任务池配额不足，请稍后重试或联系管理员','平台GPU任务未能就绪，请稍后重试。','平台排队或模型准备超时，请稍后再试','平台暂时无法分配GPU，请稍后重试','今日GPU运行额度已用完','模型启动失败，请联系管理员','现有服务配置不符，请联系管理员'}
            detail=str(error) if str(error) in allowed else '计算资源准备或生成未完成，请稍后重试。'
            status=503;result={'detail':detail}
        except (OSError,ValueError,subprocess.SubprocessError):
            status=503;result={'detail':'计算资源准备或生成未完成，请稍后重试。'}
        try:
            if self.transport.get('image_aliases')==1:result=compact_images(result,deltas=self.transport.get('png_deltas')==1)
            for attempt in range(3):
                try:
                    code,_=self.api('/worker/v1/jobs/'+job['id']+'/complete',dict(lease=job['lease'],status=status,result=result,error_code=issue(result.get('detail',''),status=status)['code'] if status>=400 else None),timeout=60)
                    if code==410 and remote:self.delete_backend(remote)
                    if code in (200,404,410):break
                except (OSError,RuntimeError):pass
                self.stop.wait(2)
        finally:
            with self.lock:self.active=None
            self.last_work=time.monotonic();self.account_runtime()
            if self.blocked_until>time.time():
                self.stop_owned();self.set_state('limited',self.blocked_detail,{})
            else:
                health=self.read_health()
                self.set_state('ready' if health.get('ready') else 'sleeping','模型已就绪' if health.get('ready') else '生成时自动准备GPU',health)

    def run(self):
        if self.blocked_until>time.time():self.set_state('limited',self.blocked_detail,{})
        heartbeat=threading.Thread(target=self.heartbeat,daemon=True);heartbeat.start()
        try:
            while not self.stop.is_set():
                self.account_runtime()
                if self.idle_expired():self.stop_owned()
                if self.state=='limited' and self.blocked_until<=time.time():
                    self.blocked_until=0;self.save();self.set_state('sleeping','生成时自动准备GPU',{})
                if self.state in ('ready','sleeping') or self.provider=='suanjia':
                    health=self.read_health()
                    self.set_state('ready' if health.get('ready') else 'failed' if self.provider=='suanjia' else 'sleeping',
                                   '模型已就绪' if health.get('ready') else '算家云模型服务未就绪，请管理员开卡并启动模型' if self.provider=='suanjia' else '生成时自动准备GPU',health)
                try:
                    status,job=self.api('/worker/v1/lease',{},timeout=30)
                    if status==200:self.process(job)
                    elif status!=204:self.stop.wait(5)
                except (OSError,RuntimeError,ValueError):self.stop.wait(5)
        finally:
            self.stop.set()
            try:self.stop_owned()
            except Exception:print('Owned job release deferred to platform runtime limit.',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True,type=Path);a=p.parse_args()
    config=json.loads(a.config.read_text(encoding='utf-8'))
    lockfile=ROOT/'deployment/cloud-agent/agent.lock';lockfile.parent.mkdir(parents=True,exist_ok=True)
    with lockfile.open('w') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('Agent already running')
        agent=Agent(config)
        def stop(*unused):agent.stop.set();agent.cancelled.set()
        signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
        agent.run()

if __name__=='__main__':main()
