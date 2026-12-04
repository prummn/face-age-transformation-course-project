"""Persistent hashed credentials; transient images and leases stay in memory."""
from __future__ import annotations
from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import secrets
import sqlite3
import threading
import time
from fastapi import HTTPException
from .progress import PHASES, clean_report, issue
from .providers import PROVIDERS
from .transport import compact_images


def digest(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def secret(prefix=''):
    return prefix+secrets.token_urlsafe(32)


class Accounts:
    def __init__(self, path, clock=time.time):
        self.clock=clock
        Path(path).parent.mkdir(parents=True,exist_ok=True)
        self.db=sqlite3.connect(path,check_same_thread=False,isolation_level=None)
        self.db.row_factory=sqlite3.Row
        self.lock=threading.RLock()
        self.db.executescript('''
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS users(id TEXT PRIMARY KEY,label TEXT,role TEXT,quota INTEGER,revoked INTEGER DEFAULT 0);
        CREATE TABLE IF NOT EXISTS invites(hash TEXT PRIMARY KEY,label TEXT,role TEXT,quota INTEGER,expires REAL,used INTEGER DEFAULT 0);
        CREATE TABLE IF NOT EXISTS devices(id TEXT PRIMARY KEY,user_id TEXT,refresh_hash TEXT UNIQUE,expires REAL,revoked INTEGER DEFAULT 0);
        CREATE TABLE IF NOT EXISTS access(hash TEXT PRIMARY KEY,device_id TEXT,expires REAL);
        CREATE TABLE IF NOT EXISTS workers(id TEXT PRIMARY KEY,label TEXT,key_hash TEXT UNIQUE,revoked INTEGER DEFAULT 0);
        CREATE TABLE IF NOT EXISTS usage(user_id TEXT,day TEXT,count INTEGER,PRIMARY KEY(user_id,day));
        CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY,value TEXT);
        ''')
        if 'provider' not in {row[1] for row in self.db.execute('PRAGMA table_info(workers)')}:
            self.db.execute("ALTER TABLE workers ADD COLUMN provider TEXT NOT NULL DEFAULT 'yicloud'")
        Path(path).chmod(0o600)

    @contextmanager
    def transaction(self):
        with self.lock:
            self.db.execute('BEGIN IMMEDIATE')
            try:
                yield self.db
                self.db.execute('COMMIT')
            except BaseException:
                self.db.execute('ROLLBACK');raise

    def invite(self,label='演示用户',role='user',quota=200,hours=24):
        if role not in ('user','admin') or not 1<=quota<=10000 or not 0<hours<=720:
            raise ValueError('Invalid invitation settings')
        code='fa_inv_'+secrets.token_urlsafe(18)
        with self.transaction() as db:
            db.execute('INSERT INTO invites(hash,label,role,quota,expires) VALUES(?,?,?,?,?)',
                       (digest(code),label[:80],role,quota,self.clock()+hours*3600))
        return code

    def _tokens(self,db,device):
        access,refresh=secret('fa_access_'),secret('fa_refresh_')
        db.execute('UPDATE devices SET refresh_hash=?,expires=? WHERE id=?',
                   (digest(refresh),self.clock()+14*86400,device))
        db.execute('DELETE FROM access WHERE device_id=? OR expires<?',(device,self.clock()))
        db.execute('INSERT INTO access VALUES(?,?,?)',(digest(access),device,self.clock()+900))
        return dict(access_token=access,refresh_token=refresh,expires_in=900,refresh_expires_in=14*86400)

    def activate(self,code):
        with self.transaction() as db:
            row=db.execute('SELECT * FROM invites WHERE hash=?',(digest(code),)).fetchone()
            if not row or row['used'] or row['expires']<=self.clock():
                raise HTTPException(401,'激活码无效、已使用或已过期。')
            user,device=secret('u_'),secret('d_')
            db.execute('UPDATE invites SET used=1 WHERE hash=?',(digest(code),))
            db.execute('INSERT INTO users VALUES(?,?,?,?,0)',(user,row['label'],row['role'],row['quota']))
            db.execute('INSERT INTO devices VALUES(?,?,NULL,?,0)',(device,user,self.clock()))
            tokens=self._tokens(db,device)
            return tokens

    def refresh(self,refresh):
        with self.transaction() as db:
            row=db.execute('''SELECT d.* FROM devices d JOIN users u ON u.id=d.user_id
                WHERE d.refresh_hash=? AND d.revoked=0 AND u.revoked=0 AND d.expires>?''',
                (digest(refresh),self.clock())).fetchone()
            if not row:raise HTTPException(401,'登录已过期，请重新激活或登录。')
            return self._tokens(db,row['id'])

    def user(self,access):
        with self.lock:
            row=self.db.execute('''SELECT u.*,d.id AS device_id FROM access a
                JOIN devices d ON d.id=a.device_id JOIN users u ON u.id=d.user_id
                WHERE a.hash=? AND a.expires>? AND d.revoked=0 AND u.revoked=0''',
                (digest(access),self.clock())).fetchone()
        if not row:raise HTTPException(401,'请先激活或登录。')
        return dict(row)

    def logout(self,access,refresh=''):
        try:user=self.user(access)
        except HTTPException:
            with self.lock:
                row=self.db.execute('SELECT id AS device_id,user_id AS id FROM devices WHERE refresh_hash=? AND revoked=0',(digest(refresh),)).fetchone()
            if not row:return None
            user=dict(row)
        with self.transaction() as db:db.execute('UPDATE devices SET revoked=1 WHERE id=?',(user['device_id'],))
        return user['id']

    def worker_create(self,label,provider='yicloud'):
        if provider not in PROVIDERS:raise ValueError('Unknown provider')
        value=secret('fa_worker_');worker=secret('w_')
        with self.transaction() as db:db.execute('INSERT INTO workers(id,label,key_hash,revoked,provider) VALUES(?,?,?,0,?)',(worker,label[:80],digest(value),provider))
        return dict(worker_id=worker,token=value)

    def selected_provider(self):
        with self.lock:row=self.db.execute("SELECT value FROM settings WHERE key='compute_provider'").fetchone()
        return row['value'] if row and row['value'] in PROVIDERS else 'yicloud'

    def select_provider(self,provider):
        if provider not in PROVIDERS:raise HTTPException(422,'计算平台不存在。')
        with self.transaction() as db:
            db.execute("INSERT INTO settings VALUES('compute_provider',?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",(provider,))

    def worker_provider(self,worker):
        with self.lock:row=self.db.execute('SELECT provider FROM workers WHERE id=? AND revoked=0',(worker,)).fetchone()
        return row['provider'] if row else None

    def worker(self,token):
        with self.lock:row=self.db.execute('SELECT * FROM workers WHERE key_hash=? AND revoked=0',(digest(token),)).fetchone()
        if not row:raise HTTPException(401,'需要有效计算节点身份。')
        return dict(row)

    def charge(self,user):
        day=time.strftime('%Y-%m-%d',time.gmtime(self.clock()))
        with self.transaction() as db:
            row=db.execute('SELECT count FROM usage WHERE user_id=? AND day=?',(user['id'],day)).fetchone()
            count=row['count'] if row else 0
            if count>=user['quota']:raise HTTPException(429,'今日生成额度已用完，请联系管理员。')
            db.execute('INSERT INTO usage VALUES(?,?,?) ON CONFLICT(user_id,day) DO UPDATE SET count=excluded.count',
                       (user['id'],day,count+1))

    def list_users(self):
        with self.lock:return [dict(x) for x in self.db.execute('SELECT id,label,role,quota,revoked FROM users')]

    def revoke(self,user_id):
        with self.transaction() as db:db.execute('UPDATE users SET revoked=1 WHERE id=?',(user_id,))


@dataclass
class Session:
    id: str
    owner: str
    worker: str | None = None
    remote: str | None = None
    cancelled: bool = False
    touched: float = field(default_factory=time.time)
    provider: str = 'yicloud'


@dataclass
class Job:
    id: str
    owner: str
    nonce: str
    session: str
    operation: str
    payload: dict
    created: float
    expires: float
    state: str='queued'
    worker: str | None=None
    lease: str | None=None
    lease_until: float=0
    result: dict | None=None
    status: int=200
    detail: str='等待计算节点'
    request_hash: str=''
    timeline: list=field(default_factory=list)
    error_code: str | None=None


class Queue:
    def __init__(self,accounts,clock=time.time,max_bytes=256*1024*1024):
        self.accounts=accounts;self.clock=clock;self.max_bytes=max_bytes
        self.lock=threading.RLock();self.jobs={};self.sessions={};self.tombstones={};self.workers={};self.cleanups={}

    def _bytes(self):
        return sum(len(json.dumps(j.payload,ensure_ascii=False).encode())+len(json.dumps(j.result,ensure_ascii=False).encode()) for j in self.jobs.values())

    def sweep(self):
        now=self.clock()
        with self.lock:
            for job in list(self.jobs.values()):
                if job.state not in ('succeeded','failed','cancelled') and (job.expires<now or job.worker and job.lease_until<now):
                    self._delete_session(self.sessions[job.session],keep_job=job.id)
                    job.state='failed';job.status=503;job.detail='计算任务超时或连接中断，请重新生成。';job.payload={};job.result=None;job.error_code='request_expired'
                    self.event(job,'failed',job.detail)
                if job.expires<now and job.state=='succeeded':job.result=None
                if job.expires+120<now:self.jobs.pop(job.id,None)
            for session in list(self.sessions.values()):
                if session.touched+1800<now:self._delete_session(session)
                if session.touched+3600<now:self.sessions.pop(session.id,None)
            self.tombstones={k:v for k,v in self.tombstones.items() if v>now}

    def enqueue(self,user,operation,payload,nonce):
        self.sweep();owner=user['id'];now=self.clock()
        raw_hash=digest(json.dumps(payload,sort_keys=True,separators=(',',':')))
        with self.lock:
            if (owner,nonce) in self.tombstones:raise HTTPException(410,'本次处理已取消。')
            for job in self.jobs.values():
                if job.owner==owner and job.nonce==nonce:
                    if job.request_hash!=raw_hash or job.operation!=operation:raise HTTPException(409,'请求标识重复。')
                    return job
            active=[j for j in self.jobs.values() if j.state in ('queued','leased')]
            if len(active)>=8 or sum(j.owner==owner for j in active)>=2:raise HTTPException(429,'已有任务处理中，请稍后重试。')
            if self._bytes()+len(json.dumps(payload).encode())>self.max_bytes:raise HTTPException(429,'服务暂忙，请稍后重试。')
            if operation=='prepare':
                if sum(s.owner==owner and not s.cancelled for s in self.sessions.values())>=2:raise HTTPException(429,'请先清除已有照片会话。')
                session=Session(secret('s_'),owner,touched=now,provider=self.accounts.selected_provider())
            else:
                session=self.owned_session(owner,payload['session_id'])
                if not session.remote:raise HTTPException(409,'人脸尚未准备好。')
            self.accounts.charge(user)
            if operation=='prepare':self.sessions[session.id]=session
            session.touched=now
            job=Job(secret('j_'),owner,nonce,session.id,operation,dict(payload),now,now+900,request_hash=raw_hash)
            self.jobs[job.id]=job
            self.event(job,'queued','应用已接收请求，等待计算节点领取',now)
            return job

    def event(self,job,phase,detail,at=None):
        if phase not in PHASES:return
        at=self.clock() if at is None else max(job.created,min(at,self.clock()))
        if job.timeline and job.timeline[-1]['phase']==phase:return
        job.timeline.append(dict(phase=phase,label=PHASES[phase],detail=detail[:160],at=at))
        job.timeline=job.timeline[-24:]

    def owned_session(self,owner,sid):
        session=self.sessions.get(sid)
        if not session or session.owner!=owner:raise HTTPException(404,'会话不存在。')
        if session.cancelled:raise HTTPException(410,'会话已清除，请重新选择照片。')
        return session

    def owned_job(self,owner,jid):
        job=self.jobs.get(jid)
        if not job or job.owner!=owner:raise HTTPException(404,'任务不存在。')
        return job

    def _delete_session(self,session,keep_job=None):
        session.cancelled=True
        if session.remote and session.worker:
            self.cleanups.setdefault(session.worker,set()).add(session.remote)
        for j in self.jobs.values():
            if j.session==session.id and j.id!=keep_job:
                j.state='cancelled';j.payload={};j.result=None;j.status=410;j.detail='本次处理已取消。'
                self.event(j,'cancelled',j.detail)

    def delete_session(self,owner,sid):
        with self.lock:
            session=self.sessions.get(sid)
            if session and session.owner!=owner:raise HTTPException(404,'会话不存在。')
            if session:self._delete_session(session)

    def cancel(self,owner,nonce):
        with self.lock:
            if (owner,nonce) not in self.tombstones and sum(k[0]==owner for k in self.tombstones)>=1000:raise HTTPException(429,'请求过于频繁，请稍后重试。')
            self.tombstones[(owner,nonce)]=self.clock()+1800
            for j in self.jobs.values():
                if j.owner==owner and j.nonce==nonce:
                    if j.state=='failed':
                        self._delete_session(self.sessions[j.session],keep_job=j.id)
                        continue
                    j.state='cancelled';j.payload={};j.result=None;j.status=410;j.detail='本次处理已取消。'
                    if j.operation=='prepare':self._delete_session(self.sessions[j.session])
                    elif self.sessions[j.session].worker and self.sessions[j.session].remote:
                        # DELETE invalidates any in-flight model work for this photo.
                        self._delete_session(self.sessions[j.session])

    def heartbeat(self,worker,state,detail,health,active=None,progress=None):
        self.sweep();now=self.clock()
        with self.lock:
            previous=self.workers.get(worker,{})
            report=clean_report(progress,state,detail,now,previous.get('progress'))
            self.workers[worker]=dict(seen=now,state=state,detail=detail[:160],health=health,progress=report,active_id=None)
            if active:
                j=self.jobs.get(active['id'])
                if j and j.worker==worker and j.lease==active['lease'] and j.state=='leased':
                    j.lease_until=now+90
                    self.workers[worker]['active_id']=j.id
                    self.event(j,report['phase'],detail,report['phase_started_at'])
            cancelled=[j.id for j in self.jobs.values() if j.worker==worker and j.state in ('cancelled','failed')]
            if active and (active.get('id') not in self.jobs or self.jobs[active['id']].lease!=active.get('lease')):cancelled.append(active['id'])
            clean=list(self.cleanups.pop(worker,set()))
            return dict(cancelled=cancelled,delete_sessions=clean)

    def lease(self,worker):
        self.sweep();now=self.clock()
        with self.lock:
            provider=self.accounts.worker_provider(worker)
            if not provider:return None
            if any(j.worker==worker and j.state=='leased' for j in self.jobs.values()):return None
            for j in self.jobs.values():
                if j.state!='queued':continue
                s=self.sessions[j.session]
                if s.provider!=provider:continue
                if s.cancelled or s.worker and s.worker!=worker:continue
                j.state='leased';j.worker=worker;j.lease=secret();j.lease_until=now+90;s.worker=worker
                self.event(j,'dispatching','计算节点已领取请求',now)
                payload=dict(j.payload)
                if j.operation=='transform':payload['session_id']=s.remote
                return dict(id=j.id,lease=j.lease,operation=j.operation,payload=payload,session_id=s.remote)
            return None

    def complete(self,worker,jid,lease,status,result,error_code=None):
        self.sweep()
        with self.lock:
            j=self.jobs.get(jid)
            if not j or j.worker!=worker or j.lease!=lease:raise HTTPException(404,'任务不存在。')
            s=self.sessions[j.session]
            if j.state=='succeeded' and not s.cancelled:return
            if j.state!='leased' or s.cancelled:raise HTTPException(410,'本次处理已取消或已失效。')
            j.payload={}
            if not 200<=status<300:
                if j.operation=='prepare':self._delete_session(s,keep_job=j.id)
                j.state='failed';j.status=status if status in (410,413,422,429,503) else 503
                j.detail=result.get('detail','本次生成失败，请重试。')
                if not isinstance(j.detail,str):j.detail='本次生成失败，请重试。'
                j.detail=j.detail[:250]
                j.error_code=issue(j.detail,error_code,j.status)['code']
                self.event(j,'failed',j.detail)
                return
            if j.operation=='prepare':
                remote=result.get('session_id','')
                if not isinstance(remote,str) or not 16<=len(remote)<=128:raise HTTPException(422,'对齐服务未返回有效会话。')
                s.remote=remote;result=dict(result,session_id=s.id)
            try:result=compact_images(result)
            except (TypeError,ValueError):raise HTTPException(422,'图像传输引用无效。') from None
            if self._bytes()+len(json.dumps(result).encode())>self.max_bytes:
                self._delete_session(s,keep_job=j.id);j.state='failed';j.status=503;j.detail='服务暂忙，请重试。';return
            j.result=result;j.state='succeeded';j.detail='已完成';s.touched=self.clock();j.expires=self.clock()+120
            self.event(j,'succeeded','本次请求已完成')

    def progress(self,job):
        now=self.clock()
        worker=self.workers.get(job.worker,{})
        active=worker.get('active_id')==job.id and worker.get('seen',0)+40>now
        if job.state in ('failed','cancelled','succeeded'):
            phase=job.state
        elif job.state=='queued':phase='queued'
        else:phase=worker.get('progress',{}).get('phase','dispatching') if active else 'dispatching'
        report=worker.get('progress',{}) if active or job.state=='failed' else {}
        started=next((e['at'] for e in reversed(job.timeline) if e['phase']==phase),job.created)
        ahead=None
        if job.state=='queued':
            ahead=sum(j.id!=job.id and self.sessions[j.session].provider==self.sessions[job.session].provider and (j.state=='leased' or j.state=='queued' and j.created<=job.created) for j in self.jobs.values())
        data=dict(phase=phase,label=PHASES.get(phase,'等待状态更新'),operation=job.operation,provider=self.sessions[job.session].provider,
                  elapsed_seconds=round(max(0,now-job.created),1),phase_elapsed_seconds=round(max(0,now-started),1),
                  queue_ahead=ahead,queue_position=ahead+1 if ahead is not None else None,
                  worker_update_age_seconds=round(max(0,now-worker['seen']),1) if worker else None,
                  connection_stale=bool(job.worker and worker.get('seen',0)+20<now),
                  retry_at=report.get('retry_at'),timeline=list(job.timeline))
        if job.state=='failed':data['error']=issue(job.detail,job.error_code,job.status)
        elif job.state=='cancelled':data['error']=issue(code='cancelled')
        elif report.get('error'):data['error']=report['error']
        return data

    def provider_for(self,owner,operation,payload):
        with self.lock:
            if operation=='transform':return self.owned_session(owner,payload['session_id']).provider
            return self.accounts.selected_provider()

    def status(self,provider=None):
        self.sweep();now=self.clock()
        with self.lock:
            provider=provider or self.accounts.selected_provider()
            online=[x for key,x in self.workers.items() if x['seen']+40>now and self.accounts.worker_provider(key)==provider]
            best=next((x for x in online if x['state'] in ('ready','running')),online[0] if online else {})
            return dict(online=bool(online),state=best.get('state','offline'),detail=best.get('detail','计算节点暂未连接。'),
                        health=best.get('health',{}),progress=best.get('progress',{}),update_age_seconds=round(max(0,now-best['seen']),1) if best else None,queued=sum(j.state=='queued' and self.sessions[j.session].provider==provider for j in self.jobs.values()))
