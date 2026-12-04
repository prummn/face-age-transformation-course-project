"""Tencent-side recovery of a manually powered-on Suanjia instance.

Never calls a rental or power API. A pinned SSH relay is preferred; the platform
menu is used only when that relay is unavailable. Credentials and transcripts
are never logged. Run from the dedicated systemd timer, outside the web server.
"""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import time

ANSI=re.compile(r'\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07]*(?:\x07|\x1b\\)')


class RecoveryError(Exception):
    def __init__(self,phase,detail):
        super().__init__(detail);self.phase=phase;self.detail=detail


def selected_provider(db):
    with sqlite3.connect(Path(db).resolve().as_uri()+'?mode=ro',uri=True,timeout=5) as conn:
        row=conn.execute("SELECT value FROM settings WHERE key='compute_provider'").fetchone()
    return row[0] if row else 'yicloud'


def menu_choice(text,instance):
    """Select the exact provisioned instance, never an assumed first entry."""
    found=[]
    for line in ANSI.sub('',text).splitlines():
        match=re.match(r'^\s*[|│]?\s*[\[(]?\s*(\d+)\s*[\])、.:|│\s]+(.+)$',line)
        # Actual platform rows are "0 INSTANCEID-project-organization".
        # Compare the complete first ID, allowing metadata after its separator.
        if match and re.split(r'[\s|│-]',match[2].strip(),maxsplit=1)[0]==instance:found.append(match[1])
    return found[0] if len(found)==1 else None


def ssh_options(config):
    return ['-F','/dev/null','-o','StrictHostKeyChecking=yes','-o','UpdateHostKeys=no',
            '-o','UserKnownHostsFile='+config['known_hosts'],'-o','ConnectTimeout=8',
            '-o','ServerAliveInterval=10','-o','ServerAliveCountMax=2']


def relay(config,command):
    args=['/usr/bin/ssh',*ssh_options(config),'-T','-o','BatchMode=yes','-o','IdentitiesOnly=yes',
          '-o','HostKeyAlias=face-age-suanjia','-i',config['identity_file'],
          '-p','22240','root@127.0.0.1',command]
    try:
        done=subprocess.run(args,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
                            text=True,timeout=40 if command=='start' else 15)
        if done.returncode:return None
        return json.loads(done.stdout) if command=='probe' else {'start_requested':True}
    except (OSError,ValueError,subprocess.TimeoutExpired):return None


def platform_bootstrap(config):
    import pexpect
    credential_dir=os.environ.get('CREDENTIALS_DIRECTORY')
    password_file=Path(credential_dir)/'platform-password' if credential_dir else Path(config['password_file'])
    password=password_file.read_text().rstrip('\r\n')
    args=[*ssh_options(config),'-tt','-o','PreferredAuthentications=password','-o','PubkeyAuthentication=no',
          '-o','NumberOfPasswordPrompts=1','-p','2020','13835597724@sz-s.suanjiayun.com']
    child=pexpect.spawn('/usr/bin/ssh',args,encoding='utf-8',codec_errors='replace',echo=False,timeout=20)
    try:
        state=child.expect([r'[Pp]assword\s*:',pexpect.EOF,pexpect.TIMEOUT])
        if state!=0:raise RecoveryError('offline','平台入口暂不可达；未申请或启动 GPU。')
        child.sendline(password)
        menu='';choice=None;deadline=time.monotonic()+25
        while time.monotonic()<deadline:
            try:menu+=child.read_nonblocking(16384,timeout=1)
            except pexpect.TIMEOUT:
                choice=menu_choice(menu,config['instance'])
                if choice is not None:break
            except pexpect.EOF:break
            if 'Permission denied' in menu:raise RecoveryError('authentication_failed','平台连接凭据不可用，请管理员更新。')
        if choice is None:raise RecoveryError('offline','未找到指定的已开机实例；未开机、租卡或选择其他实例。')
        # The platform's raw menu needs a separate Enter event. Sending the
        # number and newline together only echoes the input without entering.
        child.send(choice)
        time.sleep(.2)
        child.send('\n')
        # The menu can wait while entering the container. Run only a fixed,
        # explicit command after proving this is an interactive shell.
        if child.expect([r'root@[^\r\n]*[#$] ',pexpect.EOF,pexpect.TIMEOUT],timeout=75)!=0:
            raise RecoveryError('offline','实例终端尚不可用；稍后自动重试。')
        if selected_provider(config['accounts_db'])!='suanjia':
            raise RecoveryError('paused','平台选择已改变，本次启动已取消。')
        command='bash /root/start_face_age.sh start'
        # Split the marker in the command source so echoed input cannot count
        # as successful execution. No account secret enters the shell command.
        marker='FACE_AGE_RECOVERY_'+'EXECUTED'
        child.send(command+"; result=$?; printf '\\n%s%s:%s\\n' FACE_AGE_RECOVERY_ EXECUTED \"$result\"\r")
        index=child.expect([re.escape(marker)+r':(\d+)\r?\n',pexpect.EOF,pexpect.TIMEOUT],timeout=50)
        if index!=0:raise RecoveryError('starting','恢复命令尚未确认；下次检查将核实进程状态。')
        if child.match[1]!='0':raise RecoveryError('blocked','实例启动预检未通过；请检查已分配 GPU、内存和模型日志。')
        child.send('exit\r')
    except (pexpect.ExceptionPexpect,OSError):
        raise RecoveryError('offline','平台终端连接中断；稍后自动重试。') from None
    finally:
        child.close(force=True)


def recover(config,previous):
    provider=selected_provider(config['accounts_db'])
    if provider!='suanjia':return dict(phase='paused',detail='当前未选择算家云，不启动其模型。',provider=provider)
    probe=relay(config,'probe')
    if probe and probe.get('ready'):return dict(phase='ready',detail='模型已就绪，云端心跳已确认。',probe=probe,provider=provider)
    if previous.get('retry_at',0)>time.time() and previous.get('provider')==provider:
        return {**previous,'checked_at':time.time()}
    # Re-read immediately before a side effect, so a recently changed provider
    # does not launch paid-host model work for a new unselected platform.
    if selected_provider(config['accounts_db'])!='suanjia':return dict(phase='paused',detail='平台选择已改变，恢复已取消。')
    if probe is not None:
        started=relay(config,'start')
        if started:return dict(phase='starting',detail='已通过腾讯云恢复模型和代理，等待就绪。',provider=provider)
    platform_bootstrap(config)
    return dict(phase='starting',detail='已通过平台入口恢复管理连接、模型和代理，等待就绪。',provider=provider)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    args=parser.parse_args();config=json.loads(args.config.read_text())
    state=Path(config['state_file']);state.parent.mkdir(parents=True,exist_ok=True)
    with state.with_suffix('.lock').open('w') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        previous=json.loads(state.read_text()) if state.exists() else {}
        try:result=recover(config,previous)
        except RecoveryError as error:
            result=dict(phase=error.phase,detail=error.detail,provider='suanjia',retry_at=time.time()+(600 if error.phase=='authentication_failed' else 60))
        except (OSError,ValueError,sqlite3.Error):
            result=dict(phase='unavailable',detail='恢复服务配置或网络暂不可用，稍后自动检查。',provider='suanjia',retry_at=time.time()+60)
        result['checked_at']=time.time()
        temporary=state.with_suffix('.tmp');temporary.write_text(json.dumps(result,ensure_ascii=False)+'\n')
        temporary.chmod(0o600);temporary.replace(state)
        if result.get('phase')!=previous.get('phase') or result.get('phase')=='starting':
            print(json.dumps({k:result[k] for k in ('phase','detail')},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
