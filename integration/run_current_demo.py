"""Run the restored e4e demo directly on an allocated CUDA host; loopback only."""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from urllib.request import build_opener,ProxyHandler

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--engine',choices=['e4e_target_age','e4e_minus12'],default='e4e_target_age')
    p.add_argument('--device',type=int,default=0,help='Index within the already allocated CUDA_VISIBLE_DEVICES; use only an idle/assigned device')
    p.add_argument('--port',type=int,default=65512)
    p.add_argument('--backend-port',type=int,default=8765)
    p.add_argument('--gallery-only',action='store_true')
    p.add_argument('--duration',type=int,default=3600,help='Seconds; default releases this demo after one hour')
    a=p.parse_args()
    if a.gallery_only:
        from gateway import make_server
        with make_server(a.port,'http://127.0.0.1:1') as server:
            print(f'Gallery: http://localhost:{a.port}/age-target-comparison/ (no GPU)',flush=True)
            print(f'Teacher brief: http://localhost:{a.port}/teacher-brief/',flush=True)
            try:server.serve_forever()
            except KeyboardInterrupt:pass
        return
    if a.duration<0 or a.device<0:p.error('duration and device must be nonnegative')
    if a.port==a.backend_port:p.error('Page and backend ports must differ')
    from e4e_live import verify_assets
    verify_assets()
    if a.engine=='e4e_target_age':
        from e4e_target_live import verify_target_assets
        verify_target_assets()
    for port in [a.port,a.backend_port]:
        with socket.socket() as s:s.bind(('127.0.0.1',port))
    # A child receives one device selected from the existing allocation. This
    # process never guesses a physical free GPU or overrides platform assignments.
    visible=os.environ.get('CUDA_VISIBLE_DEVICES')
    assigned=[v.strip() for v in visible.split(',') if v.strip()] if visible is not None else None
    if assigned is not None and a.device>=len(assigned):raise ValueError('Device exceeds current CUDA allocation')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=assigned[a.device] if assigned is not None else str(a.device),FACE_AGE_DEVICE='cuda:0',FACE_AGE_ENGINE=a.engine,FACE_AGE_QUALITY='original',FACE_AGE_BASE=str(ROOT/'deployment/model-files/face-age'),FACE_AGE_STABLE_NUMERICS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',HF_HUB_OFFLINE='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
    # The local same-origin page may call legacy /api paths; versioned native
    # clients receive a token through the gateway without exposing it in HTML.
    if os.environ.get('FACE_AGE_API_TOKEN'):
        env['FACE_AGE_CLIENT_API_TOKEN'] = os.environ['FACE_AGE_API_TOKEN']
    run=ROOT/'deployment/local-runs'/time.strftime('%Y%m%d-%H%M%S');run.mkdir(parents=True,exist_ok=False)
    env['FACE_AGE_RUN_DIR']=str(run)
    processes=[]
    def stop(*unused):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,stop)
    try:
        with (run/'backend.log').open('wb') as log:
            backend=subprocess.Popen([sys.executable,'-u',str(ROOT/'integration/backend.py'),'--port',str(a.backend_port)],env=env,stdout=log,stderr=subprocess.STDOUT)
        processes.append(backend)
        print('Loading; log: '+str(run/'backend.log'),flush=True)
        opener=build_opener(ProxyHandler({}));deadline=time.monotonic()+300
        while time.monotonic()<deadline:
            if backend.poll() is not None:raise RuntimeError('Backend exited; inspect '+str(run/'backend.log'))
            try:
                from urllib.request import Request
                req=Request(f'http://127.0.0.1:{a.backend_port}/api/health',headers={'Authorization':'Bearer '+env['FACE_AGE_API_TOKEN']} if env.get('FACE_AGE_API_TOKEN') else {})
                with opener.open(req,timeout=2) as r:health=json.load(r)
                if health.get('ready'):break
                if health.get('status') in ['failed','error']:raise RuntimeError(str(health))
            except OSError:pass
            time.sleep(1)
        else:raise TimeoutError('Model startup exceeded five minutes')
        gateway=subprocess.Popen([sys.executable,'-u',str(ROOT/'integration/launch.py'),'--upstream',f'http://127.0.0.1:{a.backend_port}','--port',str(a.port),'--no-browser'],env=env,stdout=(run/'gateway.log').open('wb'),stderr=subprocess.STDOUT)
        processes.append(gateway)
        # Report ready only after the authenticated same-origin path also works.
        gateway_deadline=time.monotonic()+20
        while time.monotonic()<gateway_deadline:
            if gateway.poll() is not None:raise RuntimeError('Gateway exited; inspect '+str(run/'gateway.log'))
            try:
                with opener.open(f'http://127.0.0.1:{a.port}/api/health',timeout=2) as response:
                    if json.load(response).get('ready'):break
            except OSError:pass
            time.sleep(.2)
        else:raise TimeoutError('Gateway not ready; inspect '+str(run/'gateway.log'))
        editor='e4e_age' if a.engine=='e4e_target_age' else 'e4e'
        print(f'Ready: http://localhost:{a.port}/人脸年龄变换原型_v5.html?mode=live&experience=mirror&editor={editor}',flush=True)
        print('Ctrl+C stops only these processes. Runtime limit: '+str(a.duration)+' seconds.',flush=True)
        deadline=time.monotonic()+a.duration if a.duration else None
        while deadline is None or time.monotonic()<deadline:
            if any(proc.poll() is not None for proc in processes):raise RuntimeError('A demo process exited; inspect '+str(run))
            time.sleep(1)
    except KeyboardInterrupt:pass
    finally:
        for proc in reversed(processes):
            if proc.poll() is None:proc.terminate()
        for proc in reversed(processes):
            try:proc.wait(timeout=15)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
        print('Demo stopped; assets and logs retained.',flush=True)


if __name__=='__main__':main()
