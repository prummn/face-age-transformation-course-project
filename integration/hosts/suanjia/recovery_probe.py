"""Private, read-only probe for the Tencent recovery identity."""
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'integration'))
from cloud.agent import exchange


def inspect():
    run=ROOT/'deployment/cloud-agent'
    result=dict(model_ready=False,agent_running=False,cloud_acknowledged=False)
    try:
        config=json.loads((run/'config.json').read_text())
        code,health=exchange(config['backend'],'/api/v1/health',token=config.get('backend_token',''),timeout=5)
        result['model_ready']=code==200 and health.get('ready') is True and health.get('engine')=='e4e / StyleGAN2'
    except (OSError,ValueError,KeyError,RuntimeError):pass
    try:
        receipt=json.loads((run/'connection.json').read_text())
        pid=int(receipt['pid'])
        command=Path('/proc')/str(pid)/'cmdline'
        result['agent_running']=pid>1 and b'integration/cloud/agent.py' in command.read_bytes()
        age=time.time()-float(receipt['acknowledged_at'])
        result['cloud_acknowledged']=result['agent_running'] and -5<=age<45
        result['heartbeat_age_seconds']=round(max(0,age),1)
        result['active']=bool(receipt.get('active'))
    except (OSError,ValueError,KeyError,TypeError):pass
    result['ready']=all(result[k] for k in ('model_ready','agent_running','cloud_acknowledged'))
    return result


if __name__=='__main__':print(json.dumps(inspect()))
