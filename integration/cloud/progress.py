"""Public progress vocabulary. Never expose worker keys or raw provider logs."""
from __future__ import annotations
import math

PHASES={
    'queued':'请求已接收', 'dispatching':'等待计算节点确认', 'gpu_request':'正在申请 GPU',
    'platform_queue':'等待平台分配 GPU', 'starting_backend':'正在启动计算服务',
    'loading_model':'正在加载并预热模型', 'aligning':'正在对齐人脸与参考估龄',
    'generating':'正在生成年龄图像', 'ready':'模型已就绪', 'idle':'生成时准备算力',
    'blocked':'计算资源暂不可用', 'failed':'本次处理未完成',
    'succeeded':'请求已完成', 'cancelled':'本次处理已取消', 'offline':'计算节点未连接',
}
STATE_PHASE={'sleeping':'idle','starting':'gpu_request','loading':'loading_model','running':'generating',
             'ready':'ready','limited':'blocked','failed':'failed','offline':'offline'}


def issue(detail='',code=None,status=None):
    text=detail if isinstance(detail,str) else ''
    known={
        'quota_memory':('平台内存配额不足','GPU 尚未分配，年龄生成还没有开始。','请稍后重新检查资源，或联系服务管理员处理平台配额。',True),
        'quota_gpu':('平台 GPU 配额不足','当前没有获准使用的 GPU 额度。','请联系服务管理员确认 GPU 配额，再重新尝试。',True),
        'quota_other':('平台计算配额不足','本次申请没有获得计算资源。','请稍后重新检查资源，或联系服务管理员。',True),
        'platform_timeout':('平台排队超时','在本次等待时限内没有获得可用 GPU。','当前照片可以保留，稍后再尝试申请。',True),
        'daily_budget':('今日计算额度已用完','服务已停止继续申请计算资源。','请联系服务管理员，或在额度恢复后再试。',True),
        'worker_offline':('计算节点暂未连接','应用服务可以访问，但计算节点尚未响应。','可稍后重新检查连接；持续不可用时请联系服务管理员。',True),
        'model_failed':('模型服务未能就绪','计算环境或模型加载没有完成。','请稍后重试；若重复出现，请把处理记录发给管理员。',True),
        'session_expired':('本次人脸会话已失效','后台已清除或重建了这次处理会话。','可以使用页面中保留的照片重新开始。',True),
        'request_expired':('任务连接超时','计算节点未在有效租约内完成或更新状态。','可以保留照片稍后重试。',True),
        'network_error':('连接暂时中断','暂时无法确认后台的最新进度。','请检查网络后重试，已保存到页面的结果仍可查看。',True),
        'cancelled':('已取消本次处理','本次任务不会再发布新的结果。','可保留照片重新开始，或清除本次数据。',False),
        'input_invalid':('照片还没有准备好','选中的人脸或输入参数未能通过检查。','请重新确认人脸，必要时换一张清晰正脸照片。',False),
        'generation_failed':('本次生成未完成','后台没有返回可用结果。','可重试当前照片，已完成的结果仍可查看。',False),
    }
    if code not in known:
        if '内存配额' in text or 'insufficient group quota' in text and 'memory' in text:code='quota_memory'
        elif 'GPU配额' in text or 'GPU 配额' in text:code='quota_gpu'
        elif '配额' in text:code='quota_other'
        elif '今日' in text and ('额度' in text or '预算' in text):code='daily_budget'
        elif '排队' in text and '超时' in text:code='platform_timeout'
        elif '节点' in text and ('连接' in text or '离线' in text):code='worker_offline'
        elif '模型' in text and ('失败' in text or '未能' in text):code='model_failed'
        elif status==410 or '会话' in text and ('失效' in text or '清除' in text):code='session_expired'
        elif status==422:code='input_invalid'
        else:code='generation_failed'
    title,reason,action,blocks=known[code]
    return dict(code=code,title=title,reason=reason,action=action,blocks_generation=blocks)


def phase_for(state,detail='',operation=None):
    if state=='starting' and '排队' in detail:return 'platform_queue'
    if state=='running' and operation=='prepare':return 'aligning'
    return STATE_PHASE.get(state,'dispatching')


def clean_report(value,state,detail,now,previous=None):
    value=value if isinstance(value,dict) else {}
    previous=previous or {}
    phase=value.get('phase')
    if phase not in PHASES:phase=phase_for(state,detail)
    started=value.get('phase_started_at')
    if not isinstance(started,(float,int)) or not math.isfinite(started) or started>now+5:
        started=previous.get('phase_started_at',now) if phase==previous.get('phase') else now
    retry=value.get('retry_at')
    if not isinstance(retry,(float,int)) or not math.isfinite(retry) or retry<now:retry=None
    result=dict(phase=phase,phase_started_at=float(started),retry_at=retry)
    if state in ('limited','failed','offline'):
        result['error']=issue(detail,value.get('error_code'))
    return result
