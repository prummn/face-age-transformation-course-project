/* Public process journal; personal credentials remain in HttpOnly cookies. */
(() => {
  'use strict';
  const rawFetch=window.fetch.bind(window);
  let refreshing=null, panel, host, dialog, currentHealth=null, mounted=false;
  const flow={request:null,active:false,status:'idle',operation:null,target:null,spent:0,start:0,progress:null,error:null,detail:'',history:[],job:null};
  window.AgeCloud={enabled:true,progress:null};
  let providerInfo=null,providerBusy=false;
  const providerNames={yicloud:'仪电 · 免费',suanjia:'算家云 · 付费'};
  async function loadProviders(){
    try{const r=await fetch('/api/cloud/providers');if(r.ok){providerInfo=await r.json();renderProviders()}}catch{}
  }
  function renderProviders(){
    if(!providerInfo)return;
    document.querySelectorAll('.cp-provider').forEach(box=>{
      const current=box.querySelector('.cp-provider-current');current.textContent='新照片使用：'+providerNames[providerInfo.selected];
      const options=box.querySelector('select');options.hidden=!providerInfo.can_select;
      if(document.activeElement!==options){
        options.replaceChildren(...providerInfo.providers.map(p=>{const o=document.createElement('option');o.value=p.id;o.textContent=`${providerNames[p.id]} · ${p.ready?'已就绪':p.online?'在线／按需准备':'未连接'}`;return o}));options.value=box.dataset.choice||providerInfo.selected;
      }
      options.disabled=providerBusy||flow.active;
      const button=box.querySelector('button');button.hidden=!providerInfo.can_select;button.disabled=providerBusy||flow.active;
      const selected=providerInfo.providers.find(p=>p.id===providerInfo.selected);
      box.querySelector('.cp-provider-note').textContent=(selected?.note||'')+' 不自动跨平台回退。切换仅影响新照片，当前照片继续使用原平台。';
    });
  }
  function mountProviders(target){
    const box=document.createElement('section');box.className='cp-provider';
    box.innerHTML='<strong class="cp-provider-current">正在检查计算平台…</strong><div class="cp-provider-controls"><select aria-label="新照片使用的计算平台" hidden></select><button type="button" hidden>应用平台选择</button></div><p class="cp-provider-note"></p><p class="cp-provider-message" role="status"></p>';
    box.querySelector('select').onchange=e=>{box.dataset.choice=e.target.value};
    box.querySelector('button').onclick=async()=>{
      if(providerBusy||flow.active)return;providerBusy=true;renderProviders();
      const message=box.querySelector('.cp-provider-message');
      try{
        const r=await fetch('/api/cloud/admin/provider',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({provider:box.querySelector('select').value})});
        const data=await r.json();if(!r.ok)throw new Error(data.detail||'切换未完成');
        message.textContent='已设置 '+providerNames[data.selected]+'；重新拍摄或上传的新照片使用此平台。';
        delete box.dataset.choice;await loadProviders();if(window.AgeMirrorAPI){await AgeMirrorAPI.health();currentHealth=AgeMirrorAPI.state.health;render()}
      }catch(e){message.textContent=e.message||'连接中断，请重新检查平台状态。'}
      finally{providerBusy=false;renderProviders()}
    };
    target.append(box);loadProviders();return box;
  }
  window.fetch=async(input,options={})=>{
    const url=new URL(typeof input==='string'?input:input.url,location.href);
    const response=await rawFetch(input,options);
    if(response.status===401&&url.origin===location.origin&&url.pathname.startsWith('/api/')){
      if(!refreshing)refreshing=rawFetch('/auth/refresh',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'}).finally(()=>{refreshing=null});
      const fresh=await refreshing;
      if(fresh.ok)return rawFetch(input,options);
      location.assign('/login');
    }
    return response;
  };
  setInterval(()=>{const api=window.AgeMirrorAPI;if(api&&!api.state.checking&&!flow.active)api.health()},20000);
  const phases={service_check:'正在检查应用服务',uploading:'正在发送照片',submitting_target:'正在提交目标年龄',queued:'请求已接收',dispatching:'计算节点正在确认',gpu_request:'正在申请 GPU',platform_queue:'正在等待平台分配 GPU',starting_backend:'正在启动计算服务',loading_model:'正在加载并预热模型',aligning:'正在对齐人脸与参考估龄',generating:'正在生成年龄图像',receiving:'正在接收并核对结果',ready:'模型已就绪',idle:'生成时自动准备算力',blocked:'计算资源暂不可用',offline:'计算节点暂未连接',failed:'本次处理未完成',succeeded:'请求已完成',cancelled:'本次处理已取消'};
  const issueText={
    quota_memory:['平台内存配额不足','GPU 尚未分配，年龄生成还没有开始。','请稍后重新检查资源，或联系服务管理员处理平台配额。'],
    quota_gpu:['平台 GPU 配额不足','本次申请没有获得可用 GPU。','请联系服务管理员确认配额后，再尝试生成。'],
    quota_other:['计算平台配额不足','本次请求没有获得所需计算资源。','请稍后重新检查资源，或联系服务管理员。'],
    daily_budget:['今日计算额度已用完','服务暂时停止继续申请 GPU。','请联系服务管理员，或在额度恢复后再试。'],
    platform_timeout:['平台排队超时','在本次等待时限内没有获得可用 GPU。','可保留照片，稍后再尝试申请。'],
    worker_offline:['计算节点暂未连接','登录服务正常，计算节点暂时没有响应。','可稍后重新检查连接；持续不可用时请联系管理员。'],
    model_failed:['模型服务未能就绪','计算环境或模型加载没有完成。','请稍后重试；若重复出现，可复制处理记录交给管理员。'],
    session_expired:['本次人脸会话已失效','后台已清除或重建了这次处理会话。','可以使用页面中保留的照片重新开始。'],
    request_expired:['本次等待已超时','在有效时限内没有确认到完整结果。','可保留照片稍后重试，已完成的结果仍可查看。'],
    network_error:['连接暂时中断','目前无法确认后台的最新进度。','请检查网络后再试，页面中已完成的结果仍可查看。'],
    input_invalid:['人脸尚未准备好','选中的人脸或输入没有通过检查。','请重新确认人脸，必要时换一张清晰正脸照片。'],
    generation_failed:['本次生成未完成','后台没有返回完整可用的结果。','可重试本次照片，或先查看已完成的年龄结果。']
  };
  function describeIssue(value,detail=''){
    const error=value||{};let code=error.code;
    if(!issueText[code]){
      if(/内存配额|insufficient group quota.*memory/i.test(detail))code='quota_memory';
      else if(/配额/.test(detail))code='quota_other';
      else if(/今日.*(额度|预算)/.test(detail))code='daily_budget';
      else if(/节点.*(连接|离线)/.test(detail))code='worker_offline';
      else if(/排队.*超时/.test(detail))code='platform_timeout';
      else code='generation_failed';
    }
    const [title,reason,action]=issueText[code];
    return {code,title:error.title||title,reason:error.reason||reason,action:error.action||action,blocks_generation:error.blocks_generation??['quota_memory','quota_gpu','quota_other','daily_budget','platform_timeout','worker_offline','model_failed','session_expired','request_expired','network_error'].includes(code)};
  }
  function stats(){
    try{
      const app=typeof S!=='undefined'?S:null, tasks=app?.tasks?[...app.tasks]:[];
      return {tasks,total:tasks.length,done:tasks.filter(([,v])=>v.state==='done').length,failed:tasks.filter(([,v])=>v.state==='failed').length,hasPhoto:!!app?.original,preparing:!!app?.preparing,generating:!!app?.generating};
    }catch{return {tasks:[],total:0,done:0,failed:0,hasPhoto:false,preparing:false,generating:false}}
  }
  const text=(selector,value)=>{const node=panel?.querySelector(selector);if(node&&node.textContent!==String(value))node.textContent=String(value)};
  const visible=(selector,value)=>{const node=panel?.querySelector(selector);if(node)node.hidden=!value};
  const duration=seconds=>{seconds=Math.max(0,Math.floor(seconds||0));const m=Math.floor(seconds/60),s=seconds%60;return `${String(m).padStart(2,'0')}:${String(s).padStart(2,'0')}`};
  function phaseIndex(phase){
    if(['service_check','uploading','queued','dispatching'].includes(phase))return ['service_check','uploading'].includes(phase)?0:1;
    if(['gpu_request','platform_queue','blocked','offline'].includes(phase))return 1;
    if(['starting_backend','loading_model'].includes(phase))return 2;
    if(phase==='aligning')return 3;
    if(['generating','submitting_target','receiving'].includes(phase))return flow.operation==='prepare'?3:4;
    return 0;
  }
  function record(label,at=Date.now(),key=label){
    if(!label||flow.history.some(x=>x.key===key))return;
    flow.history.push({label:String(label).slice(0,180),at,key});flow.history.sort((a,b)=>a.at-b.at);flow.history=flow.history.slice(-32);
  }
  function snapshotAge(){
    const age=flow.progress?.worker_update_age_seconds;
    return typeof age==='number'?age+(flow.sampleAt?(performance.now()-flow.sampleAt)/1000:0):null;
  }
  function currentPhase(){
    if(flow.active)return flow.progress?.phase||flow.localPhase||'queued';
    if(flow.status==='receiving')return 'receiving';
    if(flow.status==='prepared')return 'aligning';
    if(flow.status==='succeeded')return 'succeeded';
    if(flow.status==='cancelled')return 'cancelled';
    const live=currentHealth?.cloud;
    return live?.progress?.phase||(currentHealth?.ready?'ready':{sleeping:'idle',starting:'gpu_request',loading:'loading_model',limited:'blocked',offline:'offline',failed:'failed',running:'generating'}[live?.compute_state]||'offline');
  }
  function healthIssue(){
    const cloud=currentHealth?.cloud;
    if(!cloud||cloud.accepting_requests||currentHealth.ready)return null;
    return describeIssue(cloud.progress?.error,cloud.detail||'计算节点暂未连接');
  }
  function updateBadge(){
    const badge=document.querySelector('#serviceBadge');if(!badge)return;
    const issue=healthIssue();
    const labels={idle:'生成时准备 GPU',ready:'模型已就绪',gpu_request:'正在申请 GPU',platform_queue:'GPU 排队中',starting_backend:'计算服务启动中',loading_model:'模型加载中',aligning:'正在准备人脸',generating:'正在生成年龄',blocked:'计算资源暂不可用',offline:'计算节点未连接'};
    const phase=flow.active?currentPhase():currentHealth?.ready?'ready':currentHealth?.cloud?.progress?.phase||currentPhase();
    const label=flow.active?(labels[phase]||'正在处理'):issue?'服务暂不可用':labels[phase]||'查看处理状态';
    const provider=flow.active?flow.progress?.provider:currentHealth?.cloud?.provider?.id;
    const display=(providerNames[provider]?providerNames[provider]+' · ':'')+label;
    if(badge.textContent!==display)badge.textContent=display;
    badge.setAttribute('aria-label',label+'，查看详细处理状态');
  }
  function syncMount(){
    if(!mounted)return;
    if(dialog.open){panel.hidden=false;return}
    if(panel.parentNode!==host)host.append(panel);
    const view=document.body.dataset.view;
    // Mirror processing is an absolute layer. Mount inside the visible section
    // rather than behind its frozen-photo canvas as a sibling of that layer.
    const stage=document.getElementById(view);
    if(stage&&host.parentNode!==stage)stage.prepend(host);
    const show=view==='s-warp'&&flow.status!=='idle'||['failed','cancelled','partial'].includes(flow.status)&&stats().hasPhoto&&['s-select','s-input'].includes(view);
    host.hidden=!show;panel.hidden=!show;
    if(show&&view==='s-warp')document.body.dataset.cloudProcess='visible';else delete document.body.dataset.cloudProcess;
  }
  function render(){
    if(!mounted)return;
    const data=stats();
    if(!flow.active&&flow.status==='receiving'&&!data.generating){
      if(data.total&&data.done===data.total){flow.status='succeeded';record('本组年龄图像已全部显示',Date.now(),'all-results')}
      else if(data.failed){flow.status='partial';flow.error=flow.error||describeIssue(null)}
    }
    const resource=healthIssue();const error=['failed','partial'].includes(flow.status)?flow.error||describeIssue(null,flow.detail):flow.status==='idle'?resource:null;
    let phase=currentPhase(),index=phaseIndex(phase),title=phases[phase]||'正在处理',subtitle=flow.detail||'';
    const done=flow.status==='succeeded',cancelled=flow.status==='cancelled',failed=!!error;
    if(flow.status==='failed'||flow.status==='partial'){
      const last=flow.progress?.timeline?.filter(x=>!['failed','cancelled','succeeded'].includes(x.phase)).at(-1);
      phase=last?.phase||flow.failedPhase||'gpu_request';index=phaseIndex(phase);
      if(['quota_memory','quota_gpu','quota_other','daily_budget','platform_timeout','worker_offline'].includes(error.code))index=1;
      title=data.done?`${data.done} 个年龄已完成，其余暂未完成`:error.title;subtitle=error.reason;
    }else if(failed){title=error.title;subtitle=error.reason;index=1}
    else if(cancelled){title='已取消本次等待';subtitle='页面已停止等待，新结果不会再加入本次展示。'}
    else if(done){title=`${data.done||data.total} 个年龄结果已完成`;subtitle='可以查看年龄变化、对比原照，或下载原生图像。';index=5}
    else if(flow.status==='prepared'){title=data.preparing?'正在接收并核对人脸结果':'人脸已准备好';subtitle='正在准备所选年龄，完成一张就保留一张。';index=3}
    else if(phase==='generating'||phase==='submitting_target'||phase==='receiving'&&flow.operation==='transform'){
      title=Number.isFinite(flow.target)?`正在生成 ${flow.target} 岁的结果`:'正在生成年龄图像';
      subtitle=phase==='receiving'?'后台已返回图像，正在核对并显示结果。':'每个年龄独立处理，完成的结果会保留在页面中。';index=4;
    }else if(phase==='platform_queue')subtitle='申请已提交，仍在等待平台分配 GPU。此时还没有开始年龄生成。';
    else if(phase==='gpu_request')subtitle='正在申请或复用一张 GPU，分配后会自动继续。';
    else if(phase==='loading_model')subtitle='计算服务已连接，正在加载并预热真实模型。';
    else if(phase==='starting_backend')subtitle='平台正在启动计算任务，推理环境准备好后自动继续。';
    else if(phase==='queued')subtitle=flow.progress?.queue_ahead>0?`应用队列前方还有 ${flow.progress.queue_ahead} 个处理中的或等待的请求。`:'请求已接收，等待计算节点领取。';
    else if(phase==='idle')subtitle='确认照片后自动准备计算资源，打开页面不会占用 GPU。';
    else if(phase==='ready')subtitle='模型已经加载，确认照片后即可进入处理流程。';
    if(flow.checkReady&&failed)subtitle='连接检查已完成，可以重新尝试申请 GPU；这不代表平台已经分配资源。';
    text('.cp-title',title);text('.cp-subtitle',subtitle);
    panel.dataset.active=String(flow.active);panel.setAttribute('aria-busy',String(flow.active));
    const elapsed=flow.spent+(flow.active?(performance.now()-flow.start)/1000:0);
    text('[data-metric-label=time]',flow.request||flow.spent?'处理已用时':'状态更新');
    text('[data-metric-value=time]',flow.request||flow.spent?duration(elapsed):currentHealth?.cloud?.worker_update_age_seconds==null?'等待确认':`${Math.floor(currentHealth.cloud.worker_update_age_seconds)} 秒前`);
    text('[data-metric-label=count]',data.total?'年龄结果':flow.status==='idle'?'计算资源':'当前阶段');
    text('[data-metric-value=count]',data.total?`${data.done} / ${data.total}`:flow.status==='idle'?(currentHealth?.ready?'已就绪':failed?'暂不可用':'按需启动'):failed?'等待资源':`${Math.min(5,index+1)} / 5`);
    const labels=['检查与提交请求','准备 GPU','加载与预热','人脸对齐与参考估龄','生成所选年龄'];
    panel.querySelectorAll('.cp-step').forEach((node,i)=>{
      let state='pending';
      if(done)state='done';
      else if(flow.status==='prepared')state=i<3||i===3&&!data.preparing?'done':i===3?'active':'pending';
      else if(i<index)state='done';else if(i===index)state=failed||cancelled?'blocked':flow.active?'active':'pending';
      if(flow.operation==='transform'&&(flow.active||flow.status==='receiving'))state=i<4?'done':flow.active||data.generating?'active':'pending';
      node.dataset.status=state;
      const icon=node.querySelector('.cp-node');const symbol=state==='done'?'✓':state==='blocked'?'!':String(i+1).padStart(2,'0');if(icon.textContent!==symbol)icon.textContent=symbol;
      const label=node.querySelector('.cp-step-title');if(label.textContent!==labels[i])label.textContent=labels[i];
      const note=node.querySelector('.cp-step-note');let copy='';
      if(i===index&&!done){
        if(failed)copy=error.title;
        else if(cancelled)copy='本次请求已结束';
        else if(phase==='platform_queue')copy='平台未提供预计等待时长，可取消本次等待';
        else if(phase==='queued'&&flow.progress?.queue_ahead>0)copy=`应用队列前方 ${flow.progress.queue_ahead} 个请求`;
        else if(flow.active)copy=phases[phase]||'正在处理';
      }
      if(note.textContent!==copy)note.textContent=copy;note.hidden=!copy;
    });
    const age=snapshotAge();const stale=flow.progress?.connection_stale||age>20;
    text('.cp-live',flow.active?stale?'计算节点状态待确认':age==null?'应用队列已连接':`${Math.floor(age)} 秒前更新`:flow.status==='idle'?'服务状态':'记录保留在本页');
    visible('.cp-output',data.total>0);
    const chips=panel.querySelector('.cp-ages');const chipKey=JSON.stringify(data.tasks.map(([t,v])=>[t,v.state]));
    if(chips.dataset.key!==chipKey){chips.replaceChildren(...data.tasks.map(([target,task])=>{const span=document.createElement('span');span.className='cp-age';span.dataset.status=task.state;span.textContent=`${target} 岁${task.state==='done'?' ✓':''}`;span.title=({done:'已显示',running:'处理中',queued:'尚未处理',failed:'暂未完成',cancelled:'未继续生成'})[task.state]||'';return span}));chips.dataset.key=chipKey}
    text('.cp-output-label',`已显示 ${data.done} / ${data.total} 个年龄结果`);
    const bar=panel.querySelector('.cp-count-track');bar.setAttribute('aria-valuemax',String(data.total||1));bar.setAttribute('aria-valuenow',String(data.done));bar.setAttribute('aria-valuetext',`${data.done} 个年龄结果已显示`);
    panel.querySelector('.cp-count-fill').style.width=`${data.total?data.done/data.total*100:0}%`;
    visible('.cp-problem',failed||stale);
    text('.cp-problem strong',failed?error.title:'计算节点的状态更新有延迟');
    text('.cp-problem-reason',failed?error.action:'应用仍在查询进度；暂时不能确认计算节点的最新状态，可以继续等待或取消。');
    const retryAt=flow.progress?.retry_at||currentHealth?.cloud?.progress?.retry_at;
    const retryIn=Number.isFinite(retryAt)?Math.max(0,Math.ceil(retryAt-Date.now()/1000)):0;
    visible('.cp-retry-window',failed&&retryIn>0);
    text('.cp-retry-window',retryIn>0?`服务退避剩余 ${duration(retryIn)}，之后可再尝试申请；这不是 GPU 的预计分配时间。`:'');
    text('.cp-retention',data.hasPhoto?'照片仍保留在当前页面，无需重新拍摄。':'你可以重新拍摄或上传照片。');
    visible('[data-action=cancel]',flow.active);visible('[data-action=retry]',failed||cancelled);
    text('[data-action=retry]',flow.checkReady||!error?.blocks_generation&&data.hasPhoto?'重试本次照片':'重新检查资源');
    visible('[data-action=results]',data.done>0&&!flow.active);text('[data-action=results]',`查看已完成的 ${data.done} 个结果`);
    visible('[data-action=refresh]',flow.status==='idle'&&!flow.active);
    text('.cp-reference',flow.job?'处理编号 '+flow.job.slice(-8):'仅展示真实返回的处理状态');
    const events=flow.history;
    const history=panel.querySelector('.cp-history');const historyKey=JSON.stringify(events);
    if(history.dataset.key!==historyKey){history.replaceChildren(...events.map(e=>{const li=document.createElement('li'),time=document.createElement('time'),span=document.createElement('span');time.textContent=new Date(e.at).toLocaleTimeString('zh-CN',{hour12:false,hour:'2-digit',minute:'2-digit',second:'2-digit'});span.textContent=e.label;li.append(time,span);return li}));history.dataset.key=historyKey}
    renderProviders();updateBadge();syncMount();
  }
  function reset(){Object.assign(flow,{request:null,active:false,status:'idle',operation:null,target:null,spent:0,start:0,progress:null,error:null,detail:'',history:[],job:null,checkReady:false});render()}
  function openStatus(){if(!dialog)return;host.hidden=true;panel.hidden=false;dialog.append(panel);if(!dialog.open)dialog.showModal();render()}
  async function checkResources(){
    const button=panel.querySelector('[data-action=retry]');button.disabled=true;
    try{
      await window.AgeMirrorAPI?.health();currentHealth=window.AgeMirrorAPI?.state.health||currentHealth;
      flow.checkReady=!!currentHealth?.cloud?.accepting_requests;
      record(flow.checkReady?'连接检查完成，可重新尝试申请 GPU':'资源仍不可用，已更新服务状态',Date.now(),'check-'+Date.now());
      if(!flow.checkReady)flow.error=healthIssue()||flow.error;
    }finally{button.disabled=false;render()}
  }
  async function retry(){
    if(flow.active)return;
    const data=stats();const problem=flow.error||healthIssue();
    if(problem?.blocks_generation&&!flow.checkReady){await checkResources();return}
    if(!data.hasPhoto){dialog.close();document.querySelector('#file')?.click();return}
    if(dialog.open)dialog.close();
    const button=document.querySelector('#bSelectConfirm');
    if(button&&!button.disabled){reset();button.click()}
  }
  function cancel(){
    if(!flow.active)return;
    const spent=flow.spent+(performance.now()-flow.start)/1000,history=[...flow.history];
    document.querySelector('#bCancelGenerate')?.click();
    Object.assign(flow,{request:null,active:false,status:'cancelled',spent,history,error:null,checkReady:true});
    record('页面已取消本次等待，照片保留在当前页面');render();
  }
  function processEvent(event){
    const data=event.detail||{};window.AgeCloud.progress=data;
    if(data.type==='cleared'){reset();return}
    if(data.type==='start'){
      if(data.operation==='prepare')reset();
      Object.assign(flow,{request:data.request_id,active:true,status:'active',operation:data.operation,target:data.target_age,start:performance.now(),error:null,progress:null,localPhase:data.phase||(data.operation==='prepare'?'uploading':'submitting_target'),detail:data.detail,checkReady:false});
      record(data.phase==='service_check'?'应用已连接，正在确认计算资源':data.operation==='prepare'?'开始发送选中人脸':`提交 ${data.target_age} 岁目标`,Date.now(),data.request_id+'-start');render();return;
    }
    if(!flow.request||data.request_id!==flow.request)return;
    if(data.job_id)flow.job=data.job_id;
    if(data.type==='accepted')flow.localPhase='queued';
    if(data.progress){
      flow.progress=data.progress;flow.sampleAt=performance.now();
      for(const e of data.progress.timeline||[])record(e.label,e.at*1000,data.request_id+'-'+e.phase+'-'+e.at);
    }
    if(data.type==='update'){
      flow.detail=data.detail||'';
      if(!data.progress){flow.localPhase={queued:'queued',starting:/排队/.test(data.detail||'')?'platform_queue':'gpu_request',loading:'loading_model',running:flow.operation==='prepare'?'aligning':'generating',ready:'generating'}[data.state]||flow.localPhase}
    }
    if(data.type==='end'){
      flow.spent+=(performance.now()-flow.start)/1000;flow.active=false;
      if(data.state==='succeeded'){flow.status=flow.operation==='prepare'?'prepared':'receiving';record(flow.operation==='prepare'?'已收到人脸准备结果':`已收到 ${flow.target} 岁图像`,Date.now(),data.request_id+'-end')}
      else if(data.state==='cancelled'){flow.status='cancelled';record('本次等待已取消',Date.now(),data.request_id+'-end')}
      else{flow.failedPhase=flow.progress?.phase||flow.localPhase;flow.status='failed';flow.error=describeIssue(flow.progress?.error,data.detail);flow.detail=data.detail||flow.error.reason;record(flow.error.title,Date.now(),data.request_id+'-error')}
    }
    render();
  }
  window.addEventListener('age-cloud-progress',processEvent);
  window.addEventListener('age-service-state',()=>{currentHealth=window.AgeMirrorAPI?.state.health||currentHealth;render()});
  document.addEventListener('DOMContentLoaded',async()=>{
    const adminCompute=document.querySelector('#computeProvider');if(adminCompute)mountProviders(adminCompute);
    if(!document.querySelector('#s-warp'))return;
    const style=document.createElement('link');style.rel='stylesheet';style.href='/cloud-progress.css';document.head.append(style);
    document.body.dataset.cloudUi='true';
    host=document.createElement('div');host.className='cloud-process-host';host.hidden=true;document.querySelector('main').prepend(host);
    panel=document.createElement('section');panel.id='cloudProcess';panel.className='cloud-process';panel.hidden=true;panel.setAttribute('aria-label','本次处理进度');
    panel.innerHTML=`<div class="cp-overline"><span>时空镜 · 处理进度</span><span class="cp-live"></span></div><h2 class="cp-title" role="status" aria-live="polite" aria-atomic="true"></h2><p class="cp-subtitle"></p><div class="cp-metrics"><div class="cp-metric"><span data-metric-label="time"></span><strong data-metric-value="time"></strong></div><div class="cp-metric"><span data-metric-label="count"></span><strong data-metric-value="count"></strong></div></div><ol class="cp-steps">${Array.from({length:5},()=>'<li class="cp-step"><span class="cp-node" aria-hidden="true"></span><div><p class="cp-step-title"></p><p class="cp-step-note" hidden></p></div></li>').join('')}</ol><div class="cp-output" hidden><p class="cp-output-label"></p><div class="cp-ages"></div><div class="cp-count-track" role="progressbar" aria-label="已经显示的年龄结果"><div class="cp-count-fill"></div></div></div><div class="cp-problem" hidden><strong></strong><p class="cp-problem-reason"></p><p class="cp-retry-window" hidden></p><p class="cp-retention"></p></div><div class="cp-actions"><button type="button" class="cp-primary" data-action="retry" hidden></button><button type="button" data-action="cancel" hidden>取消本次等待</button><button type="button" class="cp-primary" data-action="results" hidden></button><button type="button" data-action="refresh" hidden>刷新服务状态</button></div><details class="cp-record"><summary>查看处理记录</summary><ol class="cp-history"></ol><div class="cp-record-footer"><span class="cp-reference"></span><button type="button" class="cp-copy" data-action="copy">复制诊断信息</button></div></details>`;
    mountProviders(panel);
    host.append(panel);dialog=document.createElement('dialog');dialog.className='cloud-status-dialog';dialog.setAttribute('aria-label','服务与处理状态');
    const close=document.createElement('button');close.className='cp-dialog-close';close.textContent='×';close.setAttribute('aria-label','关闭处理状态');close.onclick=()=>dialog.close();dialog.append(close);document.body.append(dialog);
    dialog.addEventListener('close',()=>{host.append(panel);render()});dialog.addEventListener('click',e=>{if(e.target===dialog)dialog.close()});
    panel.querySelector('[data-action=retry]').onclick=retry;panel.querySelector('[data-action=cancel]').onclick=cancel;
    panel.querySelector('[data-action=results]').onclick=()=>{if(dialog.open)dialog.close();document.querySelector('#bShowResults')?.click();render()};
    panel.querySelector('[data-action=refresh]').onclick=async()=>{await window.AgeMirrorAPI?.health();currentHealth=window.AgeMirrorAPI?.state.health;render()};
    panel.querySelector('[data-action=copy]').onclick=async()=>{
      const info={time:new Date().toISOString(),page:location.origin,reference:flow.job||null,state:flow.status,phase:currentPhase(),issue:(flow.error||healthIssue())?.code||null,elapsed_seconds:Math.round(flow.spent+(flow.active?(performance.now()-flow.start)/1000:0)),events:flow.history.map(({label,at})=>({label,time:new Date(at).toISOString()}))};
      if(typeof S!=='undefined')info.completed_targets=[...S.results].map(([target,image])=>({target_age:target,model_seconds:image.ageMeta?.elapsed_seconds??null,request_seconds:image.ageMeta?.client_request_seconds??null,decode_seconds:image.ageMeta?.client_decode_seconds??null,total_seconds:Number(((S.tasks.get(target)?.elapsed||0)/1000).toFixed(3))}));
      try{await navigator.clipboard.writeText(JSON.stringify(info,null,2));text('[data-action=copy]','已复制')}catch{text('[data-action=copy]','复制未获授权')}
    };
    document.querySelector('#serviceBadge')?.addEventListener('click',e=>{e.stopImmediatePropagation();openStatus()},true);
    if(document.querySelector('#servicePanel')){
      const row=document.createElement('p');row.className='cp-admin-row';
      const status=document.createElement('button');status.type='button';status.textContent='查看服务状态';status.onclick=()=>{document.querySelector('#bInfoClose')?.click();openStatus()};row.append(status);
      const admin=document.createElement('a');admin.href='/admin';admin.textContent='访问管理';admin.hidden=true;row.append(admin);
      const logout=document.createElement('button');logout.textContent='退出登录';logout.type='button';logout.onclick=async()=>{await window.AgeMirrorAdapters?.clear();await rawFetch('/auth/logout',{method:'POST'});location.assign('/login')};row.append(logout);document.querySelector('#servicePanel').append(row);
      try{const r=await fetch('/api/cloud/me'),u=await r.json();admin.hidden=u.role!=='admin'}catch{}
    }
    mounted=true;currentHealth=window.AgeMirrorAPI?.state.health||currentHealth;
    new MutationObserver(()=>{if(!stats().hasPhoto&&flow.status!=='idle'&&!flow.active)reset();else render()}).observe(document.body,{attributes:true,attributeFilter:['data-view']});
    setInterval(render,1000);setInterval(loadProviders,20000);render();
  });
  document.addEventListener('click',event=>{
    if(!window.FaceAgeNative?.savePng)return;
    const link=event.target.closest?.('a[download]');if(!link)return;event.preventDefault();
    rawFetch(link.href).then(r=>r.blob()).then(blob=>{const reader=new FileReader();reader.onload=()=>FaceAgeNative.savePng(String(reader.result),link.download||'face-age.png');reader.readAsDataURL(blob)});
  },true);
})();
