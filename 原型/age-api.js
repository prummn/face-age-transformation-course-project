/* Same-origin adapter for the integrated SAM service. Offline prototype stays explicit. */
(() => {
  'use strict';
  if (new URLSearchParams(location.search).get('mode') !== 'live') return;

  const state = {ready:false, checking:false, error:'', session:null, serial:0, health:null};
  const pending = new Map();
  const strengthControl = {kind:'strength',min:-10,max:10,defaults:[-10,-5,-2.5,0,2.5,5,7.5,10]};
  const requestedEditor = new URLSearchParams(location.search).get('editor');
  const requestedE4E = ['e4e','e4e_age'].includes(requestedEditor);
  const control = () => {
    const offered = state.health?.control || (requestedE4E && requestedEditor!=='e4e_age' ? strengthControl : {kind:'target_age'});
    // The existing engine accepts continuous scales. Expand its legacy seven
    // defaults with one real -2.5 request so the grid has eight generated faces.
    const legacy = [-10,-5,0,2.5,5,7.5,10];
    if (offered.kind === 'strength' && offered.defaults?.length === legacy.length &&
        offered.defaults.every((value,index)=>value===legacy[index]) && offered.min<=-2.5 && offered.max>=-2.5)
      return {...offered,defaults:[...strengthControl.defaults]};
    return offered;
  };
  const strengthMode = () => control().kind === 'strength';
  const $ = selector => document.querySelector(selector);
  const agePresetMarkup = $('#agePresets').innerHTML;
  const targetE4E = () => !strengthMode() && (state.health?.engine === 'e4e / StyleGAN2' || requestedEditor==='e4e_age');

  function display() {
    document.body.dataset.backend = 'live';
    $('#serviceBadge').hidden = false;
    $('#serviceBadge').dataset.ready = String(state.ready);
    $('#serviceBadge').textContent = state.ready ? (strengthMode()?'e4e · 原生 1024':targetE4E()?'目标年龄 · 原生1024':'真实模型 · 原生 1024') : state.checking ? '正在连接模型…' : '模型服务未就绪';
    $('#servicePanel').hidden = false;
    $('#serviceState').textContent = state.ready ? (strengthMode() ? 'e4e＋渐进−12已连接 · 编辑强度控制' : targetE4E()?'年龄生成服务已连接 · 按目标年龄生成':'真实估龄与年龄生成已连接。') : state.error || '正在连接自有推理服务器…';
    if (state.health?.cloud && state.ready && !state.health.ready) {
      $('#serviceBadge').textContent='云服务已连接 · 生成时准备GPU';
      $('#serviceState').textContent=state.health.cloud.detail || '已连接应用服务，生成时自动准备GPU。';
    }
    $('#serviceState').classList.toggle('error',!!state.error);
    $('#bReconnect').disabled = state.checking;
    $('#privacyStorage').textContent = '确认人脸后，将选中人脸及对齐所需的周边区域发送到应用服务与生成主机，仅在本次会话内存中处理。清除或返回主页会请求删除；断线时服务端到期自动清理。已导出的文件会保留。';
    $('#privacyModel').textContent = (strengthMode() ? '当前使用e4e＋StyleGAN2与渐进−12眼镜修正，无老化补偿。负强度年轻化，0为模型重建，正强度老化；强度不对应指定年龄。FairFace只提供原照参考估龄。原生输出1024×1024。' : targetE4E()?'目标年龄参与生成，图中标注请求值；实际年龄外观可能有偏差，儿童及高龄效果因照片而异。原生输出1024×1024。':'当前年龄由 FairFace 提供参考估计，可手动修正。变龄由 SAM 模型生成，原生结果为 1024×1024。')+(state.health?.features?.source_color_preservation?'“保留原肤色”会参考原照色度进行后处理，保留模型结果的明暗与纹理，可切换查看未校正的原始模型结果。':'')+'结果仅模拟年龄外观，不是真实年龄判定或未来容貌预测。';
    $('#privacyCamera').textContent = '电脑 localhost 可调用摄像头；手机摄像头需要可信 HTTPS。上传照片时请确认本人或被摄者同意。';
    $('#capturePrivacy').hidden = false;
    $('#generationModeNote').textContent = strengthMode() ? 'e4e＋渐进−12 · 编辑强度，不是指定年龄 · 原生1024' : targetE4E()?'按目标年龄生成 · 原生1024':'真实模型生成 · 原生 1024×1024';
    $('label[for="currentAgeInput"]').hidden=strengthMode();
    $('#currentAgeInput').closest('.age-edit').hidden=strengthMode();
    if (strengthMode()) {
      $('label[for="currentAgeInput"]').hidden=true;
      $('#currentAgeInput').closest('.age-edit').hidden=true;
      $('#targetEditor summary').textContent='更改编辑强度';
      $('#targetKind').value='age';
      $('#targetKind option[value="age"]').textContent='编辑强度';
      $('#targetKind option[value="delta"]').hidden=true;
      const input=$('#targetAgeInput');input.min=-10;input.max=10;input.step=.5;input.placeholder='−10 至 10，例如 2.5';input.setAttribute('aria-label','添加编辑强度');
      if (!$('#agePresets [data-scales]')) $('#agePresets').innerHTML='<button data-scales="all">完整八档</button><button data-scales="older">只看重建与老化</button>';
      $('#bEditAge').textContent='编辑强度';
      $('#bContinue').textContent='生成这组变化';
    } else {
      $('#targetEditor summary').textContent='更改目标年龄';
      $('#targetKind option[value="age"]').textContent='目标年龄';
      $('#targetKind option[value="delta"]').hidden=false;
      const input=$('#targetAgeInput');input.min=5;input.max=90;input.step=1;input.placeholder='5–90 岁';input.setAttribute('aria-label','添加目标年龄或年龄差');
      if ($('#agePresets [data-scales]')) $('#agePresets').innerHTML=agePresetMarkup;
      $('#bEditAge').textContent='目标年龄设置';
      $('#bContinue').textContent='生成这组年龄';
    }
    window.dispatchEvent(new CustomEvent('age-service-state',{detail:{ready:state.ready,error:state.error}}));
  }

  async function expandImages(payload) {
    if(payload?._image_deltas){
      const specs=payload._image_deltas,spec=specs.image;
      if(Object.keys(specs).length!==1||!spec||spec.base!=='raw_image'||Object.hasOwn(payload,'image'))throw new Error('图像差分无效。');
      const base=await decodeImage(payload.raw_image,1024),difference=await decodeImage(spec.png,1024);
      const g=base.getContext('2d'),pixels=g.getImageData(0,0,1024,1024),delta=difference.getContext('2d').getImageData(0,0,1024,1024);
      for(let i=0;i<pixels.data.length;i+=4)for(let channel=0;channel<3;channel++)pixels.data[i+channel]=(pixels.data[i+channel]+delta.data[i+channel])&255;
      g.putImageData(pixels,0,0);payload={...payload,image:base.toDataURL('image/png')};delete payload._image_deltas;
      base.width=base.height=difference.width=difference.height=0;
    }
    if(!payload || !Object.hasOwn(payload,'_image_aliases'))return payload;
    const aliases=payload._image_aliases,fields=['image','raw_image','native_image','aligned_image','reference_image'];
    if(!aliases || typeof aliases!=='object' || Array.isArray(aliases) || Object.keys(aliases).length>fields.length)throw new Error('图像传输引用无效。');
    const output={...payload};delete output._image_aliases;
    for(const [field,original] of Object.entries(aliases)){
      if(!fields.includes(field)||!fields.includes(original)||Object.hasOwn(output,field)||Object.hasOwn(aliases,original)||typeof output[original]!=='string'||!output[original].startsWith('data:image/png;base64,'))throw new Error('图像传输引用无效。');
      output[field]=output[original];
    }
    return output;
  }

  async function request(path, options={}, timeout=60000, kind='request') {
    const controller = new AbortController();
    pending.set(controller,kind);
    const cloudPost=!!window.AgeCloud && options.method==='POST';
    const nonce=cloudPost?crypto.randomUUID():null;
    let targetAge=null;
    if(cloudPost){try{targetAge=JSON.parse(options.body||'{}').target_age??null}catch{};timeout=Math.max(timeout,900000)}
    const context={request_id:nonce,operation:kind==='prepare'?'prepare':'transform',target_age:targetAge,started_at:Date.now()};
    const notify=data=>{if(cloudPost)window.dispatchEvent(new CustomEvent('age-cloud-progress',{detail:{...context,...data}}))};
    let timedOut=false,jobId=null,finished=false,lastProgress=null,outcome='failed',failure='';
    const timer=setTimeout(()=>{timedOut=true;controller.abort()},timeout);
    const failureFor=(message,progress)=>{
      const error=new Error(message);
      if(progress){error.cloudProgress=progress;error.stopBatch=!!progress.error?.blocks_generation}
      return error;
    };
    try {
      notify({type:'start',state:'uploading',detail:kind==='prepare'?'正在发送选中人脸及对齐所需区域':'正在提交目标年龄'});
      const headers={'Content-Type':'application/json',...(nonce?{'X-Request-ID':nonce}:{}),...options.headers};
      let body=options.body;
      if(cloudPost && state.health?.features?.gzip_requests && typeof body==='string' && body.length>=65536 && typeof CompressionStream==='function'){
        const plain=new Blob([body]);
        const compressed=await new Response(plain.stream().pipeThrough(new CompressionStream('gzip'))).arrayBuffer();
        if(compressed.byteLength<plain.size){body=compressed;headers['Content-Encoding']='gzip';}
      }
      if(controller.signal.aborted)throw new DOMException('Aborted','AbortError');
      const response=await fetch(path,{...options,body,headers,cache:'no-store',signal:controller.signal});
      let payload=await response.json().catch(()=>null);
      if(response.status===202&&payload?.job_id){
        jobId=payload.job_id;
        notify({type:'accepted',state:'queued',detail:'请求已接收，等待计算节点领取',job_id:jobId});
        while(true){
          if(controller.signal.aborted)throw new DOMException('Aborted','AbortError');
          const poll=await fetch('/api/cloud/jobs/'+encodeURIComponent(jobId)+'?image_aliases=1&png_deltas=1',{cache:'no-store',signal:controller.signal});
          const info=await poll.json();
          if(!poll.ok)throw failureFor(info.detail||'任务状态读取失败',info.progress);
          lastProgress=info.progress||null;
          notify({type:'update',state:info.state,detail:info.detail,job_id:jobId,progress:lastProgress});
          if(info.state==='succeeded'){
            payload=await expandImages(info.result);finished=true;
            fetch('/api/cloud/jobs/'+encodeURIComponent(jobId)+'/result',{method:'DELETE',keepalive:true}).catch(()=>{});
            break;
          }
          if(['failed','cancelled'].includes(info.state)){finished=true;throw failureFor(info.detail||'本次处理未完成',lastProgress)}
          await new Promise((resolve,reject)=>{
            const abort=()=>{clearTimeout(wait);reject(new DOMException('Aborted','AbortError'))};
            const wait=setTimeout(()=>{controller.signal.removeEventListener('abort',abort);resolve()},700);
            controller.signal.addEventListener('abort',abort,{once:true});
          });
        }
      }
      if(!response.ok){
        let detail=payload?.detail;
        if(typeof detail!=='string')detail=payload?.message||`服务返回错误（${response.status}）`;
        lastProgress=payload?.progress||lastProgress;
        if(response.status>=500){state.ready=false;state.error=detail;display()}
        throw failureFor(detail,lastProgress);
      }
      if(!payload||typeof payload!=='object')throw new Error('服务返回内容无效，请重新连接。');
      finished=true;outcome='succeeded';
      return payload;
    } catch(error) {
      if(error.cloudProgress)lastProgress=error.cloudProgress;
      if(error.name==='AbortError'){
        outcome=timedOut?'failed':'cancelled';
        failure=timedOut?'服务处理超时，请稍后重试。':'本次处理已取消。';
        lastProgress={...(lastProgress||{}),error:{code:timedOut?'request_expired':'cancelled',blocks_generation:timedOut}};
        throw failureFor(failure,lastProgress);
      }
      if(error instanceof TypeError){
        state.ready=false;state.error='无法连接应用服务，请检查网络后重试。';display();
        lastProgress={...(lastProgress||{}),error:{code:'network_error',blocks_generation:true}};
        failure=state.error;throw failureFor(failure,lastProgress);
      }
      failure=error.message;throw error;
    } finally {
      clearTimeout(timer);pending.delete(controller);
      if(nonce&&!finished)fetch('/api/cloud/requests/'+encodeURIComponent(nonce),{method:'DELETE',keepalive:true}).catch(()=>{});
      notify({type:'end',state:outcome,detail:failure,job_id:jobId,progress:lastProgress,done:true});
    }
  }

  async function health() {
    if (state.checking) return state.ready;
    state.checking=true;state.error='';display();
    try {
      const info = await request('/api/health',{},10000,'health');
      state.health=info;state.ready=info.ready === true || info.cloud?.accepting_requests===true;
      if (!state.ready) state.error=info.cloud?.detail || '模型正在准备，请稍后点击重新连接。';
      if (requestedEditor==='e4e_age' && info.control?.kind !== 'target_age') {state.ready=false;state.error='当前后端尚未切换到目标年龄方案。';}
      if (requestedE4E && info.engine !== 'e4e / StyleGAN2' && info.control?.kind !== 'strength') {state.ready=false;state.error='当前后端不是e4e强度方案，请等待正确模型连接。';}
    } catch(error) {state.ready=false;state.error=error.message;}
    finally {state.checking=false;display();}
    return state.ready;
  }

  function removeSession(id) {
    if (!id) return Promise.resolve();
    const controller=new AbortController(),timer=setTimeout(()=>controller.abort(),8000);
    return fetch(`/api/sessions/${encodeURIComponent(id)}`,{method:'DELETE',cache:'no-store',keepalive:true,signal:controller.signal}).then(response => {
      if (!response.ok) throw new Error('服务器会话清除未确认，将由到期清理机制释放。');
    }).catch(error => {
      state.error='服务器会话清除未确认，将由到期清理机制释放。';
      display();
    }).finally(()=>clearTimeout(timer));
  }

  function cancel() {
    for (const [controller,kind] of pending) if (kind === 'generate') controller.abort();
  }

  function clear() {
    if(window.AgeCloud)window.dispatchEvent(new CustomEvent('age-cloud-progress',{detail:{type:'cleared'}}));
    state.serial++;
    // Cloud requests have a nonce tombstone, so preparing can be cancelled even
    // before the session ID arrives. The legacy local API still needs its late
    // preparation response to delete the newly created session safely.
    for (const [controller,kind] of pending) if (kind === 'generate' || window.AgeCloud && kind === 'prepare') controller.abort();
    const old = state.session;
    state.session=null;
    return removeSession(old);
  }

  async function decodeImage(url, size) {
    if (typeof url !== 'string' || !url.startsWith('data:image/png;base64,')) throw new Error('服务未返回有效的 PNG 图像。');
    const image = new Image();
    image.src=url;
    await image.decode();
    if (size && (image.naturalWidth !== size || image.naturalHeight !== size)) throw new Error(`返回图像尺寸异常，应为 ${size}×${size}。`);
    const output=document.createElement('canvas');
    output.width=image.naturalWidth;output.height=image.naturalHeight;
    output.getContext('2d').drawImage(image,0,0);
    image.src='';
    return output;
  }

  async function prepare({image,face}) {
    const cleanup=clear(),serial=state.serial;
    await cleanup;
    if (serial !== state.serial) throw new Error('本次处理已取消。');
    if (!state.ready && !await health()) {
      const detail=state.error||'模型服务未连接，请在选项中重新连接。';
      if(window.AgeCloud){
        const request_id=crypto.randomUUID(),context={request_id,operation:'prepare',phase:'service_check',started_at:Date.now()};
        window.dispatchEvent(new CustomEvent('age-cloud-progress',{detail:{...context,type:'start',state:'checking',detail:'应用已连接，正在确认计算资源'}}));
        window.dispatchEvent(new CustomEvent('age-cloud-progress',{detail:{...context,type:'end',state:'failed',done:true,detail,progress:state.health?.cloud?.progress||null}}));
      }
      throw new Error(detail);
    }
    if (serial !== state.serial) throw new Error('本次处理已取消。');
    const x = face.x * image.width, y = face.y * image.height;
    const w = face.w * image.width, h = face.h * image.height;
    // YuNet's FFHQ square extends beyond the selected face oval. Keep real
    // source pixels around it: the old narrow crop forced reflected hair and
    // forehead into both the encoder input and the W+ reconstruction target.
    const side = 2.2 * Math.max(w, h), cx = x + w / 2, cy = y + .4 * h;
    const left = Math.max(0, Math.floor(cx - side / 2));
    const top = Math.max(0, Math.floor(cy - side / 2));
    const right = Math.min(image.width, Math.ceil(cx + side / 2));
    const bottom = Math.min(image.height, Math.ceil(cy + side / 2));
    const crop = document.createElement('canvas');
    crop.width = right - left;
    crop.height = bottom - top;
    crop.getContext('2d').drawImage(image, left, top, crop.width, crop.height,
                                    0, 0, crop.width, crop.height);
    const box = {x:(x-left)/crop.width, y:(y-top)/crop.height,
                 w:w/crop.width, h:h/crop.height, id:face.id, manual:!!face.manual};
    const body = JSON.stringify({image:crop.toDataURL('image/png'), face:box});
    crop.width = crop.height = 0;
    if (body.length > 21*1024*1024) throw new Error('照片无损编码后超过处理上限，请裁剪照片或使用尺寸较小的图片。');
    const data=await request('/api/prepare',{method:'POST',body},90000,'prepare');
    if (serial !== state.serial) {await removeSession(data.session_id);throw new Error('本次处理已取消。');}
    if (!data.session_id || data.alignment !== 'sam_ffhq' || !Array.isArray(data.transform?.inverse) || data.transform.inverse.length !== 6 || !data.transform.inverse.every(Number.isFinite)) {
      await removeSession(data.session_id);
      throw new Error('人脸对齐信息无效，请重新选择人脸。');
    }
    let aligned,reference=null;
    try {aligned=await decodeImage(data.aligned_image,256);if(data.reference_image)reference=await decodeImage(data.reference_image,1024);} catch(error) {if(aligned)aligned.width=aligned.height=0;if(reference)reference.width=reference.height=0;await removeSession(data.session_id);throw error;}
    if (serial !== state.serial) {aligned.width=aligned.height=0;if(reference)reference.width=reference.height=0;await removeSession(data.session_id);throw new Error('本次处理已取消。');}
    // The API transform is relative to the uploaded crop. Compose its
    // translation with the original scene before rendering either view.
    const transform = data.transform;
    transform.inverse[4] += left;
    transform.inverse[5] += top;
    if (transform.matrix) {
      const [a,b,c,d] = transform.matrix;
      transform.matrix[4] -= a * left + c * top;
      transform.matrix[5] -= b * left + d * top;
    }
    transform.sourceWidth = image.width;
    transform.sourceHeight = image.height;
    state.session=data.session_id;
    return {face:aligned,referenceFace:reference,transform:data.transform,ageInfo:data.age,meta:data.meta,alignment:data.alignment};
  }

  async function generate({targetAge,requestId}) {
    if (!state.session) throw new Error('本次人脸尚未准备好，请重新选择照片。');
    const serial=state.serial,session=state.session,started=performance.now();
    const data=await request('/api/transform',{method:'POST',body:JSON.stringify({session_id:session,...(strengthMode()?{target_scale:targetAge}:{target_age:targetAge}),request_id:requestId,enhance:false,preserve_color:true})},60000,'generate');
    const requestSeconds=(performance.now()-started)/1000;
    if (serial !== state.serial || session !== state.session) throw new Error('本次处理已取消。');
    if (data.meta?.output_kind !== 'native' || data.width !== 1024 || data.height !== 1024) throw new Error('返回结果不是原生 1024 图像，请重新处理。');
    const output=await decodeImage(data.image,1024);
    let raw=null;
    try {if(data.raw_image) raw=await decodeImage(data.raw_image,1024);}catch(error){output.width=output.height=0;throw error;}
    if (serial !== state.serial || session !== state.session) {output.width=output.height=0;if(raw)raw.width=raw.height=0;throw new Error('本次处理已取消。');}
    output.ageMeta={...data.meta,client_request_seconds:Number(requestSeconds.toFixed(3)),client_decode_seconds:Number(((performance.now()-started)/1000-requestSeconds).toFixed(3))};
    output.ageRaw=raw;
    state.ready=true;state.error='';display();
    return output;
  }

  // Install immediately in live mode. A disconnected service can never become a demo success.
  window.AgeMirrorAdapters={live:true,prepare,generate,cancel,clear,get control(){return control();}};
  window.AgeMirrorAPI={state,health};
  $('#bReconnect').onclick=health;
  $('#serviceBadge').onclick=() => $('#bInfo').click();
  display();
  health();
})();
