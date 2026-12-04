/* Cloud sessions stay in secure HttpOnly cookies, never in page storage. */
(() => {
  'use strict';
  const rawFetch=window.fetch.bind(window);let refreshing=null;
  window.AgeCloud={enabled:true,progress:null};
  window.fetch=async(input,options={})=>{
    const url=new URL(typeof input==='string'?input:input.url,location.href);
    let response=await rawFetch(input,options);
    if(response.status===401&&url.origin===location.origin&&url.pathname.startsWith('/api/')){
      if(!refreshing)refreshing=rawFetch('/auth/refresh',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'}).finally(()=>{refreshing=null});
      let fresh=await refreshing;
      if(fresh.ok)return rawFetch(input,options);
      location.assign('/login');
    }
    return response;
  };
  setInterval(()=>{const api=window.AgeMirrorAPI;if(api&&!api.state.ready&&!api.state.checking)api.health()},20000);
  let progress;
  document.addEventListener('DOMContentLoaded',async()=>{
    progress=document.createElement('div');progress.hidden=true;progress.setAttribute('role','status');
    progress.style.cssText='position:fixed;top:76px;left:50%;transform:translateX(-50%);max-width:90vw;padding:12px 20px;background:#171717ed;color:white;border:1px solid #ffffff30;border-radius:18px;font:14px system-ui;z-index:9999;text-align:center;pointer-events:none';document.body.append(progress);
    if(document.querySelector('#servicePanel')){
      const row=document.createElement('p');row.style.cssText='display:flex;gap:18px;align-items:center';
      let admin=document.createElement('a');admin.href='/admin';admin.textContent='访问管理';admin.hidden=true;row.append(admin);
      let logout=document.createElement('button');logout.textContent='退出登录';logout.type='button';logout.onclick=async()=>{await window.AgeMirrorAdapters?.clear();await rawFetch('/auth/logout',{method:'POST'});location.assign('/login')};row.append(logout);document.querySelector('#servicePanel').append(row);
      try{let r=await fetch('/api/cloud/me'),u=await r.json();admin.hidden=u.role!=='admin'}catch{}
    }
  });
  window.addEventListener('age-cloud-progress',event=>{
    window.AgeCloud.progress=event.detail;
    if(progress){progress.textContent=event.detail.detail||'正在处理';progress.hidden=!!event.detail.done}
  });
  document.addEventListener('click',event=>{
    if(!window.FaceAgeNative?.savePng)return;
    const link=event.target.closest?.('a[download]');if(!link)return;event.preventDefault();
    rawFetch(link.href).then(r=>r.blob()).then(blob=>{let reader=new FileReader();reader.onload=()=>FaceAgeNative.savePng(String(reader.result),link.download||'face-age.png');reader.readAsDataURL(blob)});
  },true);
})();
