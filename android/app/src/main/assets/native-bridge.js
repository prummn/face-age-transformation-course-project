/* Android-only adapter. Credentials stay in native memory. */
(() => {
  'use strict';
  const pending = new Map(); const epoch = String(Date.now())+"-"+String(Math.random()); let sequence = 0;
  const originalFetch = window.fetch.bind(window);
  window.__faceAgeComplete = (id, status, body) => {
    const job = pending.get(id); if (!job) return;
    pending.delete(id); job.cleanup();
    if (status === 0) job.reject(new TypeError(body));
    else job.resolve(new Response(body, {status, headers:{'Content-Type':'application/json','Cache-Control':'no-store'}}));
  };
  window.fetch = (input, options = {}) => {
    const url = new URL(typeof input === 'string' ? input : input.url, location.href);
    if (url.origin !== location.origin || !url.pathname.startsWith('/api/')) return originalFetch(input, options);
    return new Promise((resolve,reject) => {
      const id = epoch+"-"+String(++sequence), signal = options.signal;
      const abort = () => {
        if (!pending.has(id)) return;
        pending.delete(id); cleanup(); FaceAgeNative.cancel(id);
        reject(new DOMException('Request aborted','AbortError'));
      };
      const cleanup = () => signal?.removeEventListener('abort',abort);
      pending.set(id,{resolve,reject,cleanup});
      signal?.addEventListener('abort',abort,{once:true});
      if (signal?.aborted) { abort(); return; }
      FaceAgeNative.request(id, url.pathname, options.method || 'GET', options.body || '');
    });
  };
  // The existing UI exports PNG blobs; Android uses the system file picker.
  document.addEventListener('click', event => {
    const link = event.target.closest?.('a[download]');
    if (!link) return;
    event.preventDefault();
    originalFetch(link.href).then(r=>r.blob()).then(blob=>{
      const reader=new FileReader();
      reader.onload=()=>FaceAgeNative.savePng(String(reader.result),link.download || 'face-age.png');
      reader.readAsDataURL(blob);
    }).catch(()=>alert('图片导出失败，请重试。'));
  }, true);
})();
