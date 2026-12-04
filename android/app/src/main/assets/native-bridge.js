/* Cloud requests use the WebView's HTTPS cookies. Only PNG export is native. */
(() => {
  'use strict';
  if (window.__faceAgeExportInstalled) return;
  window.__faceAgeExportInstalled = true;
  document.addEventListener('click', event => {
    const link = event.target.closest?.('a[download]');
    if (!link || !/^(blob:|data:image\/png)/.test(link.href)) return;
    event.preventDefault();
    fetch(link.href).then(r=>r.blob()).then(blob=>{
      const reader=new FileReader();
      reader.onload=()=>FaceAgeNative.savePng(String(reader.result),link.download || 'face-age.png');
      reader.readAsDataURL(blob);
    }).catch(()=>alert('图片导出失败，请重试。'));
  }, true);
})();
