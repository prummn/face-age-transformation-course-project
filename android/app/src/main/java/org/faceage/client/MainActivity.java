package org.faceage.client;

import android.Manifest;
import android.app.*;
import android.content.*;
import android.content.pm.PackageManager;
import android.net.Uri;
import android.os.*;
import android.util.Base64;
import android.view.*;
import android.webkit.*;
import android.widget.*;
import org.json.*;
import java.io.*;
import java.net.*;
import java.nio.charset.StandardCharsets;
import java.util.*;
import java.util.concurrent.*;

/** Thin client. No GPU model, platform account, API token on disk or TLS bypass. */
public final class MainActivity extends Activity {
    private static final String ORIGIN="https://appassets.androidplatform.net";
    private static final String CLOUD_URL="https://api.prummn.site/";
    private static final int CAMERA=10, PICK=11, SAVE=12, MAX_BODY=24*1024*1024, MAX_RESPONSE=40*1024*1024;
    private WebView web;
    private volatile String service="", token="";
    private final ExecutorService workers=Executors.newFixedThreadPool(2);
    private final Map<String,FutureTask<Void>> jobs=new ConcurrentHashMap<>();
    private final Map<String,HttpURLConnection> connections=new ConcurrentHashMap<>();
    private final Set<String> sessions=ConcurrentHashMap.newKeySet();
    private PermissionRequest cameraRequest;
    private ValueCallback<Uri[]> upload;
    private byte[] exportBytes;
    private volatile boolean destroyed;

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        service=getPreferences(MODE_PRIVATE).getString("service","");
        LinearLayout layout=new LinearLayout(this);layout.setOrientation(LinearLayout.VERTICAL);
        web=new WebView(this);layout.addView(web,new LinearLayout.LayoutParams(-1,0,1));setContentView(layout);
        // The cloud page owns navigation; a native toolbar would shrink the
        // portrait camera and leave less room for its existing controls.
        WebSettings s=web.getSettings();s.setJavaScriptEnabled(true);s.setDomStorageEnabled(false);
        s.setAllowFileAccess(false);s.setAllowContentAccess(false);s.setMixedContentMode(WebSettings.MIXED_CONTENT_NEVER_ALLOW);
        s.setCacheMode(WebSettings.LOAD_NO_CACHE);
        web.clearCache(true);
        s.setMediaPlaybackRequiresUserGesture(true);s.setSupportMultipleWindows(false);
        android.webkit.CookieManager.getInstance().setAcceptCookie(true);
        web.addJavascriptInterface(new Bridge(),"FaceAgeNative");
        web.setWebViewClient(new WebViewClient(){
            @Override public boolean shouldOverrideUrlLoading(WebView view,WebResourceRequest req){return !trusted(req.getUrl());}
            @Override public boolean shouldOverrideUrlLoading(WebView view,String url){return !trusted(Uri.parse(url));}
            @Override public WebResourceResponse shouldInterceptRequest(WebView view,WebResourceRequest req){if(isCloud(req.getUrl()))return null;return asset(req.getUrl());}
        });
        web.setWebChromeClient(new WebChromeClient(){
            @Override public void onPermissionRequest(PermissionRequest request){runOnUiThread(()->{
                if(!trusted(request.getOrigin()) || !Arrays.asList(request.getResources()).contains(PermissionRequest.RESOURCE_VIDEO_CAPTURE)){request.deny();return;}
                if(checkSelfPermission(Manifest.permission.CAMERA)==PackageManager.PERMISSION_GRANTED)
                    request.grant(new String[]{PermissionRequest.RESOURCE_VIDEO_CAPTURE});
                else {if(cameraRequest!=null)cameraRequest.deny();cameraRequest=request;requestPermissions(new String[]{Manifest.permission.CAMERA},CAMERA);}
            });}
            @Override public void onPermissionRequestCanceled(PermissionRequest request){if(cameraRequest==request)cameraRequest=null;}
            @Override public boolean onShowFileChooser(WebView view,ValueCallback<Uri[]> callback,FileChooserParams params){
                if(upload!=null)upload.onReceiveValue(null);upload=callback;
                Intent intent=new Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("image/*");
                try{startActivityForResult(intent,PICK);}catch(ActivityNotFoundException e){upload.onReceiveValue(null);upload=null;toast("系统未提供图片选择器。");}
                return true;
            }
        });
        web.setDownloadListener((url,agent,disposition,type,length)->toast("请使用页面中的保存按钮导出PNG。"));
        web.loadUrl(CLOUD_URL);
    }

    private static boolean isCloud(Uri uri){return "https".equals(uri.getScheme())&&"api.prummn.site".equals(uri.getHost())&&(uri.getPort()==-1||uri.getPort()==443);}
    private static boolean trusted(Uri uri){if(isCloud(uri))return true;return "https".equals(uri.getScheme())&&"appassets.androidplatform.net".equals(uri.getHost())&&uri.getPort()==-1;}
    private void showSettings(){
        LinearLayout box=new LinearLayout(this);box.setOrientation(LinearLayout.VERTICAL);box.setPadding(35,15,35,15);
        EditText address=new EditText(this);address.setSingleLine();address.setHint("https://age.example.org");address.setText(service);box.addView(address);
        EditText secret=new EditText(this);secret.setSingleLine();secret.setHint("服务令牌（仅本次运行保存）");secret.setInputType(0x81);secret.setText(token);box.addView(secret);
        TextView info=new TextView(this);info.setText("连接自有HTTPS生成服务；仅保存地址，令牌不落盘。人脸在确认后发送给该服务。");box.addView(info);
        AlertDialog dialog=new AlertDialog.Builder(this).setTitle("连接生成服务").setView(box).setNegativeButton("取消",null).setPositiveButton("连接",null).create();
        dialog.setOnShowListener(d->dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener(v->{
            try{
                String candidate=address.getText().toString().trim().replaceAll("/+$","");
                URI u=new URI(candidate);
                if(!"https".equals(u.getScheme())||u.getHost()==null||u.getRawUserInfo()!=null||u.getRawQuery()!=null||u.getRawFragment()!=null||!(u.getPath()==null||u.getPath().isEmpty()))throw new IllegalArgumentException();
                String nextToken=secret.getText().toString().trim();if(nextToken.contains("\n")||nextToken.contains("\r"))throw new IllegalArgumentException();
                // Delete only this client's sessions using the old endpoint and credential.
                cleanupSessions(service,token);cancelAll();service=candidate;token=nextToken;
                getPreferences(MODE_PRIVATE).edit().putString("service",service).apply();
                dialog.dismiss();web.loadUrl(ORIGIN+"/人脸年龄变换原型_v5.html?mode=live&experience=mirror&editor=e4e_age");
            }catch(Exception e){toast("请输入不含路径或账号的HTTPS服务根地址。");}
        }));dialog.show();
    }

    private WebResourceResponse asset(Uri uri){
        if(!trusted(uri))return response(403,"Forbidden","text/plain",new byte[0]);
        try{
            String path=uri.getPath();if(path==null||path.equals("/"))path="/人脸年龄变换原型_v5.html";
            if(path.contains("..")||path.contains("\\"))return response(404,"Not Found","text/plain",new byte[0]);
            byte[] data;
            try(InputStream in=getAssets().open(path.substring(1))){data=readLimited(in,MAX_RESPONSE);}
            if(path.endsWith(".html")){
                String bridge;
                try(InputStream in=getAssets().open("native-bridge.js")){bridge=new String(readLimited(in,1024*1024),StandardCharsets.UTF_8);}
                String html=new String(data,StandardCharsets.UTF_8).replace("<head>","<head><script>"+bridge+"</script>");
                data=html.getBytes(StandardCharsets.UTF_8);
            }
            String mime=path.endsWith(".js")||path.endsWith(".mjs")?"text/javascript":path.endsWith(".html")?"text/html":path.endsWith(".css")?"text/css":path.endsWith(".wasm")?"application/wasm":path.endsWith(".png")?"image/png":"application/octet-stream";
            return response(200,"OK",mime,data);
        }catch(IOException e){return response(404,"Not Found","text/plain",new byte[0]);}
    }
    private static WebResourceResponse response(int status,String text,String type,byte[] bytes){
        Map<String,String> h=new HashMap<>();h.put("Cache-Control","no-store");h.put("X-Content-Type-Options","nosniff");
        h.put("Content-Security-Policy", "default-src 'self' data: blob:; script-src 'self' 'unsafe-inline' 'unsafe-eval'; style-src 'self' 'unsafe-inline'; worker-src 'self' blob:; frame-src 'none'; object-src 'none'; base-uri 'self'; form-action 'none'");
        return new WebResourceResponse(type,"UTF-8",status,text,h,new ByteArrayInputStream(bytes));
    }
    private static byte[] readLimited(InputStream in,int max)throws IOException{
        if(in==null)return new byte[0];
        ByteArrayOutputStream out=new ByteArrayOutputStream();byte[] buffer=new byte[16384];int n;
        while((n=in.read(buffer))!=-1){if(out.size()+n>max)throw new IOException("Response too large");out.write(buffer,0,n);}return out.toByteArray();
    }
    private static boolean allowed(String path,String method){
        return (method.equals("GET")&&(path.equals("/api/v1/health")||path.equals("/api/v1/capabilities")))
            ||(method.equals("POST")&&(path.equals("/api/v1/prepare")||path.equals("/api/v1/transform")))
            ||(method.equals("DELETE")&&path.matches("/api/v1/sessions/[A-Za-z0-9_-]{1,128}"));
    }
    private void complete(String id,int status,String body){
        if(destroyed)return;
        String js="window.__faceAgeComplete&&window.__faceAgeComplete("+JSONObject.quote(id)+","+status+","+JSONObject.quote(body)+")";
        runOnUiThread(()->{if(!destroyed)web.evaluateJavascript(js,null);});
    }
    private HttpURLConnection connect(String base,String path,String method,String bearer)throws IOException{
        HttpURLConnection c=(HttpURLConnection)new URL(base+path).openConnection();
        c.setInstanceFollowRedirects(false);c.setConnectTimeout(15000);c.setReadTimeout(150000);c.setRequestMethod(method);
        c.setRequestProperty("Content-Type","application/json");if(!bearer.isEmpty())c.setRequestProperty("Authorization","Bearer "+bearer);return c;
    }
    private void cancelAll(){
        for(String id:new ArrayList<>(jobs.keySet()))cancel(id);
    }
    private void cancel(String id){
        FutureTask<Void> job=jobs.remove(id);if(job!=null)job.cancel(true);
        HttpURLConnection c=connections.remove(id);if(c!=null)c.disconnect();
    }
    private void cleanupSessions(String base,String bearer){
        if(base.isEmpty()||sessions.isEmpty())return;
        List<String> old=new ArrayList<>(sessions);sessions.clear();
        // Dedicated bounded best effort task; TTL remains the disconnect fallback.
        Thread cleanup=new Thread(()->{
            for(String id:old){HttpURLConnection c=null;try{c=connect(base,"/api/v1/sessions/"+id,"DELETE",bearer);c.setReadTimeout(5000);c.getResponseCode();}catch(Exception ignored){}finally{if(c!=null)c.disconnect();}}
        },"session-cleanup");cleanup.setDaemon(true);cleanup.start();
    }
    private void cleanupOne(String base,String bearer,String id){
        Thread cleanup=new Thread(()->{
            HttpURLConnection c=null;
            try{c=connect(base,"/api/v1/sessions/"+id,"DELETE",bearer);c.setReadTimeout(5000);c.getResponseCode();}
            catch(Exception ignored){}finally{if(c!=null)c.disconnect();}
        },"late-session-cleanup");cleanup.setDaemon(true);cleanup.start();
    }
    public final class Bridge {
        @JavascriptInterface public void request(String id,String path,String method,String body){
            if(destroyed)return;
            if(!path.startsWith("/api/v1/"))path=path.replaceFirst("^/api/","/api/v1/");
            final String endpoint=path, base=service, bearer=token;
            if(!allowed(endpoint,method)||base.isEmpty()){complete(id,0,"请先连接有效的HTTPS生成服务。");return;}
            if(body.length()>MAX_BODY||jobs.size()>=12){complete(id,0,"请求过大或过多，请稍后重试。");return;}
            FutureTask<Void> task=new FutureTask<>(()->{
                HttpURLConnection c=null;
                try{
                    if(Thread.currentThread().isInterrupted())return null;
                    c=connect(base,endpoint,method,bearer);connections.put(id,c);
                    if(!body.isEmpty()){
                        byte[] bytes=body.getBytes(StandardCharsets.UTF_8);if(bytes.length>MAX_BODY)throw new IOException("Request too large");
                        c.setDoOutput(true);c.setFixedLengthStreamingMode(bytes.length);try(OutputStream out=c.getOutputStream()){out.write(bytes);}
                    }
                    int status=c.getResponseCode();
                    if(status>=300&&status<400)throw new IOException("Redirect rejected");
                    String result;
                    try(InputStream in=status>=400?c.getErrorStream():c.getInputStream()){result=new String(readLimited(in,MAX_RESPONSE),StandardCharsets.UTF_8);}
                    if(status==200&&endpoint.endsWith("/health")){
                        if(!"1".equals(new JSONObject(result).optString("api_version")))throw new IOException("API version mismatch");
                    }
                    if(status==200&&endpoint.endsWith("/prepare")){
                        String session=new JSONObject(result).optString("session_id");
                        if(session.matches("[A-Za-z0-9_-]{1,128}")){
                            if(destroyed || Thread.currentThread().isInterrupted() || !base.equals(service) || !bearer.equals(token))
                                cleanupOne(base,bearer,session);
                            else sessions.add(session);
                        }
                    }
                    if(method.equals("DELETE")&&status==200)sessions.remove(endpoint.substring(endpoint.lastIndexOf('/')+1));
                    if(!Thread.currentThread().isInterrupted())complete(id,status,result);
                }catch(Exception e){if(!Thread.currentThread().isInterrupted())complete(id,0,"生成服务未连接或协议不兼容；请检查地址、令牌、证书和服务状态。");}
                finally{connections.remove(id);if(c!=null)c.disconnect();jobs.remove(id);}
                return null;
            });
            jobs.put(id,task);workers.execute(task);
        }
        @JavascriptInterface public void cancel(String id){MainActivity.this.cancel(id);}
        @JavascriptInterface public void savePng(String data,String filename){
            if(destroyed||!data.startsWith("data:image/png;base64,")||data.length()>MAX_RESPONSE){toast("PNG格式或大小无效。");return;}
            try{
                byte[] bytes=Base64.decode(data.substring(data.indexOf(',')+1),Base64.DEFAULT);
                if(bytes.length<8||bytes[0]!=(byte)137||bytes[1]!=80||bytes[2]!=78||bytes[3]!=71)throw new IllegalArgumentException();
                runOnUiThread(()->{
                    if(exportBytes!=null){toast("请先完成上一次保存。");return;}exportBytes=bytes;
                    Intent intent=new Intent(Intent.ACTION_CREATE_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("image/png");
                    String safeName=filename.replaceAll("[^\\p{L}\\p{N}._-]","_");
                    intent.putExtra(Intent.EXTRA_TITLE,safeName.isEmpty()?"face-age.png":safeName.substring(0,Math.min(safeName.length(),100)));
                    try{startActivityForResult(intent,SAVE);}catch(ActivityNotFoundException e){exportBytes=null;toast("系统未提供文件保存器。");}
                });
            }catch(Exception e){toast("PNG导出失败。");}
        }
    }
    @Override public void onRequestPermissionsResult(int request,String[] permissions,int[] results){
        super.onRequestPermissionsResult(request,permissions,results);
        if(request==CAMERA&&cameraRequest!=null){
            if(results.length>0&&results[0]==PackageManager.PERMISSION_GRANTED)cameraRequest.grant(new String[]{PermissionRequest.RESOURCE_VIDEO_CAPTURE});else cameraRequest.deny();cameraRequest=null;
        }
    }
    @Override protected void onActivityResult(int request,int result,Intent data){
        super.onActivityResult(request,result,data);
        if(request==PICK&&upload!=null){upload.onReceiveValue(result==RESULT_OK&&data!=null&&data.getData()!=null?new Uri[]{data.getData()}:null);upload=null;}
        if(request==SAVE){
            final byte[] bytes=exportBytes;exportBytes=null;
            if(result==RESULT_OK&&data!=null&&data.getData()!=null&&bytes!=null){
                Uri uri=data.getData();workers.execute(()->{try(OutputStream out=getContentResolver().openOutputStream(uri)){if(out==null)throw new IOException();out.write(bytes);toast("PNG已保存。");}catch(IOException e){toast("保存失败，请重新导出。");}});
            }
        }
    }
    private void toast(String text){runOnUiThread(()->{if(!destroyed)Toast.makeText(this,text,Toast.LENGTH_LONG).show();});}
    @Override protected void onPause(){android.webkit.CookieManager.getInstance().flush();if(web!=null)web.onPause();super.onPause();}
    @Override protected void onStop(){
        if(web!=null)web.evaluateJavascript("if(typeof stopCamera==='function')stopCamera();",null);
        super.onStop();
    }
    @Override protected void onResume(){super.onResume();if(web!=null)web.onResume();}
    @Override public void onBackPressed(){new AlertDialog.Builder(this).setMessage("退出并清理本次会话？").setNegativeButton("取消",null).setPositiveButton("退出",(d,w)->finish()).show();}
    @Override protected void onDestroy(){
        destroyed=true;cancelAll();cleanupSessions(service,token);workers.shutdownNow();token="";exportBytes=null;
        if(cameraRequest!=null)cameraRequest.deny();if(upload!=null)upload.onReceiveValue(null);
        web.removeJavascriptInterface("FaceAgeNative");web.destroy();super.onDestroy();
    }
}
