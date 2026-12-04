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
import org.json.JSONObject;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.*;
import java.util.concurrent.*;

/** Cloud client. Authentication stays in secure cookies; no server/token setup. */
public final class MainActivity extends Activity {
    private static final String CLOUD_URL="https://api.prummn.site/";
    private static final int CAMERA=10, PICK=11, SAVE=12, MAX_PNG=40*1024*1024;
    private WebView web;
    private LinearLayout errorPanel;
    private final ExecutorService workers=Executors.newSingleThreadExecutor();
    private PermissionRequest cameraRequest;
    private ValueCallback<Uri[]> upload;
    private byte[] exportBytes;
    private boolean destroyed;

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        getPreferences(MODE_PRIVATE).edit().remove("service").apply();
        LinearLayout layout=new LinearLayout(this);layout.setOrientation(LinearLayout.VERTICAL);
        errorPanel=new LinearLayout(this);errorPanel.setOrientation(LinearLayout.VERTICAL);errorPanel.setPadding(32,64,32,32);errorPanel.setVisibility(View.GONE);
        TextView error=new TextView(this);error.setText("时空镜 "+BuildConfig.VERSION_NAME+"\n暂时无法连接，请检查网络后重试。");error.setTextSize(18);errorPanel.addView(error);
        Button retry=new Button(this);retry.setText("重新连接");retry.setOnClickListener(v->{errorPanel.setVisibility(View.GONE);web.setVisibility(View.VISIBLE);web.loadUrl(CLOUD_URL);});errorPanel.addView(retry);layout.addView(errorPanel);
        web=new WebView(this);layout.addView(web,new LinearLayout.LayoutParams(-1,0,1));setContentView(layout);
        WebSettings s=web.getSettings();s.setJavaScriptEnabled(true);s.setDomStorageEnabled(false);
        s.setAllowFileAccess(false);s.setAllowContentAccess(false);s.setMixedContentMode(WebSettings.MIXED_CONTENT_NEVER_ALLOW);
        s.setCacheMode(WebSettings.LOAD_NO_CACHE);s.setMediaPlaybackRequiresUserGesture(true);s.setSupportMultipleWindows(false);
        CookieManager.getInstance().setAcceptCookie(true);
        web.addJavascriptInterface(new ExportBridge(),"FaceAgeNative");
        web.setWebViewClient(new WebViewClient(){
            @Override public boolean shouldOverrideUrlLoading(WebView view,WebResourceRequest req){return !trusted(req.getUrl());}
            @Override public boolean shouldOverrideUrlLoading(WebView view,String url){return !trusted(Uri.parse(url));}
            @Override public void onPageFinished(WebView view,String url){
                if(!trusted(Uri.parse(url)))return;
                try(InputStream in=getAssets().open("native-bridge.js")){
                    ByteArrayOutputStream out=new ByteArrayOutputStream();byte[] buf=new byte[4096];int n;
                    while((n=in.read(buf))!=-1)out.write(buf,0,n);
                    view.evaluateJavascript(new String(out.toByteArray(),StandardCharsets.UTF_8),null);
                }catch(IOException e){toast("图片保存功能暂不可用，请重新打开应用。");}
            }
            @Override public void onReceivedError(WebView view,WebResourceRequest req,WebResourceError error){if(req.isForMainFrame())showConnectionError();}
            @Override public void onReceivedHttpError(WebView view,WebResourceRequest req,WebResourceResponse response){if(req.isForMainFrame()&&response.getStatusCode()>=500)showConnectionError();}
        });
        web.setWebChromeClient(new WebChromeClient(){
            @Override public void onPermissionRequest(PermissionRequest request){runOnUiThread(()->{
                if(!trusted(request.getOrigin())||!Arrays.asList(request.getResources()).contains(PermissionRequest.RESOURCE_VIDEO_CAPTURE)){request.deny();return;}
                if(checkSelfPermission(Manifest.permission.CAMERA)==PackageManager.PERMISSION_GRANTED)request.grant(new String[]{PermissionRequest.RESOURCE_VIDEO_CAPTURE});
                else{if(cameraRequest!=null)cameraRequest.deny();cameraRequest=request;requestPermissions(new String[]{Manifest.permission.CAMERA},CAMERA);}
            });}
            @Override public void onPermissionRequestCanceled(PermissionRequest request){if(cameraRequest==request)cameraRequest=null;}
            @Override public boolean onShowFileChooser(WebView view,ValueCallback<Uri[]> callback,FileChooserParams params){
                if(upload!=null)upload.onReceiveValue(null);upload=callback;
                Intent intent=new Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("image/*");
                try{startActivityForResult(intent,PICK);}catch(ActivityNotFoundException e){upload.onReceiveValue(null);upload=null;toast("系统未提供图片选择器。");}return true;
            }
        });
        web.setDownloadListener((url,agent,disposition,type,length)->toast("请使用页面中的保存按钮导出PNG。"));
        web.loadUrl(CLOUD_URL);
    }
    private static boolean trusted(Uri uri){return "https".equals(uri.getScheme())&&"api.prummn.site".equals(uri.getHost())&&(uri.getPort()==-1||uri.getPort()==443);}
    private void showConnectionError(){runOnUiThread(()->{web.setVisibility(View.GONE);errorPanel.setVisibility(View.VISIBLE);});}
    public final class ExportBridge{
        @JavascriptInterface public void savePng(String data,String filename){
            if(destroyed||data==null||!data.startsWith("data:image/png;base64,")||data.length()>MAX_PNG){toast("PNG格式或大小无效。");return;}
            try{
                byte[] bytes=Base64.decode(data.substring(data.indexOf(',')+1),Base64.DEFAULT);
                if(bytes.length<8||bytes[0]!=(byte)137||bytes[1]!=80||bytes[2]!=78||bytes[3]!=71)throw new IllegalArgumentException();
                runOnUiThread(()->{
                    if(destroyed)return;if(exportBytes!=null){toast("请先完成上一次保存。");return;}exportBytes=bytes;
                    Intent intent=new Intent(Intent.ACTION_CREATE_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("image/png");
                    String safe=(filename==null?"face-age.png":filename).replaceAll("[^\\p{L}\\p{N}._-]","_");
                    intent.putExtra(Intent.EXTRA_TITLE,safe.isEmpty()?"face-age.png":safe.substring(0,Math.min(safe.length(),100)));
                    try{startActivityForResult(intent,SAVE);}catch(ActivityNotFoundException e){exportBytes=null;toast("系统未提供文件保存器。");}
                });
            }catch(Exception e){toast("PNG导出失败。");}
        }
    }
    @Override public void onRequestPermissionsResult(int request,String[] permissions,int[] results){
        super.onRequestPermissionsResult(request,permissions,results);
        if(request==CAMERA&&cameraRequest!=null){if(results.length>0&&results[0]==PackageManager.PERMISSION_GRANTED)cameraRequest.grant(new String[]{PermissionRequest.RESOURCE_VIDEO_CAPTURE});else cameraRequest.deny();cameraRequest=null;}
    }
    @Override protected void onActivityResult(int request,int result,Intent data){
        super.onActivityResult(request,result,data);
        if(request==PICK&&upload!=null){upload.onReceiveValue(result==RESULT_OK&&data!=null&&data.getData()!=null?new Uri[]{data.getData()}:null);upload=null;}
        if(request==SAVE){final byte[] bytes=exportBytes;exportBytes=null;
            if(result==RESULT_OK&&data!=null&&data.getData()!=null&&bytes!=null){Uri uri=data.getData();workers.execute(()->{try(OutputStream out=getContentResolver().openOutputStream(uri)){if(out==null)throw new IOException();out.write(bytes);toast("PNG已保存。");}catch(IOException e){toast("保存失败，请重新导出。");}});}
        }
    }
    private void toast(String text){runOnUiThread(()->{if(!destroyed)Toast.makeText(this,text,Toast.LENGTH_LONG).show();});}
    @Override protected void onPause(){CookieManager.getInstance().flush();if(web!=null)web.onPause();super.onPause();}
    @Override protected void onStop(){if(web!=null)web.evaluateJavascript("if(typeof stopCamera==='function')stopCamera();",null);super.onStop();}
    @Override protected void onResume(){super.onResume();if(web!=null)web.onResume();}
    @Override public void onBackPressed(){new AlertDialog.Builder(this).setMessage("退出时空镜？").setNegativeButton("取消",null).setPositiveButton("退出",(d,w)->{web.evaluateJavascript("window.AgeMirrorAdapters?.clear?.();",null);finish();}).show();}
    @Override protected void onDestroy(){destroyed=true;exportBytes=null;if(cameraRequest!=null)cameraRequest.deny();if(upload!=null)upload.onReceiveValue(null);web.removeJavascriptInterface("FaceAgeNative");web.destroy();workers.shutdown();super.onDestroy();}
}
