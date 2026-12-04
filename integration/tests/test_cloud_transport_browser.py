"""Browser wire fixtures exercise real compression/PNG decoding; no GAN or GPU."""
import base64
from functools import partial
import gzip
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import threading
import unittest

from PIL import Image
try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright=None

ROOT=Path(__file__).resolve().parents[2]


def png(size,color):
    stream=io.BytesIO();Image.new('RGB',(size,size),color).save(stream,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(stream.getvalue()).decode()


class Quiet(SimpleHTTPRequestHandler):
    def log_message(self,*args):pass


@unittest.skipIf(sync_playwright is None,'Playwright unavailable')
class BrowserTransportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server=ThreadingHTTPServer(('127.0.0.1',0),partial(Quiet,directory=str(ROOT/'原型')))
        threading.Thread(target=cls.server.serve_forever,daemon=True).start()
        cls.pw=sync_playwright().start()
        cls.browser=cls.pw.chromium.launch(executable_path='/tmp/face-age-chrome/chrome',headless=True,args=['--no-sandbox'])

    @classmethod
    def tearDownClass(cls):
        cls.browser.close();cls.pw.stop();cls.server.shutdown();cls.server.server_close()

    def test_browser_compresses_losslessly_and_decodes_aliases_with_legacy_fallback(self):
        for mode in ('aliases','legacy','difference'):
            optimized=mode!='legacy'
            with self.subTest(mode=mode):
                page=self.browser.new_page();errors=[];uploads=[];polls=[]
                page.on('pageerror',lambda error:errors.append(str(error)))
                page.add_init_script('window.AgeCloud={enabled:true}')
                page.route('https://**/*',lambda route:route.abort())
                output=png(1024,'#e02030')
                def api(route):
                    req=route.request;path=req.url.split('/api/',1)[1]
                    status=200;body={}
                    if path=='health':
                        body=dict(ready=True,engine='e4e / StyleGAN2',control={'kind':'target_age'},features={'gzip_requests':optimized,'png_deltas':mode=='difference'})
                    elif path=='prepare':
                        raw=req.post_data_buffer
                        if req.headers.get('content-encoding')=='gzip':raw=gzip.decompress(raw)
                        uploads.append((req.headers.get('content-encoding'),len(req.post_data_buffer),json.loads(raw)))
                        status=202;body={'job_id':'prepare_fixture'}
                    elif path=='transform':status=202;body={'job_id':'transform_fixture'}
                    elif path.startswith('cloud/jobs/') and req.method=='GET':
                        polls.append(path)
                        result=dict(session_id='cloud_fixture_session_12345',alignment='sam_ffhq',aligned_image=png(256,'#808080'),transform={'inverse':[1,0,0,1,0,0]},age={'age':35,'source':'model'}) if 'prepare_fixture' in path else dict(image=output,width=1024,height=1024,meta={'output_kind':'native'},**({'_image_aliases':{'raw_image':'image'}} if optimized else {'raw_image':output}))
                        if mode=='difference' and 'transform_fixture' in path:
                            result=dict(raw_image=png(1024,'#fa11ff'),width=1024,height=1024,meta={'output_kind':'native'},_image_deltas={'image':{'base':'raw_image','png':png(1024,'#e60f31')}})
                        body=dict(state='succeeded',result=result)
                    route.fulfill(status=status,content_type='application/json',body=json.dumps(body))
                page.route('**/api/**',api)
                try:
                    page.goto(f'http://127.0.0.1:{self.server.server_port}/人脸年龄变换原型_v5.html?mode=live&editor=e4e_age')
                    page.wait_for_function('AgeMirrorAPI.state.ready')
                    value=page.evaluate('''async()=>{
                        const image=canvas(640,640),g=image.getContext('2d'),pixels=g.createImageData(640,640);
                        for(let i=0;i<pixels.data.length;i+=4){pixels.data[i]=(i*13)%251;pixels.data[i+1]=(i*17)%239;pixels.data[i+2]=(i*23)%241;pixels.data[i+3]=255;}g.putImageData(pixels,0,0);
                        await AgeMirrorAdapters.prepare({image,face:{x:.25,y:.25,w:.5,h:.5,id:1}});
                        const result=await AgeMirrorAdapters.generate({targetAge:60,requestId:1});
                        const raw=result.ageRaw;
                        const pixel=c=>Array.from(c.getContext('2d').getImageData(20,20,1,1).data);
                        return {size:[result.width,result.height],rawSize:[raw.width,raw.height],pixel:pixel(result),rawPixel:pixel(raw),source:image.toDataURL('image/png')};
                    }''')
                    self.assertEqual(value['size'],[1024,1024]);self.assertEqual(value['rawSize'],[1024,1024])
                    self.assertEqual(value['pixel'],[224,32,48,255])
                    self.assertEqual(value['rawPixel'],[250,17,255,255] if mode=='difference' else value['pixel'])
                    self.assertEqual(uploads[0][0],'gzip' if optimized else None)
                    self.assertEqual(uploads[0][2]['image'],value['source'])
                    self.assertTrue(all('image_aliases=1' in path for path in polls))
                    self.assertEqual(errors,[])
                finally:page.close()


if __name__=='__main__':unittest.main()
