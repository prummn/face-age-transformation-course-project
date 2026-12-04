"""Lossless transport integration against a local HTTP fixture, without a GPU."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import gzip
import json
import random
from pathlib import Path
import sys
import threading
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cloud.agent import exchange
from cloud.transport import compact_images, expand_images, read_gzip, png_image, png_url


class TransportTests(unittest.TestCase):
    def test_deduplication_is_lossless_idempotent_and_keeps_different_images(self):
        first='data:image/png;base64,first'
        second='data:image/png;base64,second'
        original=dict(image=first,raw_image=first,native_image=second,width=1024,height=1024,meta={'target_age':60})
        compact=compact_images(original)
        self.assertEqual(expand_images(compact),original)
        self.assertEqual(compact_images(compact),compact)
        self.assertEqual(compact['native_image'],second)
        self.assertIn('raw_image',original)

    def test_gzip_is_bounded_and_detects_truncation(self):
        raw=b'x'*10000;compressed=gzip.compress(raw)
        self.assertEqual(read_gzip(compressed,len(raw)),raw)
        with self.assertRaises(OverflowError):read_gzip(compressed,9999)
        with self.assertRaises(ValueError):read_gzip(compressed[:-4],10000)

    def test_native_colour_difference_round_trips_every_pixel_and_legacy_fields(self):
        from PIL import Image,ImageChops
        raw=Image.frombytes('RGB',(1024,1024),random.Random(7).randbytes(1024*1024*3))
        corrected=ImageChops.add_modulo(raw,Image.new('RGB',raw.size,(9,254,7)))
        original=dict(image=png_url(corrected),raw_image=png_url(raw),width=1024,height=1024)
        compact=compact_images(original,deltas=True)
        self.assertNotIn('image',compact)
        self.assertIn('_image_deltas',compact)
        self.assertLess(len(compact['_image_deltas']['image']['png']),len(original['image'])*.1)
        restored=expand_images(compact)
        self.assertEqual(png_image(restored['image']).tobytes(),corrected.tobytes())
        self.assertEqual(restored,original)
        self.assertEqual(compact_images(compact,deltas=True),compact)

    def test_difference_cannot_use_other_fields_or_overwrite_an_existing_image(self):
        with self.assertRaises(ValueError):expand_images({'image':'existing','_image_deltas':{'image':{'base':'raw_image','png':'bad'}}})
        with self.assertRaises(ValueError):expand_images({'_image_deltas':{'image':{'base':'reference_image','png':'bad'}}})

    def test_worker_negotiates_gzip_both_ways_without_changing_json(self):
        seen=[]
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def do_POST(self):
                body=self.rfile.read(int(self.headers['Content-Length']))
                seen.append((self.headers.get('Content-Encoding'),self.headers.get('Accept-Encoding'),len(body)))
                if self.headers.get('Content-Encoding')=='gzip':body=gzip.decompress(body)
                answer=gzip.compress(json.dumps(json.loads(body)).encode())
                self.send_response(200);self.send_header('Content-Encoding','gzip');self.send_header('Content-Length',str(len(answer)));self.end_headers();self.wfile.write(answer)
        server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        threading.Thread(target=server.serve_forever,daemon=True).start()
        try:
            payload={'image':'pixels'*20000}
            url='http://127.0.0.1:'+str(server.server_port)
            for enabled in (False,True):
                status,result=exchange(url,'/fixture','POST',payload,compress_request=enabled)
                self.assertEqual(status,200);self.assertEqual(result,payload)
            self.assertIsNone(seen[0][0]);self.assertEqual(seen[1][:2],('gzip','gzip'))
            self.assertLess(seen[1][2],seen[0][2])
        finally:server.shutdown();server.server_close()


if __name__=='__main__':unittest.main()
