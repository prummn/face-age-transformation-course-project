"""Regress pre-capture expired-track recovery without inference or fake GAN output."""
import argparse
import json
from pathlib import Path
from urllib.parse import quote
from playwright.sync_api import sync_playwright


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url',default='http://127.0.0.1:65512')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path='/tmp/face-age-chrome/chrome',args=['--no-sandbox','--disable-dev-shm-usage'])
        page=browser.new_page();errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(args.url+'/'+quote('人脸年龄变换原型_v5.html'),wait_until='domcontentloaded')
        result=page.evaluate('''()=>{
            const face={x:.25,y:.2,w:.45,h:.55,eyes:[{x:.35,y:.4},{x:.6,y:.4}],nose:{x:.475,y:.5}};
            const seed=()=>{resetTracking();S.state='s-mirror';updateTracks([face],1000);return F.selectedId;};
            const first=seed();F.stableSince=800;F.countStart=900;F.anchors=new Map([[first,{...face}]]);
            updateTracks([face],2501);
            const recovery=!!selectedFace()&&F.selectedId!==first&&F.stableSince===0&&F.countStart===0&&F.anchors===null;
            const shortId=seed();updateTracks([],1100);updateTracks([face],1500);
            const shortGap=!!selectedFace()&&F.selectedId===shortId;
            const multiId=seed();updateTracks([face,{...face,x:.55}],2501);
            const multi=F.selectedId===multiId&&selectedFace()===null;
            const resultId=seed();S.state='s-grid';S.source='camera';const lastSeen=F.lastSeen;
            updateTracks([face],2501);
            const resultLock=F.selectedId===resultId&&selectedFace()===null&&F.lastSeen===lastSeen;
            const expiry=CONFIG.lostMs===5000;
            S.state='s-mirror';resetTracking();
            return {sole_face_reacquired_and_countdown_reset:recovery,short_gap_preserves_track:shortGap,
                    multiple_faces_require_selection:multi,results_keep_subject_and_last_seen:resultLock,lost_face_timeout_ms:CONFIG.lostMs,timeout_preserved:expiry};
        }''')
        assert all(value for key,value in result.items() if isinstance(value,bool)),result
        assert not errors,errors
        browser.close()
    report=dict(passed=True,frontend_only=True,new_gpu_jobs=0,checks=result,errors=errors)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':main()
