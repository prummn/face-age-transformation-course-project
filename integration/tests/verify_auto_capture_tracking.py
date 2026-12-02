"""Regress capture recovery and the captured subject's tracking across UI stalls."""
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
            S.mode='mirror';S.original=canvas(1920,1080);
            const capturedId=seed();S.state='s-warp';
            updateTracks([face],2801);
            const generationGap=F.selectedId===capturedId&&selectedFace()?.id===capturedId&&F.lastSeen===2801;
            S.state='s-grid';updateTracks([face],4602);
            const resultGap=F.selectedId===capturedId&&selectedFace()?.id===capturedId&&F.lastSeen===4602;
            const absentId=seed();S.state='s-grid';
            updateTracks([{...face,x:.82,y:.05,w:.12,h:.15}],2801);
            const noSwitch=F.selectedId===absentId&&selectedFace()===null&&F.lastSeen===1000;
            updateTracks([face],6101);
            const expired=F.selectedId===absentId&&selectedFace()===null&&!F.tracks.some(f=>f.id===absentId);
            S.mode='phone';const phoneId=seed();S.state='s-grid';updateTracks([face],2801);
            const phone=F.selectedId===phoneId&&selectedFace()===null;
            S.mode='mirror';S.source='upload';const uploadId=seed();S.state='s-grid';updateTracks([face],2801);
            const upload=F.selectedId===uploadId&&selectedFace()===null;
            const expiry=CONFIG.lostMs===5000;
            toWaiting();
            return {sole_face_reacquired_and_countdown_reset:recovery,short_gap_preserves_track:shortGap,
                    multiple_faces_require_selection:multi,unmatched_results_keep_subject_and_last_seen:resultLock,
                    captured_subject_survives_generation_stall:generationGap,captured_subject_survives_result_stall:resultGap,
                    different_face_not_selected:noSwitch,captured_track_expires_after_five_seconds:expired,
                    phone_tracking_unchanged:phone,uploaded_source_tracking_unchanged:upload,
                    lost_face_timeout_ms:CONFIG.lostMs,timeout_preserved:expiry};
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
