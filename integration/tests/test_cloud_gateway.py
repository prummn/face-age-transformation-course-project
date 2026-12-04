"""Cloud authentication, tenancy, leases and cancellation; no real model."""
import json
from pathlib import Path
import secrets
import sys
import tempfile
import unittest
from fastapi.testclient import TestClient
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cloud.server import create_app

class CloudGatewayTests(unittest.TestCase):
    def setUp(self):
        self.folder=tempfile.TemporaryDirectory();self.root=Path(self.folder.name)
        self.app=create_app(self.root/'db.sqlite',self.root,'https://testserver')
        self.accounts=self.app.state.accounts;self.queue=self.app.state.queue
        self.admin=self.client('admin');self.alice=self.client();self.bob=self.client()
        self.worker=self.accounts.worker_create('fixture-worker')
        self.wh={'Authorization':'Bearer '+self.worker['token']}
        self.w=TestClient(self.app,base_url='https://testserver')
        self.w.post('/worker/v1/heartbeat',headers=self.wh,json={'state':'sleeping','health':{}})
    def tearDown(self):self.folder.cleanup()
    def client(self,role='user'):
        client=TestClient(self.app,base_url='https://testserver')
        code=self.accounts.invite(role=role)
        response=client.post('/auth/activate',json={'code':code})
        self.assertEqual(response.status_code,200)
        return client
    def prepare(self,client=None,nonce=None):
        return (client or self.alice).post('/api/prepare',headers={'X-Request-ID':nonce or secrets.token_urlsafe(24)},json={'image':'data:image/png;base64,fixture','face':{'x':.1,'y':.1,'w':.5,'h':.5}})
    def lease(self):return self.queue.lease(self.worker['worker_id'])
    def complete_prepare(self):
        job=self.prepare().json();lease=self.lease()
        response=self.w.post('/worker/v1/jobs/'+job['job_id']+'/complete',headers=self.wh,json={'lease':lease['lease'],'status':200,'result':{'session_id':'remote_fixture_session_1234','aligned_image':'fixture','alignment':'sam_ffhq'}})
        self.assertEqual(response.status_code,200)
        return job,lease
    def test_routes_require_correct_user_or_machine(self):
        blank=TestClient(self.app,base_url='https://testserver')
        self.assertEqual(blank.get('/api/health').status_code,401)
        self.assertEqual(blank.post('/api/prepare',content=b'bad').status_code,401)
        self.assertEqual(self.alice.post('/worker/v1/heartbeat',json={'state':'ready'}).status_code,401)
        self.assertEqual(self.w.get('/api/health',headers=self.wh).status_code,401)
    def test_invitation_single_use_and_only_hashes_persist(self):
        code=self.accounts.invite();c=TestClient(self.app,base_url='https://testserver')
        first=c.post('/auth/activate',json={'code':code});self.assertEqual(first.status_code,200)
        self.assertEqual(c.post('/auth/activate',json={'code':code}).status_code,401)
        self.assertIn('httponly',first.headers['set-cookie'].lower());self.assertIn('secure',first.headers['set-cookie'].lower())
        self.assertNotIn(code,(self.root/'db.sqlite').read_bytes().decode('latin1'))
        self.assertNotIn('access_token',first.json())
    def test_refresh_rotates_and_rejects_previous_secret(self):
        old=self.alice.cookies.get('__Host-face_age_refresh')
        self.assertEqual(self.alice.post('/auth/refresh',json={}).status_code,200)
        self.assertNotEqual(old,self.alice.cookies.get('__Host-face_age_refresh'))
        self.assertEqual(self.alice.post('/auth/refresh',json={'refresh_token':old}).status_code,401)
    def test_logout_revokes_refresh_even_after_access_expires(self):
        refresh=self.alice.cookies.get('__Host-face_age_refresh')
        clock=self.accounts.clock
        self.accounts.clock=lambda:clock()+1000
        self.assertEqual(self.alice.post('/auth/logout').status_code,200)
        self.assertEqual(self.alice.post('/auth/refresh',json={'refresh_token':refresh}).status_code,401)

    def test_origin_is_checked_even_for_valid_cookie(self):
        response=self.alice.post('/auth/logout',headers={'Origin':'https://other.example'})
        self.assertEqual(response.status_code,403)
        self.assertEqual(self.alice.get('/api/cloud/me').status_code,200)
    def test_regular_user_cannot_create_invites_or_list_users(self):
        self.assertEqual(self.alice.get('/api/cloud/admin/users').status_code,403)
        self.assertEqual(self.alice.post('/api/cloud/admin/invites',json={}).status_code,403)
        self.assertEqual(self.admin.post('/api/cloud/admin/invites',json={'label':'classmate'}).status_code,200)
    def test_sleeping_gpu_is_not_reported_model_ready(self):
        info=self.alice.get('/api/v1/health').json()
        self.assertFalse(info['ready']);self.assertTrue(info['cloud']['accepting_requests'])
        self.assertEqual(len(self.queue.jobs),0)
    def test_only_admin_selects_paid_provider_and_selection_persists(self):
        self.assertEqual(self.alice.get('/api/cloud/providers').json()['selected'],'yicloud')
        self.assertEqual(self.alice.post('/api/cloud/admin/provider',json={'provider':'suanjia'}).status_code,403)
        self.assertEqual(self.admin.post('/api/cloud/admin/provider',json={'provider':'unknown'}).status_code,422)
        self.assertEqual(self.admin.post('/api/cloud/admin/provider',json={'provider':'suanjia'}).status_code,200)
        self.assertFalse(self.alice.get('/api/cloud/providers').json()['automatic_fallback'])
        from cloud.store import Accounts
        self.assertEqual(Accounts(self.root/'db.sqlite').selected_provider(),'suanjia')

    def paid_worker(self):
        credentials=self.accounts.worker_create('paid-fixture','suanjia')
        headers={'Authorization':'Bearer '+credentials['token']}
        self.w.post('/worker/v1/heartbeat',headers=headers,json={'state':'ready','health':{'ready':True}})
        return credentials,headers

    def test_worker_cannot_claim_different_provider_and_no_paid_fallback(self):
        paid,_=self.paid_worker();job=self.prepare().json()
        self.assertIsNone(self.queue.lease(paid['worker_id']))
        self.assertEqual(self.lease()['id'],job['job_id'])
        self.assertEqual(self.queue.sessions[job['session_id']].provider,'yicloud')

    def test_session_stays_with_original_worker_after_switch(self):
        job,_=self.complete_prepare();paid,_=self.paid_worker()
        self.admin.post('/api/cloud/admin/provider',json={'provider':'suanjia'})
        response=self.alice.post('/api/transform',headers={'X-Request-ID':secrets.token_urlsafe(24)},
            json={'session_id':job['session_id'],'target_age':40})
        self.assertEqual(response.status_code,202)
        self.assertIsNone(self.queue.lease(paid['worker_id']))
        self.assertEqual(self.lease()['payload']['session_id'],'remote_fixture_session_1234')
        new=self.prepare(self.bob).json()
        self.assertEqual(self.queue.lease(paid['worker_id'])['id'],new['job_id'])

    def test_selected_offline_provider_does_not_fall_back(self):
        self.admin.post('/api/cloud/admin/provider',json={'provider':'suanjia'})
        self.assertEqual(self.prepare().status_code,503)
        self.assertEqual(len(self.queue.jobs),0)
        health=self.alice.get('/api/health').json()
        self.assertFalse(health['ready']);self.assertEqual(health['cloud']['provider']['id'],'suanjia')

    def test_status_and_progress_only_include_selected_provider(self):
        paid,_=self.paid_worker()
        self.assertFalse(self.alice.get('/api/health').json()['ready'])
        first=self.prepare().json()
        self.admin.post('/api/cloud/admin/provider',json={'provider':'suanjia'})
        second=self.prepare(self.bob).json()
        self.assertTrue(self.alice.get('/api/health').json()['ready'])
        progress=self.bob.get('/api/cloud/jobs/'+second['job_id']).json()['progress']
        self.assertEqual(progress['provider'],'suanjia');self.assertEqual(progress['queue_ahead'],0)
        self.assertEqual(self.queue.lease(paid['worker_id'])['id'],second['job_id'])
    def test_reports_real_phases_and_no_model_ready_during_platform_queue(self):
        job=self.prepare().json();lease=self.lease()
        heartbeat={'state':'starting','detail':'平台排队中','active':{'id':job['job_id'],'lease':lease['lease']},
                   'progress':{'phase':'platform_queue','phase_started_at':self.queue.clock()-20},'health':{}}
        self.assertEqual(self.w.post('/worker/v1/heartbeat',headers=self.wh,json=heartbeat).status_code,200)
        response=self.alice.get('/api/cloud/jobs/'+job['job_id']).json()
        self.assertEqual(response['progress']['phase'],'platform_queue')
        self.assertIn('platform_queue',[event['phase'] for event in response['progress']['timeline']])
        self.assertEqual(response['progress']['operation'],'prepare')
        self.assertGreaterEqual(response['progress']['elapsed_seconds'],0)
        self.assertNotIn('percent',response['progress'])
        self.assertNotIn('lease',json.dumps(response['progress']))
        self.assertNotIn('worker_id',json.dumps(response['progress']))
        self.assertFalse(self.alice.get('/api/health').json()['ready'])

    def test_worker_progress_is_scoped_to_its_active_job(self):
        first=self.prepare().json();lease=self.lease();second=self.prepare(self.bob).json()
        self.w.post('/worker/v1/heartbeat',headers=self.wh,json={'state':'loading','detail':'正在加载模型',
            'active':{'id':first['job_id'],'lease':lease['lease']},'progress':{'phase':'loading_model'}})
        queued=self.bob.get('/api/cloud/jobs/'+second['job_id']).json()['progress']
        self.assertEqual(queued['phase'],'queued')
        self.assertEqual(queued['queue_ahead'],1)
        self.assertEqual(queued['queue_position'],2)
        self.assertNotIn('loading_model',[e['phase'] for e in queued['timeline']])

    def test_error_preserves_platform_reason_and_retry_window_after_completion(self):
        job=self.prepare().json();lease=self.lease();retry=self.queue.clock()+300
        self.w.post('/worker/v1/heartbeat',headers=self.wh,json={'state':'limited','detail':'仪电任务池内存配额不足',
            'active':{'id':job['job_id'],'lease':lease['lease']},'progress':{'phase':'blocked','error_code':'quota_memory','retry_at':retry}})
        self.w.post('/worker/v1/jobs/'+job['job_id']+'/complete',headers=self.wh,json={'lease':lease['lease'],'status':503,
            'error_code':'quota_memory','result':{'detail':'仪电任务池内存配额不足'}})
        value=self.alice.get('/api/cloud/jobs/'+job['job_id']).json()
        self.assertEqual(value['state'],'failed')
        self.assertEqual(value['progress']['error']['code'],'quota_memory')
        self.assertTrue(value['progress']['error']['blocks_generation'])
        self.assertEqual(value['progress']['retry_at'],retry)
        self.assertEqual(value['progress']['timeline'][-1]['phase'],'failed')
        self.assertNotIn('cancelled',[x['phase'] for x in value['progress']['timeline']])
        self.queue.cancel(self.queue.jobs[job['job_id']].owner,self.queue.jobs[job['job_id']].nonce)
        self.assertEqual(self.alice.get('/api/cloud/jobs/'+job['job_id']).json()['progress']['error']['code'],'quota_memory')
        self.assertEqual(self.queue.jobs[job['job_id']].state,'failed')
        self.assertEqual(self.prepare().status_code,503)
        self.assertEqual(self.prepare().json()['progress']['error']['code'],'quota_memory')

    def test_missing_heartbeat_is_reported_without_claiming_task_completed(self):
        job=self.prepare().json();lease=self.lease()
        self.w.post('/worker/v1/heartbeat',headers=self.wh,json={'state':'running','detail':'正在准备人脸',
            'active':{'id':job['job_id'],'lease':lease['lease']},'progress':{'phase':'aligning'}})
        clock=self.queue.clock;self.queue.clock=lambda:clock()+25
        body=self.alice.get('/api/cloud/jobs/'+job['job_id']).json()
        self.assertTrue(body['progress']['connection_stale'])
        self.assertNotEqual(body['state'],'succeeded')
        self.assertEqual(body['progress']['phase'],'aligning')

    def test_cancel_before_upload_arrives_tombstones_request(self):
        nonce=secrets.token_urlsafe(24)
        self.assertEqual(self.alice.delete('/api/cloud/requests/'+nonce).status_code,200)
        self.assertEqual(self.prepare(nonce=nonce).status_code,410)
    def test_user_cannot_read_cancel_or_delete_another_users_data(self):
        job=self.prepare().json()
        self.assertEqual(self.bob.get('/api/cloud/jobs/'+job['job_id']).status_code,404)
        self.assertEqual(self.bob.delete('/api/sessions/'+job['session_id']).status_code,404)
        self.assertEqual(self.bob.delete('/api/cloud/jobs/'+job['job_id']+'/result').status_code,404)
        self.assertEqual(self.queue.jobs[job['job_id']].state,'queued')
    def test_clear_during_prepare_rejects_late_worker_result(self):
        job=self.prepare().json();lease=self.lease()
        self.assertEqual(self.alice.delete('/api/sessions/'+job['session_id']).status_code,200)
        response=self.w.post('/worker/v1/jobs/'+job['job_id']+'/complete',headers=self.wh,json={'lease':lease['lease'],'status':200,'result':{'session_id':'remote_session_fixture_123'}})
        self.assertEqual(response.status_code,410)
        self.assertIsNone(self.queue.jobs[job['job_id']].result)
    def test_prepare_returns_cloud_session_and_transform_targets_remote(self):
        job,lease=self.complete_prepare();body=self.alice.get('/api/cloud/jobs/'+job['job_id']).json()
        self.assertEqual(body['result']['session_id'],job['session_id'])
        self.assertNotEqual(body['result']['session_id'],'remote_fixture_session_1234')
        self.alice.delete('/api/cloud/jobs/'+job['job_id']+'/result')
        self.assertFalse(self.queue.sessions[job['session_id']].cancelled)
        response=self.alice.post('/api/transform',headers={'X-Request-ID':secrets.token_urlsafe(24)},json={'session_id':job['session_id'],'target_age':60})
        self.assertEqual(response.status_code,202)
        self.assertEqual(self.lease()['payload']['session_id'],'remote_fixture_session_1234')
    def test_invalid_target_age_does_not_create_job(self):
        job,_=self.complete_prepare()
        for value in (4,91,True,'60'):
            self.assertEqual(self.alice.post('/api/transform',headers={'X-Request-ID':secrets.token_urlsafe(24)},json={'session_id':job['session_id'],'target_age':value}).status_code,422)
        self.assertEqual(len(self.queue.jobs),1)
    def test_completed_image_expires_without_cancelling_photo_session(self):
        job,_=self.complete_prepare()
        clock=self.queue.clock
        self.queue.clock=lambda:clock()+121
        self.queue.sweep()
        self.assertIsNone(self.queue.jobs[job['job_id']].result)
        self.assertFalse(self.queue.sessions[job['session_id']].cancelled)

    def test_completion_is_idempotent_with_same_lease(self):
        job,lease=self.complete_prepare()
        response=self.w.post('/worker/v1/jobs/'+job['job_id']+'/complete',headers=self.wh,json={'lease':lease['lease'],'status':200,'result':{'session_id':'remote_fixture_session_1234'}})
        self.assertEqual(response.status_code,200)
    def test_lease_expiry_cannot_publish(self):
        job=self.prepare().json();lease=self.lease()
        self.queue.jobs[job['job_id']].lease_until=0
        response=self.w.post('/worker/v1/jobs/'+job['job_id']+'/complete',headers=self.wh,json={'lease':lease['lease'],'status':200,'result':{}})
        self.assertEqual(response.status_code,410)
    def test_request_retry_is_idempotent_but_payload_change_is_not(self):
        nonce=secrets.token_urlsafe(24);first=self.prepare(nonce=nonce);second=self.prepare(nonce=nonce)
        self.assertEqual(first.json()['job_id'],second.json()['job_id'])
        self.assertEqual(len(self.queue.jobs),1)
    def test_revoking_account_invalidates_access_and_refresh(self):
        uid=self.alice.get('/api/cloud/me').json()['id']
        self.assertEqual(self.admin.delete('/api/cloud/admin/users/'+uid).status_code,200)
        self.assertEqual(self.alice.get('/api/cloud/me').status_code,401)
        self.assertEqual(self.alice.post('/auth/refresh',json={}).status_code,401)
        self.assertFalse(any(s.owner==uid and not s.cancelled for s in self.queue.sessions.values()))

if __name__=='__main__':unittest.main()
