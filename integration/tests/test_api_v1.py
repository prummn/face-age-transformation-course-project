"""Authentication and protocol tests; explicit fake engine, no quality claim."""
import importlib.util
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
spec = importlib.util.spec_from_file_location('face_age_backend_v1', Path(__file__).resolve().parents[1] / 'backend.py')
backend = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = backend
with patch.dict(os.environ, {'FACE_AGE_SKIP_INIT': '1', 'FACE_AGE_API_TOKEN': 'test-token'}):
    spec.loader.exec_module(backend)
from test_backend import FakeEngine


class APIV1Tests(unittest.TestCase):
    def setUp(self):
        self.patch = patch.object(backend, 'engine', FakeEngine())
        self.patch.start()
        backend.store.clear()
        self.client = TestClient(backend.app)
        self.auth = {'Authorization': 'Bearer test-token'}

    def tearDown(self):
        self.patch.stop()
        backend.store.clear()

    def test_no_auth_bypass_on_legacy_or_v1_routes(self):
        for prefix in ('/api', '/api/v1'):
            self.assertEqual(self.client.get(prefix+'/health').status_code, 401)
            for action in ('prepare', 'transform'):
                # Invalid bodies must still fail authentication before parsing.
                self.assertEqual(self.client.post(prefix+'/'+action, content=b'not json').status_code, 401)
            self.assertEqual(self.client.delete(prefix+'/sessions/missing').status_code, 401)
        self.assertEqual(self.client.get('/api/v1/health', headers={'Authorization':'Bearer wrong'}).status_code, 401)

    def test_versioned_health_and_legacy_compatibility(self):
        response = self.client.get('/api/v1/health', headers=self.auth)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()['api_version'], '1')
        self.assertEqual(response.json()['authentication'], 'bearer')
        self.assertEqual(self.client.get('/api/health', headers=self.auth).status_code, 200)

    def test_capabilities_has_stable_contract(self):
        response = self.client.get('/api/v1/capabilities', headers=self.auth)
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body['api_version'], '1')
        self.assertIn('control', body)
        self.assertEqual(body['native_size'], 1024)

    def test_versioned_prepare_transform_clear_use_same_engine(self):
        image = backend.image_data_url(np.zeros((256, 256, 3), dtype=np.uint8))
        response = self.client.post('/api/v1/prepare', headers=self.auth, json={
            'image':image, 'face':{'x':.1,'y':.1,'w':.5,'h':.5,'id':'selected'}})
        self.assertEqual(response.status_code, 200)
        session = response.json()['session_id']
        payload = {'session_id':session,'target_age':60,'request_id':'v1-test','preserve_color':False}
        result = self.client.post('/api/v1/transform', headers=self.auth, json=payload)
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()['request_id'], 'v1-test')
        self.assertEqual(result.json()['width'], 1024)
        self.assertTrue(result.json()['raw_image'].startswith('data:image/png;base64,'))
        self.assertEqual(self.client.delete('/api/v1/sessions/'+session,headers=self.auth).status_code,200)
        self.assertEqual(self.client.post('/api/v1/transform',headers=self.auth,json=payload).status_code,410)


if __name__ == '__main__':unittest.main()
