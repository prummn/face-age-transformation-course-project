"""Scheduling policy checks; no SDK request, GPU allocation or real model."""
from pathlib import Path
import json
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cloud import agent


class ComputePolicyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = patch.object(agent, 'ROOT', Path(self.temp.name))
        self.root.start()

    def tearDown(self):
        self.root.stop()
        self.temp.cleanup()

    def make_agent(self, provider):
        return agent.Agent(dict(url='https://example.test', token='test', provider=provider))

    def test_paid_provider_never_calls_platform_scheduler(self):
        worker = self.make_agent('suanjia')
        worker.read_health = Mock(return_value={})
        with patch.object(agent.subprocess, 'run') as schedule:
            with self.assertRaisesRegex(RuntimeError, '算家云模型服务未就绪'):
                worker.ensure_ready()
            schedule.assert_not_called()
        self.assertIsNone(worker.owned)

    def test_yicloud_temporary_quota_message_keeps_same_request_queued(self):
        worker = self.make_agent('yicloud')
        ready = dict(ready=True, engine='e4e / StyleGAN2', control={'kind': 'target_age'})
        worker.read_health = Mock(side_effect=[{}, {}, ready])
        worker.receipt = Mock(return_value={'job_id': 'fixture-job'})
        worker.stop.wait = Mock()
        sdk = types.SimpleNamespace(client=lambda: (None, None),
            recorded_job=lambda *args: types.SimpleNamespace(Phase='Inqueue', Message='insufficient group quota: memory'))
        with patch.dict(sys.modules, {'deploy_yicloud': sdk}), patch.object(agent.subprocess, 'run', return_value=types.SimpleNamespace(returncode=0)) as schedule:
            worker.ensure_ready()
            self.assertEqual(schedule.call_count, 1)
            command=schedule.call_args.args[0]
            self.assertEqual(command[command.index('--max-running-duration')+1],'none')
        self.assertEqual(worker.state, 'ready')
        self.assertEqual(worker.blocked_until, 0)

    def test_connection_receipt_requires_acknowledged_heartbeat_and_has_no_credentials(self):
        worker=self.make_agent('suanjia')
        worker.stop.is_set=Mock(side_effect=[False,True]);worker.stop.wait=Mock()
        worker.api=Mock(return_value=(200,{'transport':{'gzip_requests':True,'image_aliases':1,'png_deltas':1}}))
        worker.heartbeat()
        receipt=json.loads((worker.run_dir/'connection.json').read_text())
        self.assertIn('acknowledged_at',receipt)
        self.assertEqual(set(receipt),{'pid','acknowledged_at','active','transport'})
        self.assertEqual(receipt['transport'],dict(gzip_requests=True,image_aliases=True,png_deltas=True))
        self.assertEqual((worker.run_dir/'connection.json').stat().st_mode & 0o777,0o600)

    def test_failed_heartbeat_does_not_claim_connected(self):
        worker=self.make_agent('suanjia')
        worker.stop.is_set=Mock(side_effect=[False,True]);worker.stop.wait=Mock()
        worker.api=Mock(return_value=(401,{}))
        worker.heartbeat()
        self.assertFalse((worker.run_dir/'connection.json').exists())

    def test_historical_usage_and_legacy_daily_budget_do_not_block_debugging(self):
        worker=self.make_agent('yicloud')
        worker.config['daily_gpu_seconds']=1
        worker.daily={agent.time.strftime('%Y-%m-%d',agent.time.gmtime()):1000000}
        worker.read_health=Mock(return_value=dict(ready=True,engine='e4e / StyleGAN2',control={'kind':'target_age'}))
        worker.ensure_ready()
        self.assertEqual(worker.state,'ready')

    def test_idle_release_requires_one_hour_and_owned_free_gpu(self):
        worker=self.make_agent('yicloud');worker.owned='fixture-job';worker.last_work=100
        worker.config['idle_seconds']=1
        with patch.object(agent.time,'monotonic',return_value=3699):self.assertFalse(worker.idle_expired())
        with patch.object(agent.time,'monotonic',return_value=3700):self.assertTrue(worker.idle_expired())
        with patch.object(agent.time,'monotonic',return_value=9000):
            worker.active={'id':'fixture'};self.assertFalse(worker.idle_expired())
            worker.active=None;worker.owned=None;self.assertFalse(worker.idle_expired())
            worker.owned='fixture';worker.provider='suanjia';self.assertFalse(worker.idle_expired())


if __name__ == '__main__':
    unittest.main()
