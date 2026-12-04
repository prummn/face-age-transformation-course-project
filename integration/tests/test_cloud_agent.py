"""Scheduling policy checks; no SDK request, GPU allocation or real model."""
from pathlib import Path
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
        self.assertEqual(worker.state, 'ready')
        self.assertEqual(worker.blocked_until, 0)


if __name__ == '__main__':
    unittest.main()
