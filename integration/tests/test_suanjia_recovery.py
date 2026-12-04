"""Application-only hosts recovery; no real network, hosts edits or GPU use."""
import importlib.util
from pathlib import Path
import ssl
import tempfile
import unittest
from unittest.mock import MagicMock, patch


SOURCE = Path(__file__).resolve().parents[1] / 'hosts/suanjia/restore_cloud_address.py'
SPEC = importlib.util.spec_from_file_location('restore_cloud_address', SOURCE)
recovery = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(recovery)


class HostsRecoveryTests(unittest.TestCase):
    config = dict(hostname='api.prummn.site', address='192.0.2.4')

    def invoke(self, original, *, tls_error=None, body=None):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            hosts = root / 'hosts'
            hosts.write_text(original)
            context = MagicMock()
            if tls_error:
                context.wrap_socket.side_effect = tls_error
            response = MagicMock(status=200)
            response.read.return_value = body or b'{"service":"face-age-cloud","status":"ok"}'
            with patch.object(recovery.ssl, 'create_default_context', return_value=context), \
                    patch.object(recovery.socket, 'create_connection'), \
                    patch.object(recovery.http.client, 'HTTPResponse', return_value=response):
                try:
                    recovery.restore(self.config, hosts, root / 'backups')
                except Exception as error:
                    return hosts.read_text(), list(root.glob('backups/*')), error, context
            return hosts.read_text(), list(root.glob('backups/*')), None, context

    def test_certificate_failure_does_not_change_hosts(self):
        original = '127.0.0.1 localhost\n'
        current, backups, error, _ = self.invoke(original, tls_error=ssl.SSLCertVerificationError())
        self.assertIsInstance(error, ssl.SSLCertVerificationError)
        self.assertEqual(current, original)
        self.assertEqual(backups, [])

    def test_wrong_service_does_not_change_hosts(self):
        original = '127.0.0.1 localhost\n'
        current, backups, error, _ = self.invoke(original, body=b'{"service":"unrelated","status":"ok"}')
        self.assertIsInstance(error, RuntimeError)
        self.assertEqual(current, original)
        self.assertEqual(backups, [])

    def test_replace_only_application_name_preserving_other_aliases(self):
        original = '127.0.0.1 localhost\n192.0.2.3 api.prummn.site other.example # shared\n'
        current, backups, error, context = self.invoke(original)
        self.assertIsNone(error)
        self.assertIn('127.0.0.1 localhost\n', current)
        self.assertIn('192.0.2.3 other.example # shared\n', current)
        self.assertIn('192.0.2.4 api.prummn.site ', current)
        self.assertEqual(len(backups), 1)
        self.assertEqual(context.wrap_socket.call_args.kwargs['server_hostname'], 'api.prummn.site')

    def test_current_mapping_is_idempotent(self):
        original = '127.0.0.1 localhost\n192.0.2.4 api.prummn.site\n'
        current, backups, error, _ = self.invoke(original)
        self.assertIsNone(error)
        self.assertEqual(current, original)
        self.assertEqual(backups, [])

    def test_existing_correct_entry_does_not_hide_stale_duplicate(self):
        original = '192.0.2.3 api.prummn.site\n192.0.2.4 api.prummn.site\n'
        current, backups, error, _ = self.invoke(original)
        self.assertIsNone(error)
        self.assertEqual(current.count('api.prummn.site'), 1)
        self.assertNotIn('192.0.2.3', current)
        self.assertEqual(len(backups), 1)


if __name__ == '__main__':
    unittest.main()
