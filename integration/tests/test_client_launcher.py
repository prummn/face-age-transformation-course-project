import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import client_launcher


class ClientLauncherTests(unittest.TestCase):
    def test_packaged_assets_include_local_face_hand_and_wasm_models(self):
        from frontend_bundle import frontend_files
        paths = {rel.as_posix() for _,rel in frontend_files(Path(__file__).resolve().parents[2])}
        for required in ('assets/vision/face_landmarker.task','assets/vision/hand_landmarker.task',
                         'assets/vision/wasm/vision_wasm_internal.wasm','assets/vision/LICENSE'):
            self.assertIn(required, paths)
        self.assertFalse(any('review' in path for path in paths))

    def test_double_click_opens_cloud_without_ssh_or_gpu_wait(self):
        with patch.object(sys,'argv',['face-age-client']),patch.object(client_launcher.webbrowser,'open',return_value=True) as browser,patch.object(client_launcher,'run') as legacy:
            self.assertEqual(client_launcher.main(),0)
            browser.assert_called_once_with('https://api.prummn.site/')
            legacy.assert_not_called()

    def test_resource_root_source_mode(self):
        self.assertEqual(client_launcher.resource_root(), Path(__file__).resolve().parents[2])

    def test_ssh_command_uses_loopback_forward(self):
        command = client_launcher.ssh_command("my-gpu-host", 43111, 65512)
        self.assertIn("127.0.0.1:43111:127.0.0.1:65512", command)
        self.assertEqual(command[-1], "my-gpu-host")
        self.assertIn("ExitOnForwardFailure=yes", command)

    def test_direct_http_is_only_allowed_for_loopback(self):
        self.assertEqual(client_launcher.validate_direct("http://127.0.0.1:65512"), "http://127.0.0.1:65512")
        with self.assertRaises(ValueError):
            client_launcher.validate_direct("http://gpu.example:65512")
        with self.assertRaises(ValueError):
            client_launcher.validate_direct("gpu.example:65512")

    def test_config_does_not_override_explicit_cli(self):
        args = client_launcher.make_parser().parse_args(["--host", "explicit"])
        merged = client_launcher.merge_options(args, {"host": "config", "remote_port": 9000})
        self.assertEqual(merged.host, "explicit")
        self.assertEqual(merged.remote_port, 9000)

    def test_no_server_or_platform_is_preselected(self):
        merged = client_launcher.merge_options(client_launcher.make_parser().parse_args([]), {})
        self.assertEqual(merged.mode, 'direct')
        self.assertIsNone(merged.host)
        self.assertIsNone(merged.direct_url)

    def test_disallows_credentials_paths_and_invalid_options(self):
        for url in ('https://u:p@example.org', 'https://example.org/api', 'https://example.org?token=secret'):
            with self.assertRaises(ValueError):client_launcher.validate_direct(url)
        for options in ({'duration':float('inf')}, {'page_port':0}, {'health_timeout':-1}):
            with self.assertRaises(ValueError):
                client_launcher.merge_options(client_launcher.make_parser().parse_args([]), options)
        with self.assertRaises(ValueError):client_launcher.ssh_command('-Fbad',1,2)

    def test_early_ssh_failure_is_reported(self):
        from unittest.mock import Mock
        with self.assertRaisesRegex(RuntimeError, 'SSH'):
            client_launcher.wait_ready('http://127.0.0.1:1',1,process=Mock(poll=lambda:1))

    def test_config_must_be_json_object(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            path.write_text("[]", encoding="utf-8")
            with self.assertRaises(ValueError):
                client_launcher.read_config(path)

    def test_packaged_root_uses_meipass(self):
        with patch.object(client_launcher.sys, "_MEIPASS", "/tmp/fake-client", create=True):
            self.assertEqual(client_launcher.resource_root(), Path("/tmp/fake-client").resolve())


if __name__ == "__main__":
    unittest.main()
