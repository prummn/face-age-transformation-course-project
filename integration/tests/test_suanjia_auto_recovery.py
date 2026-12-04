"""Recovery policy tests; no real platform login, power, rental or GPU calls."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

SOURCE=Path(__file__).resolve().parents[1]/'hosts/suanjia/tencent_recover.py'
SPEC=importlib.util.spec_from_file_location('tencent_recover',SOURCE)
recovery=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(recovery)


class RecoveryPolicyTests(unittest.TestCase):
    config={'accounts_db':'fixture.sqlite'}

    def test_only_exact_single_instance_can_be_selected(self):
        self.assertEqual(recovery.menu_choice('\x1b[32m0) NCoXiu1C RTX3090\x1b[0m','NCoXiu1C'),'0')
        self.assertEqual(recovery.menu_choice('│ 3 │ NCoXiu1C │','NCoXiu1C'),'3')
        self.assertEqual(recovery.menu_choice('\r0 NCoXiu1C-默认项目-示例单位\n\r输入服务器序号>','NCoXiu1C'),'0')
        self.assertIsNone(recovery.menu_choice('0) NCoXiu1C2-other','NCoXiu1C'))
        self.assertIsNone(recovery.menu_choice('0) other\n1) NCoXiu1C\n2) NCoXiu1C','NCoXiu1C'))

    def test_unselected_paid_host_is_never_contacted_or_started(self):
        with patch.object(recovery,'selected_provider',return_value='yicloud'),patch.object(recovery,'relay') as relay,patch.object(recovery,'platform_bootstrap') as boot:
            self.assertEqual(recovery.recover(self.config,{})['phase'],'paused')
            relay.assert_not_called();boot.assert_not_called()

    def test_healthy_worker_uses_probe_only(self):
        with patch.object(recovery,'selected_provider',return_value='suanjia'),patch.object(recovery,'relay',return_value={'ready':True}) as relay,patch.object(recovery,'platform_bootstrap') as boot:
            self.assertEqual(recovery.recover(self.config,{})['phase'],'ready')
            relay.assert_called_once_with(self.config,'probe');boot.assert_not_called()

    def test_missing_relay_uses_platform_recovery(self):
        with patch.object(recovery,'selected_provider',return_value='suanjia'),patch.object(recovery,'relay',return_value=None),patch.object(recovery,'platform_bootstrap') as boot:
            self.assertEqual(recovery.recover(self.config,{})['phase'],'starting')
            boot.assert_called_once_with(self.config)

    def test_model_start_uses_existing_restricted_relay(self):
        with patch.object(recovery,'selected_provider',return_value='suanjia'),patch.object(recovery,'relay',side_effect=[{'ready':False},{'start_requested':True}]) as relay,patch.object(recovery,'platform_bootstrap') as boot:
            self.assertEqual(recovery.recover(self.config,{})['phase'],'starting')
            self.assertEqual(relay.call_args.args,(self.config,'start'));boot.assert_not_called()

    def test_switching_platform_during_check_cancels_start(self):
        with patch.object(recovery,'selected_provider',side_effect=['suanjia','yicloud']),patch.object(recovery,'relay',return_value=None),patch.object(recovery,'platform_bootstrap') as boot:
            self.assertEqual(recovery.recover(self.config,{})['phase'],'paused');boot.assert_not_called()

    def test_authentication_backoff_prevents_repeated_login(self):
        with patch.object(recovery,'selected_provider',return_value='suanjia'),patch.object(recovery,'relay',return_value=None),patch.object(recovery,'platform_bootstrap') as boot:
            previous={'provider':'suanjia','phase':'authentication_failed','retry_at':recovery.time.time()+300}
            self.assertEqual(recovery.recover(self.config,previous)['phase'],'authentication_failed');boot.assert_not_called()

    def test_platform_menu_uses_enter_and_only_fixed_start_command(self):
        class ExpectError(Exception):pass
        class Timeout(ExpectError):pass
        class End(ExpectError):pass
        child=Mock()
        child.expect.return_value=0
        child.read_nonblocking.side_effect=['\r0 NCoXiu1C-默认项目-单位\n\r输入服务器序号>',Timeout()]
        child.match={1:'0'}
        module=types.SimpleNamespace(spawn=Mock(return_value=child),TIMEOUT=Timeout,EOF=End,ExceptionPexpect=ExpectError)
        with tempfile.TemporaryDirectory() as temp:
            secret=Path(temp)/'password';secret.write_text('fixture-secret\n')
            config=dict(password_file=str(secret),known_hosts='/fixture/known_hosts',instance='NCoXiu1C',accounts_db='fixture.sqlite')
            with patch.dict(sys.modules,{'pexpect':module}),patch.dict(recovery.os.environ,{},clear=True),patch.object(recovery.time,'sleep'),patch.object(recovery,'selected_provider',return_value='suanjia'):
                recovery.platform_bootstrap(config)
        sent=[call.args[0] for call in child.send.call_args_list]
        self.assertEqual(sent[:2],['0','\n'])
        self.assertTrue(sent[2].startswith('bash /root/start_face_age.sh start;'))
        self.assertTrue(sent[2].endswith('\r'))
        self.assertEqual(sent[3],'exit\r')
        self.assertNotIn('fixture-secret',''.join(sent))


if __name__=='__main__':unittest.main()
