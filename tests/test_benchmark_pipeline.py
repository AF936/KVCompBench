"""Public CLI and shared native/search orchestration contract."""
import configparser
import contextlib
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'benchmark/compression_framework'), str(ROOT/'benchmark/autoselection')]
import benchmark_command
import kvbench


def arguments(settings, **changes):
    values = dict(settings=str(settings), mode='raw', output=None, input=None, datasets=None,
                  methods=None, paths=None, stage=None, sample=None, encode_weight=None,
                  gpu=None, codecs=None, cpu_only=False, validate_only=False, plan=False)
    return SimpleNamespace(**(values | changes))


class Pipeline(unittest.TestCase):
    def fixture(self, folder):
        root=Path(folder)
        settings=root/'settings.ini'
        settings.write_text('[benchmark]\nmode=raw\n[benchmark_datasets]\ncache.pt=128\n'
                            '[dataset:cache.pt]\nlayout=kv\naxes=layer,token,latent\npage_tokens=2\n[paths]\noutput=benchmark/output/example\n'
                            '[preprocessing]\nmethods=delta\n[scheduler]\nenabled=false\ngpus=2\n',encoding='utf-8')
        import torch
        inputs=root/'benchmark/input';inputs.mkdir(parents=True)
        torch.save(torch.zeros(1,4,8,dtype=torch.bfloat16),inputs/'cache.pt')
        return root, settings

    def test_plan_has_no_writes_or_measurements(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, settings=self.fixture(tmp)
            with patch.object(benchmark_command.subprocess,'run') as child, contextlib.redirect_stdout(io.StringIO()):
                benchmark_command.run(arguments(settings,plan=True),root,lambda _:Path(sys.executable),lambda _: {},lambda p:root/p)
            child.assert_not_called()
            self.assertFalse((root/'benchmark/output').exists())

    def test_both_modes_share_native_stage_and_report(self):
        for mode in ('raw','preprocessing'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root, settings=self.fixture(tmp)
                calls=[]
                def child(command,**kwargs):
                    calls.append(list(command))
                    if any(Path(x).name == 'runner.py' for x in command):
                        native=Path(command[command.index('--output')+1]);native.mkdir(parents=True)
                        (native/'result.csv').write_text('execution_path,validation_only,blocks,verified_blocks\nCPU-CPU,False,1,1\n')
                    return SimpleNamespace(returncode=0)
                with patch.object(benchmark_command.subprocess,'run',side_effect=child):
                    benchmark_command.run(arguments(settings,mode=mode,cpu_only=True),root,lambda _:Path(sys.executable),lambda _: {},lambda p:root/p)
                self.assertTrue(any(Path(x).name == 'runner.py' for x in calls[0]))
                self.assertIn('--baseline',calls[-1])
                self.assertEqual('--run-dir' in calls[-1],mode=='preprocessing')
                self.assertEqual(len(calls),3 if mode=='preprocessing' else 2)
                if mode=='preprocessing':
                    c=configparser.ConfigParser();c.read(root/'benchmark/output/example/search-settings.ini')
                    self.assertEqual(dict(c['scheduler']),dict(c['autoselection.scheduler']))
                    self.assertEqual(c['autoselection']['paths'],'CPU-CPU')

    def test_bundle_rejects_preprocessing_before_measurement(self):
        with tempfile.TemporaryDirectory() as tmp:
            root,settings=self.fixture(tmp)
            settings.write_text(settings.read_text().replace('layout=kv','layout=raw_bundle'))
            with self.assertRaisesRegex(ValueError,'raw_bundle'):
                benchmark_command.prepare(arguments(settings,mode='preprocessing'),root,lambda p:root/p)

    def test_obsolete_commands_are_rejected(self):
        for name in ('run','autoselect','cli'):
            with self.subTest(command=name),patch.object(sys,'argv',['kvbench.py',name]),contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:kvbench.main()
                self.assertEqual(error.exception.code,2)


if __name__=='__main__':unittest.main()
