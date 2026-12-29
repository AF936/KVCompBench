"""Byte coverage and semantic rejection across external cache representations."""
import configparser
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'benchmark/compression_framework'))
from kv_pages import Pages, dataset_configs
from input_formats import discover_inputs, tensor_leaves
from input_collection import dataset_id, dataset_filename
from page_alignment import aligned_dataset_configs


def raw(t):
    return t.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


class Inputs(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def pages(self, value, **options):
        path = self.root/('Cache'+str(len(list(self.root.glob('*.pt'))))+'.pt')
        torch.save(value, path)
        return Pages(path, dict(layout='auto', block_bytes=22, **options))

    def check_tree(self, value):
        pages = self.pages(value)
        expected = b''.join(raw(t) for _, t in tensor_leaves(value))
        actual = b''.join(pages[i] for i in range(len(pages)))
        self.assertEqual(expected, actual)
        self.assertEqual(len(actual), sum(pages.descriptor(i)['raw_bytes'] for i in range(len(pages))))
        self.assertTrue(pages.raw_only)

    def test_merged_kv_alias_and_metadata_axes(self):
        t = torch.arange(2*2*7*3*4).reshape(2,2,7,3,4).bfloat16()
        pages = self.pages(dict(kv=t, layout='L,KV,T,H,D', model='fixture'), page_tokens='3')
        self.assertEqual(pages.axes, ['layer','kv','token','head','dim'])
        self.assertEqual(pages.dataset_metadata['model'], 'fixture')
        self.assertEqual(sum(len(pages[i]) for i in range(len(pages))), t.numel()*2)
        for i in range(len(pages)):
            d=pages.descriptor(i)
            expected=t[d['coordinates']['layer']:d['coordinates']['layer']+1,:,d['token_start']:d['token_stop']]
            self.assertEqual(pages[i],raw(expected))

    def test_aliases_and_nested_pointer(self):
        t=torch.arange(24).reshape(2,3,4).bfloat16()
        for key in ('data','kv','kv_cache','tensor','cache'):
            p=self.pages({key:t})
            self.assertEqual(b''.join(p[i] for i in range(len(p))),raw(t))
        p=self.pages({'outer':[{'a/b':t}]}, tensor_key='/outer/0/a~1b')
        self.assertEqual(b''.join(p[i] for i in range(len(p))),raw(t))

    def test_ambiguous_payload_rejected(self):
        with self.assertRaisesRegex(ValueError,'Ambiguous'):
            self.pages({'kv':torch.ones(2), 'data':torch.zeros(2)})

    def test_legacy_hf_ragged_layers(self):
        self.check_tree(tuple((torch.randn(1,2,n,4).half(),torch.randn(1,2,n,4).half()) for n in (3,7)))

    def test_exported_cache_and_mixed_linear_states(self):
        self.check_tree({'key_cache':[torch.ones(1,2,3,4).half()],
                         'value_cache':[torch.zeros(1,2,3,4).half()],
                         'recurrent':torch.arange(7,dtype=torch.float32),
                         'short_conv':torch.ones(9,dtype=torch.bfloat16)})

    def test_noncontiguous_scalar_empty_and_integer_payloads(self):
        self.check_tree({'states': [torch.arange(60).reshape(3,4,5).transpose(0,2),
                                    torch.tensor(7.), torch.empty(0),torch.tensor([True,False]),
                                    torch.tensor([1+2j],dtype=torch.complex64)]})

    def test_sparse_constituents_without_densification(self):
        t=torch.eye(3).to_sparse()
        p=self.pages({'states':t})
        self.assertEqual(b''.join(p[i] for i in range(len(p))),raw(t._indices())+raw(t._values()))
        self.assertEqual(p.dataset_metadata['tensor_representations'][0]['shape'],[3,3])

    def test_quantized_integer_payload_and_qparams(self):
        t=torch.quantize_per_tensor(torch.arange(12).float(),.25,3,torch.qint8)
        p=self.pages({'states':t})
        self.assertEqual(b''.join(p[i] for i in range(len(p))),raw(t.int_repr()))
        r=p.dataset_metadata['tensor_representations'][0]
        self.assertEqual((r['scale'],r['zero_point']),(.25,3))
        t=torch.quantize_per_channel(torch.randn(2,7),torch.tensor([.1,.2]),torch.tensor([1,2]),0,torch.qint8)
        p=self.pages({'states':t})
        self.assertEqual(b''.join(p[i] for i in range(len(p))),raw(t.int_repr())+raw(t.q_per_channel_scales())+raw(t.q_per_channel_zero_points()))

    def test_unknown_tensor_siblings_are_not_dropped(self):
        value={'kv':torch.ones(2,3).bfloat16(),'recurrent_state':torch.arange(11).float()}
        self.check_tree(value)

    def test_empty_payload_rejected(self):
        with self.assertRaisesRegex(ValueError,'empty|no dense'):
            self.pages({'states':[]})

    def test_axis_mismatch_is_not_guessed(self):
        with self.assertRaisesRegex(ValueError,'Axes count'):
            self.pages({'kv':torch.ones(2,4).bfloat16(),'axes':['L','KV','T']})
        with self.assertRaisesRegex(ValueError,'size 2'):
            self.pages({'kv':torch.ones(2,3,4).bfloat16(),'axes':['L','KV','T']})

    def test_fp8_scale_flat_cross_element_boundaries(self):
        t=torch.arange(24).reshape(2,3,4).to(torch.float8_e4m3fn)
        scale=torch.arange(6,dtype=torch.float32).reshape(2,3,1)
        p=self.pages(dict(data=t,scale=scale))
        self.assertEqual(b''.join(p[i] for i in range(len(p))),raw(t)+raw(scale))

    def test_native_fp8_without_standard_scales_preserves_raw(self):
        t=torch.arange(16).to(torch.float8_e4m3fn)
        self.check_tree(t)
        self.check_tree({'data':t,'scale':torch.tensor(.25)})

    def test_safetensors(self):
        try:
            from safetensors.torch import save_file
        except ImportError:
            self.skipTest('optional safetensors package')
        t=torch.arange(24).reshape(2,3,4).bfloat16()
        path=self.root/'cache.safetensors'
        save_file({'kv':t},str(path),metadata={'model':'fixture'})
        p=Pages(path,dict(layout='auto',block_bytes=16))
        self.assertEqual(b''.join(p[i] for i in range(len(p))),raw(t))
        self.assertEqual(p.dataset_metadata['metadata']['model'],'fixture')

    def test_legacy_torch_serialization(self):
        t=torch.arange(20).bfloat16();path=self.root/'legacy.pth'
        torch.save(t,path,_use_new_zipfile_serialization=False)
        p=Pages(path,dict(layout='auto',block_bytes=16))
        self.assertEqual(b''.join(p[i] for i in range(len(p))),raw(t))

    def test_numpy_and_bytes(self):
        a=np.arange(30,dtype=np.float16).reshape(3,10)
        np.save(self.root/'a.npy',a)
        np.savez(self.root/'a.npz',k=a,v=a.T)
        (self.root/'a.bin').write_bytes(bytes(range(99)))
        for file,expected in [('a.npy',a.tobytes()),('a.npz',a.tobytes()+a.T.tobytes()),('a.bin',bytes(range(99)))]:
            p=Pages(self.root/file,dict(layout='auto',block_bytes=16))
            self.assertEqual(b''.join(p[i] for i in range(len(p))),expected)

    def test_no_numpy_pickle(self):
        np.save(self.root/'bad.npy',np.array([{'evil':'object'}],dtype=object))
        with self.assertRaises(ValueError):
            Pages(self.root/'bad.npy',dict(layout='auto',block_bytes=16))

    def test_case_sensitive_paths_and_alignment(self):
        t=torch.ones(2,2,7,3,4).bfloat16()
        torch.save(dict(kv=t,layout='L,KV,T,H,D'),self.root/'UPPER.pt')
        settings=self.root/'settings.ini'
        settings.write_text('[benchmark_datasets]\nUPPER.pt=1024\n[benchmark]\nlcm_bf16=0\n')
        self.assertIn('UPPER.pt',dataset_configs(settings))
        layout=aligned_dataset_configs(settings,self.root)['UPPER.pt']
        self.assertEqual(layout['layout'],'kv')
        self.assertEqual(layout['dtype'],'bf16')

    def test_resolved_bare_tensor_can_be_reopened(self):
        t=torch.arange(40).bfloat16()
        path=self.root/'Bare.pt';torch.save(t,path)
        settings=self.root/'bare.ini'
        settings.write_text('[benchmark_datasets]\nBare.pt=16\n[benchmark]\nlcm_bf16=0\n')
        layout=aligned_dataset_configs(settings,self.root)['Bare.pt']
        p=Pages(path,layout)
        self.assertEqual(b''.join(p[i] for i in range(len(p))),raw(t))

    def test_format_identifiers_and_discovery(self):
        for name in ('CACHE.pt','CACHE.npy','CACHE.npz','nested/CACHE.safetensors'):
            self.assertEqual(dataset_filename(dataset_id(name)),name)
            path=self.root/name;path.parent.mkdir(exist_ok=True);path.touch()
        self.assertEqual(len(set(dataset_id(n) for n in ('CACHE.pt','CACHE.npy','CACHE.npz'))),3)
        self.assertEqual(len(discover_inputs(self.root)),4)
        self.assertEqual(dataset_id('CACHE'),dataset_id('CACHE.pt'))


if __name__=='__main__':
    unittest.main()
