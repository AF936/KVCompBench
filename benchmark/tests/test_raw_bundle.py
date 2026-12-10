import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch


FRAMEWORK = Path(__file__).resolve().parents[1] / 'compression_framework'
REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(FRAMEWORK))

from kv_pages import Pages, dataset_configs, validation_subset
from page_alignment import aligned_dataset_configs
from raw_bundle_pages import RawBundlePages, SCHEMA


class RawBundle(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.data = bytes(range(10))
        self.records = [
            {'id': 'a', 'offset': 0, 'bytes': 5, 'dtype': 'torch.float32'},
            {'id': 'b', 'offset': 5, 'bytes': 5, 'dtype': 'torch.bfloat16'},
        ]
        self.bundle = self.root / 'bundle.pt'
        torch.save(
            {
                'schema': SCHEMA,
                'data': torch.tensor(list(self.data), dtype=torch.uint8),
                'block_bytes': 4,
                'records': self.records,
                'record_count': 2,
                'raw_bytes': len(self.data),
            },
            self.bundle,
        )

    def tearDown(self):
        self.temporary.cleanup()

    def test_pages_preserve_record_boundaries_and_bytes(self):
        pages = Pages(self.bundle, {'layout': 'raw_bundle', 'block_bytes': 4})
        self.assertIsInstance(pages, RawBundlePages)
        self.assertEqual(len(pages), 4)
        self.assertEqual(
            [(pages.descriptor(i)['record_id'],
              pages.descriptor(i)['page_in_record'],
              pages.descriptor(i)['raw_bytes']) for i in range(4)],
            [('a', 0, 4), ('a', 1, 1), ('b', 0, 4), ('b', 1, 1)],
        )
        self.assertEqual(b''.join(pages[i] for i in range(4)), self.data)
        for index in range(4):
            descriptor = pages.descriptor(index)
            self.assertEqual(descriptor['data_bytes'], descriptor['raw_bytes'])
            self.assertEqual(descriptor['scale_bytes'], 0)
            self.assertEqual(pages.split_page(index, pages[index]),
                             (pages[index], b''))

    def test_validation_subset_uses_representative_pages(self):
        pages = Pages(self.bundle, {'layout': 'raw_bundle', 'block_bytes': 4})
        subset = validation_subset(pages)
        self.assertEqual(subset.indices, [0, 1, 3])
        self.assertEqual(b''.join(subset[i] for i in range(len(subset))),
                         self.data[:4] + self.data[4:5] + self.data[9:10])

    def test_dataset_configs_accepts_raw_bundle_and_skips_lcm_alignment(self):
        settings = self.root / 'settings.ini'
        settings.write_text(
            '[benchmark]\nlcm_bf16 = 8\nlcm_fp8 = 4\n'
            '[benchmark_datasets]\nbundle.pt = 4\n'
            '[dataset:bundle.pt]\nlayout = raw_bundle\n',
            encoding='utf-8',
        )
        layouts = dataset_configs(settings)
        self.assertEqual(layouts['bundle.pt']['layout'], 'raw_bundle')
        aligned = aligned_dataset_configs(settings, self.root)
        self.assertEqual(aligned['bundle.pt']['layout'], 'raw_bundle')
        pages = Pages(self.bundle, aligned['bundle.pt'])
        self.assertEqual(len(pages), 4)

    def test_block_size_must_match_bundle(self):
        with self.assertRaisesRegex(ValueError, 'block_bytes'):
            Pages(self.bundle, {'layout': 'raw_bundle', 'block_bytes': 8})

    def test_records_must_cover_payload_without_gaps_or_overlap(self):
        bad = self.root / 'bad.pt'
        torch.save(
            {
                'schema': SCHEMA,
                'data': torch.tensor(list(self.data), dtype=torch.uint8),
                'block_bytes': 4,
                'records': [
                    {'id': 'a', 'offset': 0, 'bytes': 4},
                    {'id': 'b', 'offset': 5, 'bytes': 5},
                ],
            },
            bad,
        )
        with self.assertRaisesRegex(ValueError, 'contiguous'):
            Pages(bad, {'layout': 'raw_bundle', 'block_bytes': 4})

    def test_data_must_be_uint8(self):
        bad = self.root / 'bad-dtype.pt'
        torch.save(
            {
                'schema': SCHEMA,
                'data': torch.zeros(10, dtype=torch.bfloat16),
                'block_bytes': 4,
                'records': [{'id': 'a', 'offset': 0, 'bytes': 20}],
            },
            bad,
        )
        with self.assertRaisesRegex(ValueError, 'uint8'):
            Pages(bad, {'layout': 'raw_bundle', 'block_bytes': 4})

    def test_builder_preserves_tensor_bytes_and_metadata(self):
        source = self.root / 'source'
        (source / 'nested').mkdir(parents=True)
        first = torch.arange(6, dtype=torch.bfloat16)
        second = torch.arange(3, dtype=torch.float32)
        torch.save(
            {'data': first, 'sample_id': 'A', 'stage': 'prefill', 'rank': 0,
             'state_name': 'state_0', 'tensor_role': 'short_conv_state'},
            source / 'a.pt',
        )
        torch.save(
            {'data': second, 'sample_id': 'B', 'stage': 'decode_end', 'rank': 1,
             'state_name': 'state_1', 'tensor_role': 'recurrent_state'},
            source / 'nested' / 'b.pt',
        )
        output = self.root / 'built.pt'
        subprocess.run(
            [sys.executable, str(REPOSITORY / 'scripts/build_raw_bundle.py'),
             '--input', str(source), '--output', str(output),
             '--block-bytes', '8'],
            check=True,
            cwd=str(REPOSITORY),
            capture_output=True,
            text=True,
        )
        payload = torch.load(output, weights_only=True, mmap=True)
        self.assertEqual(payload['schema'], SCHEMA)
        self.assertEqual(payload['record_count'], 2)
        self.assertEqual([record['id'] for record in payload['records']],
                         ['A:prefill:rank_0000:state_0:short_conv_state',
                          'B:decode_end:rank_0001:state_1:recurrent_state'])
        expected = (
            first.view(torch.uint8).numpy().tobytes()
            + second.view(torch.uint8).numpy().tobytes()
        )
        self.assertEqual(payload['data'].numpy().tobytes(), expected)
        self.assertEqual([record['offset'] for record in payload['records']],
                         [0, first.numel() * first.element_size()])

        filtered = self.root / 'filtered.pt'
        subprocess.run(
            [sys.executable,
             str(REPOSITORY / 'scripts/build_raw_bundle.py'),
             '--input', str(source), '--output', str(filtered),
             '--include', '**/a.pt',
             '--block-bytes', '8'],
            check=True,
            cwd=str(REPOSITORY),
            capture_output=True,
            text=True,
        )
        filtered_payload = torch.load(filtered, weights_only=True, mmap=True)
        self.assertEqual(filtered_payload['record_count'], 1)
        self.assertEqual(filtered_payload['records'][0]['source_file'],
                         'a.pt')

    def test_builder_rejects_additional_tensor_fields(self):
        source = self.root / 'extra-tensor'
        source.mkdir()
        torch.save(
            {
                'data': torch.arange(4, dtype=torch.bfloat16),
                'scale': torch.ones(2, dtype=torch.float32),
            },
            source / 'invalid.pt',
        )
        with self.assertRaises(subprocess.CalledProcessError):
            subprocess.run(
                [sys.executable,
                 str(REPOSITORY / 'scripts/build_raw_bundle.py'),
                 '--input', str(source), '--output', str(self.root / 'bad.pt')],
                check=True,
                cwd=str(REPOSITORY),
                capture_output=True,
                text=True,
            )


if __name__ == '__main__':
    unittest.main()
