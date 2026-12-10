"""Byte-exact pages over a provenance-bearing raw tensor bundle."""
import bisect
import math
from pathlib import Path


SCHEMA = 'kvcompbench.raw-bundle.v1'


class RawBundlePages:
    def __init__(self, path, config):
        import torch

        self.torch = torch
        self.path = Path(path)
        value = torch.load(
            self.path, map_location='cpu', weights_only=True, mmap=True
        )
        if not isinstance(value, dict) or value.get('schema') != SCHEMA:
            raise ValueError('Expected schema ' + SCHEMA)

        data = value.get('data')
        if not isinstance(data, torch.Tensor) or data.dtype != torch.uint8:
            raise ValueError('Raw bundle data must be a torch.uint8 tensor')
        if data.ndim != 1:
            raise ValueError('Raw bundle data must be one-dimensional')
        self.data = data.contiguous()
        self.metadata = value
        self.dtype = 'raw_bundle'
        self.route_dtype = 'bf16'
        self.raw_only = True
        self.quantization_origin = 'mixed_raw_bundle'
        self.page_format = 'raw-bundle-v1'
        self.layout = 'raw_bundle'
        self.element_bytes = 1
        self.shape = [len(self.data)]

        configured_block = int(config['block_bytes'])
        bundle_block = value.get('block_bytes')
        if bundle_block is not None and int(bundle_block) != configured_block:
            raise ValueError(
                'Configured block_bytes does not match bundle block_bytes'
            )
        if configured_block <= 0:
            raise ValueError('block_bytes must be positive')
        self.block_bytes = configured_block

        records = value.get('records')
        if not isinstance(records, list) or not records:
            raise ValueError('Raw bundle requires a non-empty records list')
        self.records = []
        self.page_ends = []
        expected_offset = 0
        page_count = 0
        record_ids = set()
        for index, record in enumerate(records):
            if not isinstance(record, dict):
                raise ValueError('Raw bundle record must be an object')
            record_id = record.get('id')
            offset = record.get('offset')
            byte_count = record.get('bytes')
            if not isinstance(record_id, str) or not record_id:
                raise ValueError('Raw bundle record requires a non-empty id')
            if record_id in record_ids:
                raise ValueError('Duplicate raw bundle record id: ' + record_id)
            if type(offset) is not int or type(byte_count) is not int:
                raise ValueError(
                    'Raw bundle record offset and bytes must be integers'
                )
            if offset != expected_offset or byte_count <= 0:
                raise ValueError(
                    'Raw bundle records must be positive, contiguous and ordered'
                )
            expected_offset = offset + byte_count
            if expected_offset > len(self.data):
                raise ValueError('Raw bundle record exceeds data payload')
            normalized = dict(record)
            normalized['index'] = index
            self.records.append(normalized)
            page_count += math.ceil(byte_count / self.block_bytes)
            self.page_ends.append(page_count)
            record_ids.add(record_id)
        if expected_offset != len(self.data):
            raise ValueError('Raw bundle records do not cover the data payload')
        declared_count = value.get('record_count')
        if declared_count is not None and declared_count != len(self.records):
            raise ValueError('record_count does not match records list')
        declared_bytes = value.get('raw_bytes')
        if declared_bytes is not None and declared_bytes != len(self.data):
            raise ValueError('raw_bytes does not match data payload')

        self.count = page_count
        self.per_outer = self.count
        from input_metadata import metadata_snapshot
        snapshot = metadata_snapshot(value)
        self.dataset_metadata = {
            'source_file': self.path.name,
            'bundle_schema': SCHEMA,
            'bundle_records': len(self.records),
            'bundle_bytes': len(self.data),
            'records': snapshot['records'],
            'bundle_metadata': {
                key: item
                for key, item in snapshot.items()
                if key not in ('data', 'records')
            },
        }

    def __len__(self):
        return self.count

    def _location(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        record_index = bisect.bisect_right(self.page_ends, index)
        prior_pages = self.page_ends[record_index - 1] if record_index else 0
        page_in_record = index - prior_pages
        record = self.records[record_index]
        within = page_in_record * self.block_bytes
        start = record['offset'] + within
        size = min(self.block_bytes, record['bytes'] - within)
        return record_index, record, page_in_record, start, size

    def descriptor(self, index):
        record_index, record, page_in_record, start, size = self._location(index)
        return {
            'index': index,
            'layout': 'raw_bundle',
            'record_index': record_index,
            'record_id': record['id'],
            'record_offset': record['offset'],
            'record_bytes': record['bytes'],
            'page_in_record': page_in_record,
            'byte_start': start,
            'byte_stop': start + size,
            'storage_dtype': self.dtype,
            'page_format': self.page_format,
            'data_bytes': size,
            'scale_offset': size,
            'scale_bytes': 0,
            'raw_bytes': size,
        }

    def __getitem__(self, index):
        _, _, _, start, size = self._location(index)
        return self.data[start:start + size].numpy().tobytes()

    def split_page(self, index, raw):
        descriptor = self.descriptor(index)
        if len(raw) != descriptor['raw_bytes']:
            raise ValueError('Raw bundle page size mismatch')
        return raw, b''
