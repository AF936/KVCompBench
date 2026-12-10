"""Bounded-memory, byte-exact pages for arbitrary dense tensor collections."""
import bisect
import math
from importlib import import_module


def tensor_bytes(tensor, start, stop):
    """Logical C-order bytes without materializing a whole noncontiguous cache."""
    import torch
    if tensor.is_contiguous():
        part = tensor.reshape(-1)[start:stop]
    else:
        linear = torch.arange(start, stop, dtype=torch.int64)
        coordinates = []
        for size in reversed(tensor.shape):
            coordinates.append(linear % size)
            linear = linear // size
        part = tensor[tuple(reversed(coordinates))]
    return part.resolve_conj().resolve_neg().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


class TensorTreePages:
    def __init__(self, path, config, value=None):
        module = import_module('.input_formats', __package__) if __package__ else import_module('input_formats')
        load_input, tensor_leaves = module.load_input, module.tensor_leaves
        select_payload, representation_metadata = module.select_payload, module.representation_metadata
        metadata_snapshot = (import_module('.input_metadata', __package__) if __package__ else import_module('input_metadata')).metadata_snapshot
        value = load_input(path, config) if value is None else value
        payload, selected = (value, '/') if config.get('layout') == 'tensor_tree' else select_payload(value, config)
        self.entries = list(tensor_leaves(payload))
        if len({name for name, _ in self.entries}) != len(self.entries):
            raise ValueError('Tensor paths collide; use distinct dictionary keys')
        if not self.entries:
            raise ValueError('Input contains no dense tensors')
        self.block_bytes = int(config['block_bytes'])
        if self.block_bytes < 1:
            raise ValueError('block_bytes must be positive')
        self.ends = []
        self.records = []
        total = 0
        for name, tensor in self.entries:
            unit = tensor.element_size()
            if self.block_bytes < unit:
                raise ValueError('block_bytes is smaller than an input element')
            elements = max(1, self.block_bytes // unit)
            total += math.ceil(tensor.numel() / elements)
            self.ends.append(total)
            self.records.append(dict(path=name, dtype=str(tensor.dtype), shape=list(tensor.shape),
                                     bytes=tensor.numel()*unit, elements_per_page=elements))
        if not total:
            raise ValueError('Input has no nonempty tensor payload')
        self.metadata = value if isinstance(value, dict) else {}
        self.dataset_metadata = metadata_snapshot(self.metadata)
        self.dataset_metadata.update(input_adapter='tensor-tree-v1', selected_payload=selected,
                                     tensor_records=self.records, storage_dtype='tensor_tree',
                                     tensor_representations=representation_metadata(payload),
                                     original_dtypes=sorted({r['dtype'] for r in self.records}),
                                     page_format='tensor-tree-bytes-v1',
                                     raw_bytes=sum(r['bytes'] for r in self.records))
        self.dtype = 'tensor_tree'
        self.route_dtype = 'bf16'  # Discovery only; raw_only restricts to byte codecs.
        self.raw_only = True
        self.layout = 'tensor_tree'
        self.page_format = 'tensor-tree-bytes-v1'
        self.quantization_origin = 'input_tensor_collection'
        self.tensor = self.entries[0][1]
        self.shape = list(self.tensor.shape)
        self.element_bytes = self.tensor.element_size()
        self.per_outer = total
        self.count = total

    def __len__(self):
        return self.count

    def _location(self, index):
        if not 0 <= index < self.count:
            raise IndexError(index)
        number = bisect.bisect_right(self.ends, index)
        prior = self.ends[number-1] if number else 0
        tensor = self.entries[number][1]
        start = (index-prior)*self.records[number]['elements_per_page']
        return number, tensor, start, min(tensor.numel(), start+self.records[number]['elements_per_page'])

    def descriptor(self, index):
        number, tensor, start, stop = self._location(index)
        size = (stop-start)*tensor.element_size()
        return dict(index=index, layout=self.layout, record_index=number,
                    tensor_path=self.entries[number][0], original_dtype=str(tensor.dtype),
                    original_shape=list(tensor.shape), element_start=start, element_stop=stop,
                    storage_dtype=self.dtype, page_format=self.page_format, raw_bytes=size,
                    data_bytes=size, scale_offset=size, scale_bytes=0)

    def __getitem__(self, index):
        _, tensor, start, stop = self._location(index)
        return tensor_bytes(tensor, start, stop)

    def split_page(self, index, raw):
        if len(raw) != self.descriptor(index)['raw_bytes']:
            raise ValueError('Decoded tensor page size mismatch')
        return raw, b''
