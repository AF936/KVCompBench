"""Capture input-owned metadata without copying tensor payloads."""
import math


def metadata_snapshot(value):
    """Retain JSON metadata; tensors contribute only actual dtype and shape."""
    import torch

    def convert(item):
        if isinstance(item, torch.Tensor):
            return {'tensor_metadata': True, 'dtype': str(item.dtype), 'shape': list(item.shape)}
        if item is None or isinstance(item, (str, bool, int)):
            return item
        if isinstance(item, float):
            return item if math.isfinite(item) else str(item)
        if isinstance(item, dict):
            return {str(k): convert(v) for k, v in item.items()}
        if isinstance(item, (list, tuple)):
            return [convert(v) for v in item]
        if isinstance(item, (torch.dtype, torch.device)):
            return str(item)
        return {'metadata_type': type(item).__name__}

    if not isinstance(value, dict):
        return {}
    return {str(k): convert(v) for k, v in value.items()
            if k not in ('data', 'kv_cache', 'kv_scales', 'scale')}
