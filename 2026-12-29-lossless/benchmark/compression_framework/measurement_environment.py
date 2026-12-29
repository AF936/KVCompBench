"""Runtime provenance captured on the machine that performs measurements."""
import os
import platform
import subprocess
import sys


def snapshot(using_gpu=False):
    import numpy
    import torch
    cpu = platform.processor()
    if sys.platform.startswith('linux'):
        try:
            cpu = subprocess.check_output(['lscpu', '-J'], text=True, timeout=10)
            import json
            cpu = next((r['data'] for r in json.loads(cpu)['lscpu']
                        if r['field'] == 'Model name:'), platform.processor())
        except (OSError, ValueError, subprocess.SubprocessError):
            cpu = platform.processor()
    result = dict(python=sys.version, torch=str(torch.__version__), numpy=numpy.__version__,
                  cuda=torch.version.cuda, device='CPU', system=platform.platform(),
                  architecture=platform.machine(), cpu=cpu, logical_cpus=os.cpu_count(),
                  torch_threads=torch.get_num_threads())
    if hasattr(os, 'sched_getaffinity'):
        result['cpu_affinity'] = sorted(os.sched_getaffinity(0))
    if using_gpu:
        properties = torch.cuda.get_device_properties(0)
        result.update(device=properties.name, gpu=properties.name,
                      capability=list(torch.cuda.get_device_capability(0)),
                      vram_bytes=properties.total_memory,
                      cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES', ''))
        try:
            result['driver_version'] = subprocess.check_output(
                ['nvidia-smi', '--query-gpu=uuid,name,driver_version', '--format=csv,noheader'],
                text=True, timeout=10).strip().splitlines()
        except (OSError, subprocess.SubprocessError):
            result['driver_version'] = None
    return result
