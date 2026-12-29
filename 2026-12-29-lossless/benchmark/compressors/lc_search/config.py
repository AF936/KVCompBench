"""Pinned component grammar and bounded, reproducible LC search defaults."""
REVISION = '714da88410190662a003204d495e6443886ff748'
CHUNK_BYTES = 16384
COMPONENTS = ('BIT_1', 'BIT_2', 'BIT_4', 'TUPL2_1', 'TUPL4_1', 'DIFF_2', 'DIFF_4', 'RLE_1', 'RRE_1', 'CLOG_1')
TRANSFORMS = COMPONENTS[:7]
TERMINALS = COMPONENTS[7:]
DEFAULTS = dict(max_stages=3, max_candidates=64, repeats=5, calibration_pages=8,
                sample_bytes=65536, seed=20261201, objective='pareto-knee',
                throughput='harmonic-encode-decode', knee_scale='linear')

def validate(options):
    value = dict(DEFAULTS, **{k: options[k] for k in DEFAULTS if k in options})
    limits = dict(max_stages=(1,4), max_candidates=(4,512), repeats=(3,21),
                  calibration_pages=(1,64), sample_bytes=(1024,1048576), seed=(0,2**32-1))
    for key,(low,high) in limits.items():
        if type(value[key]) is not int or not low <= value[key] <= high:
            raise ValueError(f'lc_search.{key} must be an integer in {low}..{high}')
    for key in ('objective','throughput','knee_scale'):
        if value[key] != DEFAULTS[key]:raise ValueError('Unsupported LC search '+key)
    return value
