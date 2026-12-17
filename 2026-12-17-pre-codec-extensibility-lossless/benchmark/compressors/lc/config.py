"""Pinned component grammar and bounded, reproducible LC search defaults."""
REVISION = '714da88410190662a003204d495e6443886ff748'
CHUNK_BYTES = 16384
COMPONENTS = ('BIT_1', 'BIT_2', 'BIT_4', 'TUPL2_1', 'TUPL4_1', 'DIFF_2', 'DIFF_4', 'RLE_1', 'RRE_1', 'CLOG_1')
TRANSFORMS = COMPONENTS[:7]
TERMINALS = COMPONENTS[7:]
