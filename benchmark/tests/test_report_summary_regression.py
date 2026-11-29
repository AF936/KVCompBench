from pathlib import Path
import sys,csv,json,copy,math
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from report_summary import annotate_and_aggregate

def row(dataset,raw,rate):
 return dict(dataset=dataset,codec='gzip',execution_path='CPU-CPU',storage_dtype='bf16',timing_version='v4',raw_bytes=raw,compressed_bytes=raw/2,blocks=1,verified_blocks=1,encode_mib_s=rate,decode_mib_s=rate*2,encode_page_mib_s=rate/2,decode_page_mib_s=rate)
inventory=[dict(dataset='a.pt',source='s.pt'),dict(dataset='b.pt',source='s.pt')]
parts=[row('a',1048576,1),row('b',3*1048576,6)]
summary=annotate_and_aggregate(parts,inventory);assert len(summary)==1
assert summary[0]['coverage_complete'];assert math.isclose(summary[0]['encode_mib_s'],8/3)
assert summary[0]['encode_time_us']==1500000 and summary[0]['compression_ratio']==2
assert parts[0]['encode_time_us']==1000000
partial=annotate_and_aggregate([row('a',1048576,1)],inventory)[0]
assert not partial['coverage_complete'] and partial['encode_mib_s'] is None and partial['missing_components']==['b']
try:annotate_and_aggregate([row('a',1,1),row('a',1,1)],inventory)
except ValueError:pass
else:raise AssertionError('Duplicate not rejected')
sampled=row('a',512,10);sampled['validation_only']='true'
assert not annotate_and_aggregate([sampled],[inventory[0]])[0]['coverage_complete']
print('PASS weighted rates, cumulative time, missing components, duplicate rejection and validation-only exclusion')
