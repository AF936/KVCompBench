import importlib.util,unittest,tempfile,json,csv
from pathlib import Path
from unittest.mock import patch
spec=importlib.util.spec_from_file_location('scheduler',Path(__file__).resolve().parents[1] / 'benchmark'/'compression_framework'/'codec_scheduler.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class PolicyTests(unittest.TestCase):
 def test_cpu_partition(self):
  self.assertEqual(m.cpu_slots({3,7,8,9},2,2),[[3,7],[8,9]])
  for w,c in [(0,1),(3,2),(1,0)]:
   with self.assertRaises(ValueError):m.cpu_slots({1,2},w,c)
 def test_gpu_restrictions(self):
  cards=[dict(index='0',uuid='GPU-a',util=0,memory=0),dict(index='1',uuid='GPU-b',util=80,memory=900)]
  self.assertEqual(m.gpu_slots('auto',cards),['GPU-a'])
  with self.assertRaises(RuntimeError):m.gpu_slots('auto',cards,'1')
  with self.assertRaises(ValueError):m.gpu_slots('visible',cards)
  with self.assertRaises(ValueError):m.gpu_slots('0',cards,'1')
  with self.assertRaises(RuntimeError):m.gpu_slots('ids:1',cards)
  with self.assertRaises(ValueError):m.gpu_slots('0,0',cards)
 def test_worker_affinity(self):
  context=dict(cpu_affinity=[2,3],policy='codec-process-v1')
  with patch.dict(m.os.environ,{'KVBENCH_SCHEDULER_CONTEXT':json.dumps(context)}),patch.object(m.os,'sched_setaffinity',create=True) as call:
   self.assertEqual(m.worker_context(),context);call.assert_called_once_with(0,[2,3])
 def test_duplicate_merge_rejected(self):
  with tempfile.TemporaryDirectory() as tmp:
   out=Path(tmp);folders=[out/'a',out/'b']
   for folder in folders:
    folder.mkdir();(folder/'result.csv').write_text('dataset,codec,execution_path,blocks,verified_blocks\nx,gzip,CPU-CPU,1,1\n')
   with self.assertRaises(ValueError):m.merge_results(out,out,folders,None)

class GPUCountTests(unittest.TestCase):
 def test_count_and_explicit_indices(self):
  cards=[dict(index=str(i),uuid='GPU-'+str(i),util=0,memory=0) for i in range(3)]
  self.assertEqual(m.gpu_slots('2',cards),['GPU-0','GPU-1'])
  self.assertEqual(m.gpu_slots('8',cards),['GPU-0','GPU-1','GPU-2'])
  self.assertEqual(m.gpu_slots('2',cards,'2'),['GPU-2'])
  self.assertEqual(m.gpu_slots('ids:2',cards),['GPU-2'])
  self.assertEqual(m.gpu_slots('ids:0,2',cards),['GPU-0','GPU-2'])
  with self.assertRaises(ValueError):m.gpu_slots('0',cards)
  cards[0]['util']=90
  self.assertEqual(m.gpu_slots('1',cards),['GPU-1'])
  with self.assertRaises(RuntimeError):m.gpu_slots('2',cards,'0')

class PhaseOrderTests(unittest.TestCase):
 def test_order_and_validation(self):
  self.assertEqual(m.phase_sequence('gpu-first'),(True,False))
  self.assertEqual(m.phase_sequence('cpu-first'),(False,True))
  self.assertEqual(m.phase_sequence('simultaneous'),(None,))
  for value in ['auto','GPU','cpu_then_gpu','']:
   with self.assertRaises(ValueError):m.phase_sequence(value)

class SimultaneousAffinityTests(unittest.TestCase):
 def test_disjoint_pools(self):
  cpu,gpu=m.resource_affinity(set(range(8)),3,2,1,True)
  self.assertEqual(gpu,[[0,1]])
  self.assertEqual(cpu,[[2,3],[4,5],[6,7]])
  self.assertFalse(set(sum(cpu,[])) & set(sum(gpu,[])))
 def test_budget_and_sequential_compatibility(self):
  with self.assertRaises(ValueError):m.resource_affinity(set(range(6)),3,2,1,True)
  cpu,gpu=m.resource_affinity(set(range(6)),3,2,1,False)
  self.assertEqual(cpu,[[0,1],[2,3],[4,5]])
  self.assertEqual(gpu,[[0,1]])

if __name__ == '__main__':
 unittest.main()
