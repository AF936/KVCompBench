"""Policy checks independent of native libraries and GPU allocation."""
import importlib.util
from pathlib import Path
import unittest

def load(name):
    spec=importlib.util.spec_from_file_location('lc_test_'+name,Path(__file__).resolve().parents[1] / 'benchmark'/'compressors/lc_search'/(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
search=load('search');config=load('config')

class SearchTests(unittest.TestCase):
    def test_knee_excludes_dominated_points(self):
        rows=[dict(pipeline=[i],cr=x,throughput_gb_s=y) for i,(x,y) in enumerate([(1,100),(3,80),(4,1),(2,20)])]
        best,front=search.knee(rows)
        self.assertEqual(best['pipeline'],[1]);self.assertEqual(len(front),3)
    def test_units_do_not_change_knee(self):
        rows=[dict(pipeline=[i],cr=x,throughput_gb_s=y) for i,(x,y) in enumerate([(1,100),(3,80),(4,1)])]
        scaled=[dict(r,throughput_gb_s=r['throughput_gb_s']*1048576) for r in rows]
        self.assertEqual(search.knee(rows)[0]['pipeline'],search.knee(scaled)[0]['pipeline'])
    def test_equal_points_prefer_shorter_pipeline(self):
        rows=[dict(pipeline=p,cr=2,throughput_gb_s=10) for p in [[2,3],[1],[]]]
        self.assertEqual(search.knee(rows)[0]['pipeline'],[])
    def test_nonfinite_is_rejected(self):
        with self.assertRaises(ValueError):search.knee([dict(pipeline=[],cr=float('nan'),throughput_gb_s=1)])
    def test_sample_split_is_disjoint_and_complete(self):
        for n in [2,3,10,17,100,1001]:
            indices,view=search.split_pages(list(range(n)),8)
            self.assertFalse(set(indices)&set(view.indices));self.assertEqual(set(indices)|set(view.indices),set(range(n)))
            self.assertTrue(len(view));self.assertLessEqual(len(indices),max(1,n//10))
    def test_single_page_cannot_search(self):
        with self.assertRaises(ValueError):search.split_pages([b'x'],8)
    def test_descriptor_follows_original_page(self):
        class Pages:
            def __len__(self):return 20
            def __getitem__(self,i):return bytes([i])
            def descriptor(self,i):return {'source':i,'data_bytes':i+1}
        indices,view=search.split_pages(Pages(),8)
        self.assertEqual(view.descriptor(0)['source'],view[0][0])
        self.assertEqual(view.descriptor(-1)['source'],view[-1][0])
    def test_budget_and_seed(self):
        a,total=search.candidates(config.DEFAULTS,config.COMPONENTS,config.TRANSFORMS,config.TERMINALS)
        b,_=search.candidates(config.DEFAULTS,config.COMPONENTS,config.TRANSFORMS,config.TERMINALS)
        self.assertEqual(a,b);self.assertEqual(len(a),64);self.assertEqual(len(set(a)),64);self.assertGreater(total,len(a))
    def test_stage_limit(self):
        c=dict(config.DEFAULTS,max_stages=1)
        values,_=search.candidates(c,config.COMPONENTS,config.TRANSFORMS,config.TERMINALS)
        self.assertTrue(all(len(x)<=1 for x in values))
    def test_settings_limits(self):
        for key,value in [('max_candidates',0),('max_stages',8),('repeats',1),('calibration_pages',0)]:
            with self.assertRaises(ValueError):config.validate({key:value})

if __name__=='__main__':unittest.main()
