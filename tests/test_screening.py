"""Boundary, early-exit, and independent-reference checks with synthetic inputs only."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from cascade.choose_all_target import (
    DecisionConfig, RasterWindow, StageStatus, CascadeDecisionEngine, ArrayDataSource,
    evaluate_slope, evaluate_soil, evaluate_vegetation, _plane_dem, _vegetation_image,
)
from cascade.experiment import run, metrics, build_maps
from cascade.reference import slope_map
from cascade.terrain import height

ROOT=Path(__file__).resolve().parents[1]


class ScreeningTests(unittest.TestCase):
    def setUp(self):self.config=DecisionConfig()

    def test_slope_strict_cutoff(self):
        self.assertTrue(evaluate_slope(_plane_dem(21,10,9),self.config).passed)
        self.assertFalse(evaluate_slope(_plane_dem(21,10,11),self.config).passed)

    def test_vegetation_strict_cutoff(self):
        self.assertTrue(evaluate_vegetation(_vegetation_image(.59),self.config).passed)
        self.assertFalse(evaluate_vegetation(_vegetation_image(.60),self.config).passed)
        self.assertFalse(evaluate_vegetation(_vegetation_image(.61),self.config).passed)

    def test_strict_soil_majority(self):
        for count,expected in [(24,False),(25,True)]:
            cells=np.full(49,1001);cells[:count]=101
            result=evaluate_soil(RasterWindow(cells.reshape(7,7),30,30),self.config)
            self.assertEqual(result.passed,expected)

    def test_early_exit_avoids_image_read(self):
        source=ArrayDataSource(_plane_dem(21,10,15),RasterWindow(np.full((7,7),101),30,30))
        result=CascadeDecisionEngine(source,self.config).decide(0,0,'missing-image.jpg')
        self.assertFalse(result.is_target_area)
        self.assertEqual([s.status for s in result.stages],[StageStatus.FAIL,StageStatus.SKIPPED,StageStatus.SKIPPED])

    def test_invalid_dem_fails_closed(self):
        result=evaluate_slope(RasterWindow(np.full((21,21),np.nan),10,10),self.config)
        self.assertFalse(result.passed)

    def test_analytic_reference_against_numeric_derivative(self):
        spec=json.loads((ROOT/'configs/cascade_400.json').read_text())
        for region in spec['regions'].values():
            x,y=np.array([0.,35.,-80.]),np.array([10.,-20.,60.])
            h=1e-3
            zx=(height(region,x+h,y)-height(region,x-h,y))/(2*h)
            zy=(height(region,x,y+h)-height(region,x,y-h))/(2*h)
            expected=np.degrees(np.arctan(np.hypot(zx,zy)))
            np.testing.assert_allclose(slope_map(region,x,y),expected,rtol=1e-8,atol=1e-8)

    def test_reference_does_not_import_screening(self):
        import ast
        tree=ast.parse((ROOT/'cascade/reference.py').read_text())
        names=[n.module for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)]
        self.assertFalse(any(n and ('choose_all_target' in n or 'experiment' in n) for n in names))

    def test_full_and_early_exit_pipeline(self):
        spec=json.loads((ROOT/'configs/cascade_400.json').read_text())
        spec['expected_candidates']=2
        for region in spec['regions'].values():
            region.update(image_count=1,image_width=32,image_height=32)
        with tempfile.TemporaryDirectory() as temp:
            temp=Path(temp);(temp/'config.json').write_text(json.dumps(spec))
            Image.fromarray(_vegetation_image(.20,32,32)).save(temp/'a.png')
            Image.fromarray(_vegetation_image(.90,32,32)).save(temp/'b.png')
            (temp/'manifest.csv').write_text('sample_id,region,filename,x_m,y_m,vegetation_cover_gt\nA_1,A,a.png,0,0,0.2\nB_1,B,b.png,0,0,0.9\n')
            result=run(temp/'config.json',temp/'manifest.csv',temp,temp/'output')
            self.assertTrue(result['all_decisions_equal'])
            self.assertEqual(result['pooled']['n'],2)
            self.assertEqual(result['stage_calls']['slope'],2)

    def test_confusion_metrics(self):
        rows=[dict(S=True,T=True,V=True,reference_positive=True),
              dict(S=True,T=True,V=True,reference_positive=False),
              dict(S=False,T=True,V=True,reference_positive=False)]
        result=metrics(rows)
        self.assertEqual((result['tp'],result['fp'],result['tn'],result['fn']),(1,1,1,0))
        self.assertEqual(result['precision'],.5)


if __name__=='__main__':unittest.main()
