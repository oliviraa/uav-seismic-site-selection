import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
try:
    from pycocotools import mask
except ImportError:
    mask=None
from evaluate_instances import match

@unittest.skipIf(mask is None,'pycocotools is required for mask matching')
class InstanceTests(unittest.TestCase):
    def rle(self):
        x=np.zeros((16,16),dtype=np.uint8);x[2:10,2:10]=1
        return mask.encode(np.asfortranarray(x))

    def test_duplicate_predictions_match_one_label(self):
        r=self.rle()
        self.assertEqual(match([dict(score=.9,segmentation=r),dict(score=.8,segmentation=r)],[r]),(1,1,0))

    def test_no_prediction_is_false_negative(self):
        self.assertEqual(match([],[self.rle()]),(0,0,1))

    def test_prediction_on_empty_reference_is_false_positive(self):
        self.assertEqual(match([dict(score=.9,segmentation=self.rle())],[]),(0,1,0))

if __name__=='__main__':unittest.main()
