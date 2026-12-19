from r07_common import *
from independent_review import calculate
from r07_metrics import metrics
import numpy as np

def main():
    lock()
    for y,s in [(np.array([],int),np.array([],float)),(np.array([0,0]),np.array([0.,1.])),(np.array([1,1]),np.array([0.,1.])),(np.array([0,0,1,1]),np.array([0.,1e-8,0.,1e-8]))]:
        a,b=metrics(y,s),calculate(y,s)
        for key in a:assert np.isclose(a[key],b[key],atol=1e-14,rtol=1e-14,equal_nan=True),(key,a,b)
    m=metrics(np.array([0,0,1,1]),np.array([0.,1e-8,0.,1e-8]));assert (m['TN'],m['FP'],m['FN'],m['TP'])==(1,1,1,1)
    assert CFG['variants']==['single_j80','tcn12_bce'] and len(CFG['detectors'])==6 and len(CFG['qualities'])==12 and not CFG['calibration_used']
    dump(ROOT/'statistics_preflight.json',dict(status='PASSED',empty_and_one_class_cells=True,independent_counts_match=True,strict_score_zero_boundary=True))
if __name__=='__main__':main()
