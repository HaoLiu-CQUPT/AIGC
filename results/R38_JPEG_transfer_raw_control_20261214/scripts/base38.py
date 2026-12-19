from pathlib import Path
import sys,os,time,json,hashlib
OUT=Path(__file__).resolve().parents[1]
UP=OUT.with_name('R37_R29_per_detector_d_20261214')
sys.path.insert(0,str(UP/'scripts'))
from r07_common import CFG,dump,metadata,sha,verified,utc
from external_sources import comparison_inputs,adaptive_reference,frozen,r31_inputs,ALIGNED,NATIVE,OLD,DISPLAY,external_lock
from shared import Forwarder,original_logits,DA,dataset_inputs
from data import configure_torch
import numpy as np
external_lock()
Q=[0,95,90,80,60,40]
DS=['aiginow','chameleon']
SEEDS=CFG['seeds']
def check(stage):
    for name,digest in metadata(OUT/(stage+'_lock.json'))['files'].items():verified(OUT/name,digest)
def digest(x):
    return hashlib.sha256(('R38-20261214|'+str(x)).encode()).hexdigest()
def ref(ds,d,ids):
    r,i,values,rec,folder,x=comparison_inputs(ds,d)
    pos=np.searchsorted(i,ids)
    assert np.array_equal(i[pos],ids)
    y=np.array([r[k]['label'] for k in ids])
    values={key:v[pos] for key,v in values.items() if key[0] in (NATIVE,ALIGNED,OLD)}
    prior=adaptive_reference(ds,d,ids,y,rec['manifest_sha256'])
    values.update({('R29',seed):v for (_,seed),v in prior.items()})
    return r,folder,x,{f'{m}_{s}':v for (m,s),v in values.items()}
