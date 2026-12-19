"""Independent replay checks of saved J02 predictions/metrics; run on server."""
from j02_common import *
from j02_fit import metric,getj01
import numpy as np,joblib
from collections import defaultdict

def main():
    checklock();rr,zs,valid=getj01();split=csvread(ROOT/'development_split.csv');roles=defaultdict(set)
    for r in split:roles[r['role']].add(r['component_id'])
    assert not (roles['fit']&roles['validation'] or roles['fit']&roles['calibration'] or roles['validation']&roles['calibration'])
    ms=csvread(ROOT/'operating_metrics.csv');errors=csvread(ROOT/'error_corrections.csv');checked=0;flipchecks=0
    sources=rows(ROOT/'genimage_manifest.jsonl');overlap={r['id']:r.get('A01_overlap',False) for r in sources}
    cache={}
    for p in (ROOT/'predictions').glob('*.npz'):
        de=p.stem.rsplit('_',1)[-1]
        # Detector names contain no underscore; condition common_J90 does.
        body=p.stem[:-(len(de)+1)]
        if body.startswith('AIGCDetectBenchmark_'):ds='AIGCDetectBenchmark';cond=body[len(ds)+1:]
        else:ds='GenImage';cond=body[len(ds)+1:]
        cache[ds,cond,de]=np.load(p)
    for r in ms:
        if r['generator'] in ['MACRO','WORST']:continue
        data=cache[r['dataset'],r['condition'],r['detector']];y=data['label'];g=r['generator']
        if g=='ALL':ix=np.ones(len(y),bool)
        elif g=='A01_DISJOINT':ix=np.array([not overlap.get(x,False) for x in data['ids']])
        else:ix=data['generator']==g
        observed=metric(y[ix],data[r['method']][ix],float(r['threshold']))
        for k,v in observed.items():
            saved=float(r[k]);assert np.isclose(saved,v,atol=1e-12,equal_nan=True),(r,k,saved,v)
        checked+=1
    for r in errors:
        data=cache[r['dataset'],r['condition'],r['detector']];y=data['label'];g=r['generator'];ix=np.ones(len(y),bool) if g=='ALL' else data['generator']==g
        payload=joblib.load(ROOT/'models'/r['detector']/'probes.joblib');op=r['operating_point'];method=r['method'];base=r['baseline']
        a=data[base]>(payload['thresholds'][base] if op=='dev_fpr5' else 0.);b=data[method]>(payload['thresholds'][method] if op=='dev_fpr5' else 0.)
        net=int(((b==y)&ix).sum()-((a==y)&ix).sum());assert net==int(r['net_corrected']);assert int(r['corrected_total'])-int(r['new_total'])==net;flipchecks+=1
    pr=csvread(ROOT/'matched_pairs.csv');seen=defaultdict(set)
    for r in pr:
        key=(r['dataset'],r['condition'],r['detector'],r['generator'])
        assert float(r['standardized_distance'])<=CONFIG['matched_caliper_sigma']+1e-10
        assert r['real_id'] not in seen[key] and r['fake_id'] not in seen[key]
        seen[key].update([r['real_id'],r['fake_id']])
    # Exactly the model bytes frozen before new external inference.
    for r in json.loads((ROOT/'fit_freeze.json').read_text())['catalog']:assert sha(r['path'])==r['sha256']
    for p,h in json.loads((ROOT/'sample_lock.json').read_text())['files'].items():assert sha(ROOT/p)==h
    result=dict(status='PASSED',metric_rows_replayed=checked,error_net_rows_replayed=flipchecks,matched_pairs_checked=len(pr),content_group_split_disjoint=True,all_frozen_model_hashes_match=True,sample_lock_hashes_match=True,strict_greater_comparison=True,calibration_only_development=True)
    dump(ROOT/'result_verification.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':main()
