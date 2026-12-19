from r07_common import *
import numpy as np

def main():
    lock();dev=Path(CFG['development']);old=Path(CFG['old_framework'])
    if (ROOT/'sample_lock.json').exists():
        assert sha(ROOT/'data_manifest.jsonl')==json.loads((ROOT/'sample_lock.json').read_text())['manifest_sha256'];return
    freeze=json.loads((dev/'development_freeze.json').read_text());assert freeze['primary_variant']==CFG['primary_variant'] and not freeze['external_read']
    assert json.loads((dev/'development_completion.json').read_text())['status']=='DEVELOPMENT_COMPLETE_EXTERNAL_NOT_RUN'
    dependencies={str(dev/'development_freeze.json'):sha(dev/'development_freeze.json')}
    for name,digest in json.loads((dev/'code_lock.json').read_text())['files'].items():assert sha(dev/name)==digest,name
    for name in ['r07_model.py','r07_legacy.py','r07_metrics.py']:assert sha(ROOT/'scripts'/name)==sha(dev/'scripts'/name),('model implementation drift',name)
    for name,digest in freeze['files'].items():assert sha(dev/name)==digest,name
    catalog=[]
    for det in CFG['detectors']:
        for variant in CFG['variants']:
            for seed in CFG['seeds']:
                task=dev/'tasks'/det/f'{variant}_seed{seed}';result=json.loads((task/'result.json').read_text());assert result['status']=='COMPLETE';sel=result['selections']['bacc']
                assert sha(task/'best_bacc.pt')==sel['model_sha256'];assert sha(task/'scaler.joblib')==result['scaler_sha256']
                catalog.append(dict(detector=det,variant=variant,seed=seed,epoch=sel['epoch'],checkpoint=str(task/'best_bacc.pt'),model_sha256=sel['model_sha256'],scaler=str(task/'scaler.joblib'),scaler_sha256=result['scaler_sha256'],training_result=str(task/'result.json'),training_result_sha256=sha(task/'result.json')))
    rr=rows(SOURCE/'data_manifest.jsonl');valid=np.ones(len(rr),bool)
    for det in ['dda','npr','univfd','rine4']:valid&=np.load(SOURCE/'features'/det/'main_valid.npy')
    assert len(rr)==152598 and valid.sum()==152581
    selected=[dict(r,source_index=i) for i,r in enumerate(rr) if valid[i]]
    (ROOT/'historical_exclusions.jsonl').write_text(''.join(json.dumps(dict(r,reason='A01_historical_common_invalid'))+'\n' for r,v in zip(rr,valid) if not v))
    for i,r in enumerate(selected):r['index']=i
    (ROOT/'data_manifest.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected),encoding='utf-8')
    for det in CFG['detectors']:
        p=SOURCE/'features'/det;meta=json.loads((p/'summary.json').read_text())
        for name,key in [('features.npy','feature_array_sha256'),('raw_logits.npy','raw_array_sha256'),('contract.json','contract_sha256')]:assert sha(p/name)==meta[key],(det,name);dependencies[str(p/name)]=meta[key]
        a=json.loads((p/'contract.json').read_text());b=json.loads((dev/'features'/det/'contract.json').read_text());assert a['transform']==b['transform'] and a['checkpoint_sha256']==b['checkpoint_sha256']
        previous=old/'external'/det;meta=json.loads((previous/'summary.json').read_text());assert sha(previous/'selected_model_scores.npy')==meta['scores_sha256'];dependencies[str(previous/'selected_model_scores.npy')]=meta['scores_sha256'];dependencies[str(previous/'conditions.json')]=sha(previous/'conditions.json')
    dump(ROOT/'selected_checkpoint_catalog.json',catalog)
    dump(ROOT/'sample_lock.json',dict(status='LOCKED',rows=len(selected),source_total=len(rr),historical_excluded=int((~valid).sum()),manifest_sha256=sha(ROOT/'data_manifest.jsonl'),source_manifest_sha256=sha(SOURCE/'data_manifest.jsonl'),models=len(catalog),development_frozen=True,model_refit=False,calibration_used=False,dependencies=dependencies,checkpoint_catalog_sha256=sha(ROOT/'selected_checkpoint_catalog.json')))
    print('PREPARED',len(selected),'images',len(catalog),'frozen models',flush=True)
if __name__=='__main__':main()
