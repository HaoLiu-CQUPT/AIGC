from r07_common import *

def main():
    lock()
    if (ROOT/'selected_checkpoint_catalog.json').exists():
        for r in json.loads((ROOT/'selected_checkpoint_catalog.json').read_text()):
            assert sha(r['checkpoint'])==r['model_sha256'] and sha(r['scaler'])==r['scaler_sha256']
        return
    catalog=[];dependencies={}
    for name in ['r09','r07','r08']:
        p=Path(CFG[name]);fr=p/'development_freeze.json';freeze=json.loads(fr.read_text());dependencies[str(fr)]=sha(fr)
        for file,h in freeze['files'].items():assert sha(p/file)==h,(name,file)
        for file,h in json.loads((p/'code_lock.json').read_text())['files'].items():assert sha(p/file)==h,(name,file)
    for det in CFG['detectors']:
        oldnew=det in ['fatformer','c2pclip'];dev=Path(CFG['r08'] if oldnew else CFG['r09'] if det in ['dda','npr'] else CFG['r07'])
        for method in ['R05_frozen_old_framework',*CFG['variants']]:
            for seed in CFG['seeds']:
                if method=='R05_frozen_old_framework' and not oldnew:
                    task=SOURCE/'tasks'/det/f'50000_seed{seed}';r=json.loads((task/'result.json').read_text());checkpoint=task/'best.pt';selection='bce';epoch=r['selected_epoch'];mh=r['model_sha256']
                else:
                    variant='r05_legacy_bce' if method=='R05_frozen_old_framework' else method
                    task=dev/'tasks'/det/f'{variant}_seed{seed}';r=json.loads((task/'result.json').read_text());selection='bce' if variant=='r05_legacy_bce' else 'bacc';checkpoint=task/f'best_{selection}.pt';epoch=r['selections'][selection]['epoch'];mh=r['selections'][selection]['model_sha256']
                assert r['status']=='COMPLETE' and sha(checkpoint)==mh and sha(task/'scaler.joblib')==r['scaler_sha256']
                catalog.append(dict(detector=det,method=method,variant='single_j80' if method=='R05_frozen_old_framework' else method,seed=seed,epoch=epoch,checkpoint=str(checkpoint),model_sha256=mh,scaler=str(task/'scaler.joblib'),scaler_sha256=r['scaler_sha256'],training_result=str(task/'result.json'),training_result_sha256=sha(task/'result.json'),legacy_state_dict=(method=='R05_frozen_old_framework' and not oldnew),selection=selection,R05_retrained_new_detector=(oldnew and method=='R05_frozen_old_framework')))
    assert len(catalog)==54
    dump(ROOT/'selected_checkpoint_catalog.json',catalog);dump(ROOT/'model_freeze.json',dict(status='FROZEN',models=len(catalog),catalog_sha256=sha(ROOT/'selected_checkpoint_catalog.json'),development_dependencies=dependencies,GenImage_scores_read=False,test_selection=False))
    print('FROZEN',len(catalog),'models',flush=True)
if __name__=='__main__':main()
