"""Read each frozen outer model and its own scaler; never fit on external test."""
from common import *
import numpy as np
import torch,joblib
from scipy.special import expit
from a01_models import ResponseModel

def descriptors(det):
    native=json.loads((ROOT/'features'/det/'contract.json').read_text())
    rows=[r for r in csvread(ROOT/'model_catalog.csv') if r['detector']==det]
    for r in rows:
        r['threshold']=float(r['threshold']);r['seed']=int(r['seed']);r['outer_fold']=int(r['outer_fold'])
        r['prediction_condition']=det+'__'+r['method']+'__seed'+str(r['seed'])+'__outer'+str(r['outer_fold'])
    for r in csvread(ROOT/'prior_b0_threshold_catalog.csv'):
        if r['detector']!=det:continue
        rows.append({'detector':det,'method':'B0_raw_aligned','seed':0,'outer_fold':int(r['outer_fold']),
             'threshold':float(r['threshold']),'threshold_source':r['source'],'threshold_source_sha256':r['source_sha256'],
             'prediction_condition':det+'__B0_raw_aligned__threshold_outer'+r['outer_fold'],
             'score_definition':'one native aligned ranking with five frozen DEV threshold views','model':native['checkpoint'],
             'scaler':'none','model_sha256':native['checkpoint_sha256'],'scaler_sha256':'not_applicable','role':'fixed_original_head',
             'native_full_state_contract_sha256':sha(ROOT/'features'/det/'contract.json')})
    rows.append({'detector':det,'method':'B0_raw_full','seed':0,'outer_fold':-1,'threshold':0.,
         'prediction_condition':det+'__B0_raw_full__default_threshold','score_definition':'native full-source original raw; default original head threshold 0',
         'threshold_source':'original_model_default','threshold_source_sha256':'not_applicable',
         'model':native['checkpoint'],'scaler':'none','model_sha256':native['checkpoint_sha256'],'scaler_sha256':'not_applicable','role':'fixed_original_head',
         'native_full_state_contract_sha256':sha(ROOT/'features'/det/'contract.json')})
    assert len(rows)==86
    return rows

def main():
    det=sys.argv[1];torch.set_num_threads(1);started=time.time()
    lock=json.loads((ROOT/'preperformance_lock.json').read_text());assert lock['test_performance_computed']==False
    for name,expected in lock['code_sha256'].items():assert sha(ROOT/name)==expected
    feature=ROOT/'features'/det;summary=json.loads((feature/'summary.json').read_text())
    assert summary['status']=='COMPLETE'
    h=np.load(feature/'features.npy',mmap_mode='r');raw=np.load(feature/'raw_logits.npy',mmap_mode='r')
    valid=np.load(feature/'main_valid.npy');data=records();models=descriptors(det)
    folder=ROOT/'predictions'/det;folder.mkdir(parents=True,exist_ok=True)
    dump(folder/'conditions.json',models)
    loaded=[]
    for r in models:
        method=r['method']
        if method.startswith('B0'):loaded.append(None);continue
        assert sha(r['model'])==r['model_sha256'] and sha(r['scaler'])==r['scaler_sha256']
        if method=='Hx_LR':loaded.append(joblib.load(r['model']))
        else:
            net=ResponseModel(DETECTORS[det],method)
            checkpoint=torch.load(r['model'],map_location='cpu');net.load_state_dict(checkpoint['state_dict'],strict=True);net.eval()
            for p in net.parameters():p.requires_grad_(False)
            loaded.append((net,joblib.load(r['scaler'])))
    n=len(data);scores=np.lib.format.open_memmap(folder/'scores.npy',mode='w+',dtype='float64',shape=(n,len(models)))
    scores[:]=np.nan;thresholds=np.array([r['threshold'] for r in models])
    case_ids=set(json.loads((ROOT/'case_pool.json').read_text())['ids'])
    cases={}
    for offset in range(0,n,SHARD):
        end=min(offset+SHARD,n);H=np.asarray(h[offset:end,:3,:]);okay=valid[offset:end]
        for j,(r,model) in enumerate(zip(models,loaded)):
            kind=r['method']
            if kind.startswith('B0'):scores[offset:end,j]=raw[offset:end,0 if kind=='B0_raw_aligned' else 3];continue
            if not okay.any():continue
            if kind=='Hx_LR':value=model.decision_function(H[okay,0])
            else:
                net,scaler=model;selected=H[okay][:,SLOTS[kind],:]
                transformed=scaler.transform(selected.reshape(-1,DETECTORS[det])).reshape(selected.shape).astype(np.float32)
                with torch.inference_mode():output,response=net(torch.from_numpy(transformed))
                value=output.numpy().astype(float)
                if kind=='S_R' and r['seed']==20261014 and r['outer_fold']==0:
                    indices=np.flatnonzero(okay)+offset
                    for k,i in enumerate(indices):
                        if data[i]['id'] in case_ids:cases[data[i]['id']]={'r':response[k].numpy(),'score':float(value[k]),'condition':r['prediction_condition']}
            assert np.isfinite(value).all()
            scores[offset:end,j][okay]=value
        values=np.array(scores[offset:end]);probability=expit(values);pred=(values>thresholds).astype(np.int8);pred[~np.isfinite(values)]=-1
        np.savez_compressed(folder/('shard_%05d.npz'%(offset//SHARD)),
             id=np.array([r['id'] for r in data[offset:end]]),index=np.arange(offset,end),
             component_id=np.array([r['component_id'] for r in data[offset:end]]),label=np.array([r['label'] for r in data[offset:end]],dtype=np.int8),
             generator=np.array([r['generator'] for r in data[offset:end]]),condition=np.array([r['prediction_condition'] for r in models]),
             score=values,probability=probability,threshold=thresholds,prediction=pred,main_valid=okay,
             feature_index=(np.arange(offset,end)[:,None]*4+np.arange(4)[None,:]),
             conditions_sha256=np.array(sha(folder/'conditions.json')),feature_contract_sha256=np.array(sha(feature/'contract.json')))
        scores.flush()
        if offset%(SHARD*10)==0:print('SCORED',det,end,n,flush=True)
    np.savez_compressed(folder/'case_responses.npz',id=np.array(list(cases)),r=np.stack([v['r'] for v in cases.values()]) if cases else np.empty((0,32)),
                        score=np.array([v['score'] for v in cases.values()]),condition=np.array([v['condition'] for v in cases.values()]))
    # Independent reload on fixed first/last valid rows and all preregistered cases.
    chosen=np.array(sorted(set(np.flatnonzero(valid)[:8])|set(np.flatnonzero(valid)[-8:])))
    checks=[]
    for j,r in enumerate(models):
        if r['method'].startswith('B0'):continue
        if r['method']=='Hx_LR':reloaded=joblib.load(r['model'])
        else:
            net=ResponseModel(DETECTORS[det],r['method']);net.load_state_dict(torch.load(r['model'],map_location='cpu')['state_dict'],strict=True);net.eval()
            scaler=joblib.load(r['scaler'])
        prediction=np.empty(len(chosen))
        for shard in sorted(set(chosen//SHARD)):
            base=int(shard)*SHARD;end=min(base+SHARD,n);mask=valid[base:end];positions=np.flatnonzero(mask)+base
            if r['method']=='Hx_LR':ss=reloaded.decision_function(np.asarray(h[base:end,0,:])[mask])
            else:
                all_h=np.asarray(h[base:end,:3,:])[mask][:,SLOTS[r['method']],:]
                tx=scaler.transform(all_h.reshape(-1,DETECTORS[det])).reshape(all_h.shape).astype(np.float32)
                with torch.inference_mode():ss,_=net(torch.from_numpy(tx));ss=ss.numpy().astype(float)
            selected=(chosen>=base)&(chosen<end);prediction[selected]=ss[np.searchsorted(positions,chosen[selected])]
        expected=np.asarray(scores[chosen,j]);difference=float(np.max(np.abs(prediction-expected)))
        assert np.array_equal(prediction,expected),('External saved score replay mismatch',r['prediction_condition'],difference)
        checks.append({'prediction_condition':r['prediction_condition'],'model_sha256':r['model_sha256'],'rows':len(chosen),'score_max_abs_difference':difference,'bitwise_equal':True})
    csvwrite(folder/'external_reload.csv',checks)
    dump(folder/'summary.json',{'status':'COMPLETE','entries':n,'main_valid':int(valid.sum()),'prediction_conditions':len(models),'learning_models':80,
         'raw_B0_aligned_rankings':1,'B0_DEV_threshold_views':5,'raw_B0_full_rankings':1,
         'scores_sha256':sha(folder/'scores.npy'),'conditions_sha256':sha(folder/'conditions.json'),'seconds':time.time()-started,
         'scaler_fit_calls':0,'new_training_calls':0,'threshold_tuning_calls':0,'external_reloaded_learning_models':len(checks)})
    print('SCORE_COMPLETE',det,flush=True)

if __name__=='__main__':main()
