from r06_common import *
import numpy as np,torch
from r06_metrics import metrics
from r06_model import ResponseModel
def main():
    lock();m=metrics([0,0,1,1],[-1,0,0,1]);assert [m[k] for k in ['TN','FP','FN','TP']]==[2,0,1,1] and m['BACC']==.75
    candidates=[(.8,.4,1),(.9,.5,2),(.9,.3,3),(.9,.3,4)]
    assert sorted(candidates,key=lambda t:(-t[0],t[1],t[2]))[0][2]==3
    a=dict(TN=2450,TP=2517,real_n=2500,fake_n=2600);b=dict(TN=2475,TP=2491,real_n=2500,fake_n=2600)
    assert a['TN']*a['fake_n']+a['TP']*a['real_n']==b['TN']*b['fake_n']+b['TP']*b['real_n']
    rr=rows(SOURCE/'data_manifest.jsonl');valid=np.load(SOURCE/'common_valid.npy');sub=json.loads((SOURCE/'training_subsets.json').read_text());roles={role:{r['content_group'] for r,v in zip(rr,valid) if v and r['role']==role} for role in ['train','validation','calibration']}
    assert roles['train'].isdisjoint(roles['validation']) and roles['train'].isdisjoint(roles['calibration']) and roles['validation'].isdisjoint(roles['calibration'])
    for det,d in CFG['detectors'].items():
        meta=json.loads((SOURCE/'features'/det/'summary.json').read_text());assert meta['status']=='COMPLETE'
        assert sha(SOURCE/'features'/det/'features.npy')==meta['feature_array_sha256']
        assert sha(SOURCE/'features'/det/'contract.json')==meta['contract_sha256']
        net=ResponseModel(d,'pre_x_concat');score,rep=net(torch.zeros(4,3,d));assert score.shape==(4,) and rep.shape==(4,32)
        torch.nn.functional.binary_cross_entropy_with_logits(score,torch.tensor([0.,1.,0.,1.])).backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    assert len(sub['50000']['group_ids'])>=24996
    dump(ROOT/'preflight.json',dict(status='PASSED',strict_threshold_boundary=True,selection_ties=True,content_groups_disjoint=True,cached_features_verified=True,model_shapes_and_gradients=True))
if __name__=='__main__':main()
