from r07_common import *
import numpy as np,torch
from r07_model import Model
from r07_legacy import ResponseModel
from r07_metrics import metrics

def main():
    lock();torch.set_num_threads(2);records=[]
    for det,d in CFG['detectors'].items():
        for variant in ['single_j80','tcn12_bce']:
            torch.manual_seed(123);net=Model(d,variant,CFG['qualities']);x=torch.randn(4,14,d);s,r,z=net(x);assert s.shape==(4,) and r.shape==(4,32)
            loss=torch.nn.functional.binary_cross_entropy_with_logits(s,torch.tensor([0.,1.,0.,1.]));loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
            if variant=='single_j80':
                old=ResponseModel(d,'pre_x_concat');old.load_state_dict(net.legacy.state_dict());a=old(x[:,[0,1+CFG['qualities'].index(80),13]])[0];assert torch.equal(a,s)
            records.append(dict(detector=det,variant=variant,shape=True,gradient=True,parameters=sum(p.numel() for p in net.parameters())))
    m=metrics(np.array([0,1,0,1]),np.array([0.,0.,-1.,1.]));assert (m['TN'],m['FP'],m['FN'],m['TP'])==(2,0,1,1)
    dump(ROOT/'architecture_preflight.json',dict(status='PASSED',records=records,threshold_zero_is_real=True,native_adapter_smoke='pending official weights; actual 8 development images with all14 framework views and native original separately required'))
if __name__=='__main__':main()
