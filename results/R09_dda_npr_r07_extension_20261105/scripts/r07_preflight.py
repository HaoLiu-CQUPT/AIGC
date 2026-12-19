from r07_common import *
import numpy as np,torch
from r07_model import Model,supcon,relative
from r07_train import batches
def main():
    lock();torch.set_num_threads(2);y=torch.tensor([0.,0.,0.,0.,1.,1.,1.,1.]);torch.manual_seed(0)
    for det,d in CFG['detectors'].items():
        for variant in CFG['variants']:
            net=Model(d,variant,CFG['qualities']);s,r,z=net(torch.randn(8,14,d));assert s.shape==(8,) and r.shape==(8,32)
            loss=torch.nn.functional.binary_cross_entropy_with_logits(s,y)+.1*supcon(r,y)
            if z is not None:loss=loss+.1*relative(z,y,net.jpeg_slots)
            assert torch.isfinite(loss);loss.backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    # Correct real/fake relative assignments satisfy margin; reversing labels violates it.
    z=torch.tensor([[[1.,0.],[1.,0.],[0.,1.]],[[1.,0.],[0.,1.],[1.,0.]]],requires_grad=True);labels=torch.tensor([0.,1.])
    assert float(relative(z,labels,[1],.1))==0 and float(relative(z,1-labels,[1],.1))>0
    assert torch.isfinite(supcon(torch.zeros(1,32),torch.tensor([0.])))
    group=np.array(['a','b','a','b','c','c','d','d']);bb=list(batches(np.arange(8),group,np.random.default_rng(5),3));assert sorted(np.concatenate(bb).tolist())==list(range(8));assert all(len(set(group[i]))==len(i) for i in bb)
    dump(ROOT/'preflight.json',dict(status='PASSED',all_variant_shapes_and_gradients=True,relative_label_sign=True,supcon_singleton=True,group_unique_sampler_complete=True,external_data_read=False))
if __name__=='__main__':main()
