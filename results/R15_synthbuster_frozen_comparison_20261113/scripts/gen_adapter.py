from r07_common import *
import torch

class Adapter:
    def __init__(self,det):
        self.det=det
        if det in ['fatformer','c2pclip']:
            old=Path(CFG['r08']);sys.path.insert(0,str(old/'scripts'));sys.path.insert(0,str(old/'vendor'))
            import r08_detectors as official
            assert sha(old/'scripts/r08_detectors.py')==json.loads((old/'code_lock.json').read_text())['files']['scripts/r08_detectors.py']
            official.ROOT=old;official.CFG=json.loads((old/'config.json').read_text());self.delegate=official.Adapter(det,'cuda:0');self.model=self.delegate.model;self.tf=self.delegate.tf;self.contract=self.delegate.contract;return
        sys.path.insert(0,str(A01/'scripts'));from detectors import load_detector
        self.model,self.head,self.tf,self.ckpt,_=load_detector(det,'cuda:0');self.model.eval();self.capture=[];self.hook=self.head.register_forward_pre_hook(lambda m,a:self.capture.append(a[0]))
        old=json.loads((SOURCE/'features'/det/'contract.json').read_text());assert old['checkpoint_sha256']==sha(self.ckpt) and old['transform']==str(self.tf)
        self.hashes={k:hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest() for k,v in self.model.state_dict().items()}
        self.contract=dict(detector=det,dimension=CFG['detectors'][det],checkpoint_sha256=sha(self.ckpt),transform=str(self.tf),frozen=True,complete_official_forward=True,TF32=False)
    def forward(self,x):
        if hasattr(self,'delegate'):return self.delegate.forward(x)
        self.capture.clear();ans=self.model(x);score=ans[0] if isinstance(ans,tuple) else ans
        assert len(self.capture)==1;h=self.capture[0];assert h.shape==(len(x),CFG['detectors'][self.det]);assert torch.equal(self.head(h),score)
        score=score.flatten();assert torch.isfinite(h).all() and torch.isfinite(score).all();return score,h
    def assert_unchanged(self):
        if hasattr(self,'delegate'):return self.delegate.assert_unchanged()
        assert all(not p.requires_grad for p in self.model.parameters())
        for k,v in self.model.state_dict().items():assert hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest()==self.hashes[k],k
