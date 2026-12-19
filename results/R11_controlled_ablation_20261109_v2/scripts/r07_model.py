import torch
import torch.nn.functional as F
from r07_legacy import ResponseModel as Legacy

def input_layout(variant, qualities, low_qualities):
    active = low_qualities if variant.startswith('tcn8_') else qualities
    slots = [0, *(1 + qualities.index(q) for q in active)]
    if variant != 'tcn12_no_vae_bce':
        slots.append(1 + len(qualities))
    return active, slots

class Model(torch.nn.Module):
    def __init__(self,d,variant,qualities):
        super().__init__();self.variant=variant;self.qualities=list(qualities)
        self.jpeg_slots=[1+i for i,q in enumerate(qualities) if variant!='tcn5_bce' or q in [95,90,80,60,40]]
        if variant=='single_j80':self.legacy=Legacy(d,'pre_x_concat');return
        self.P=torch.nn.Sequential(torch.nn.Linear(d,32),torch.nn.ReLU())
        self.E_J=torch.nn.Sequential(torch.nn.Linear(64,16),torch.nn.ReLU());self.E_R=torch.nn.Sequential(torch.nn.Linear(64,16),torch.nn.ReLU())
        if variant.startswith('concat'):self.aggregate=torch.nn.Sequential(torch.nn.Flatten(1),torch.nn.Linear(len(self.jpeg_slots)*32,32),torch.nn.ReLU())
        else:
            self.quality_embedding=torch.nn.Linear(1,32)
            self.tcn=torch.nn.Sequential(torch.nn.Conv1d(32,32,3,padding=1),torch.nn.ReLU(),torch.nn.Conv1d(32,32,3,padding=1),torch.nn.ReLU())
            self.register_buffer('quality_positions',torch.tensor([(95-qualities[i-1])/55 for i in self.jpeg_slots],dtype=torch.float32).reshape(1,-1,1))
        self.fusion_mlp=torch.nn.Sequential(torch.nn.Linear(32,16),torch.nn.ReLU(),torch.nn.Linear(16,1))
        if variant == 'tcn12_no_vae_bce':
            # Preserve the shared layers' seed initialization and fusion input width.
            del self.E_R
    def forward(self,h):
        if self.variant=='single_j80':
            s,r=self.legacy(h[:,[0,1+self.qualities.index(80),h.shape[1]-1]])
            return s,r,None
        z=self.P(h)
        jpeg = z[:, self.jpeg_slots]
        delta = jpeg if self.variant == 'tcn12_raw_bce' else jpeg - z[:, 0:1]
        if self.variant.startswith('concat'):encoded=self.aggregate(delta)
        else:encoded=self.tcn((delta+self.quality_embedding(self.quality_positions)).transpose(1,2)).mean(-1)
        j=self.E_J(torch.cat([z[:,0],encoded],1))
        if self.variant == 'tcn12_no_vae_bce':
            assert h.shape[1] == 1 + len(self.qualities)
            r = torch.zeros_like(j)
        else:
            r = self.E_R(torch.cat([z[:,0],z[:,-1]],1))
        rep=torch.cat([j,r],1)
        return self.fusion_mlp(rep).flatten(),rep,F.normalize(z,p=2,dim=-1,eps=1e-6)

def supcon(rep,y,temperature=.1):
    z=F.normalize(rep,dim=1,eps=1e-6);logits=z@z.T/temperature;n=len(y);eye=torch.eye(n,dtype=torch.bool,device=y.device)
    positive=(y[:,None]==y[None,:])&~eye;count=positive.sum(1);good=count>0
    if not good.any():return rep.sum()*0
    logits=logits.masked_fill(eye,-1e9);logprob=logits-torch.logsumexp(logits,dim=1,keepdim=True)
    return (-((logprob*positive).sum(1)/count.clamp_min(1)))[good].mean()

def relative(z,y,jpeg_slots,margin=.1):
    dj=(z[:,jpeg_slots]-z[:,0:1]).square().sum(-1);dr=(z[:,-1]-z[:,0]).square().sum(-1)
    return F.relu(margin+(1-2*y[:,None])*(dj-dr[:,None])).mean()
