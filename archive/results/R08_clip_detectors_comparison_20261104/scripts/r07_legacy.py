import torch

class Extractor(torch.nn.Module):
    def __init__(self,d,variant):
        super().__init__();self.post=variant.startswith('post_');self.no_x='_no_x_' in variant;self.fusion=variant.split('_')[-1]
        if self.post:
            self.P=torch.nn.Sequential(torch.nn.Linear(32,16),torch.nn.ReLU())
            self.E_J=torch.nn.Sequential(torch.nn.Linear(d if self.no_x else 2*d,32),torch.nn.ReLU())
            self.E_R=torch.nn.Sequential(torch.nn.Linear(d if self.no_x else 2*d,32),torch.nn.ReLU())
        else:
            self.P=torch.nn.Sequential(torch.nn.Linear(d,32),torch.nn.ReLU())
            self.E_J=torch.nn.Sequential(torch.nn.Linear(32 if self.no_x else 64,16),torch.nn.ReLU())
            self.E_R=torch.nn.Sequential(torch.nn.Linear(32 if self.no_x else 64,16),torch.nn.ReLU())

    def forward(self,h):
        z=h if self.post else self.P(h)
        if self.no_x:j,v=z[:,0],z[:,1]
        else:j,v=torch.cat([z[:,0],z[:,1]],dim=1),torch.cat([z[:,0],z[:,2]],dim=1)
        j,v=self.E_J(j),self.E_R(v)
        if self.post:j,v=self.P(j),self.P(v)
        if self.fusion=='concat':return torch.cat([j,v],dim=1)
        if self.fusion=='abs':return (j-v).abs()
        return j-v

class ResponseModel(torch.nn.Module):
    def __init__(self,d,variant):
        super().__init__();self.response_extractor=Extractor(d,variant)
        self.fusion_mlp=torch.nn.Sequential(torch.nn.Linear(32 if variant.endswith('concat') else 16,16),torch.nn.ReLU(),torch.nn.Linear(16,1))
    def forward(self,h):
        r=self.response_extractor(h);return self.fusion_mlp(r).flatten(),r
