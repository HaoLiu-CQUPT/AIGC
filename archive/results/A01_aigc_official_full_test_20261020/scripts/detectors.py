"""Reviewed complete native detector loaders; no backbone-only substitutes."""
from common import *
import torch
from torchvision import transforms

def load_detector(det,device):
    if det=='dda':
        torch.hub.set_dir('/srv/aigc/DDA_data/cache/torch/hub');original=torch.hub.load
        def cached(repo,name,*args,**kwargs):
            if repo=='facebookresearch/dinov2':
                return original('/srv/aigc/DDA_data/cache/torch/hub/facebookresearch_dinov2_main',name,*args,source='local',**kwargs)
            return original(repo,name,*args,**kwargs)
        torch.hub.load=cached
        sys.path.insert(0,'/home/researcher/av_deepfake/DDA/Dual-Data-Alignment/Inference')
        from models.dinov2_models_lora import DINOv2ModelWithLoRA
        model=DINOv2ModelWithLoRA(name='dinov2_vitl14',lora_rank=8,lora_alpha=1,lora_targets=None)
        checkpoint=Path('/srv/aigc/DDA_data/pretrained/dda/DDA_ckpt.pth')
        state=torch.load(checkpoint,map_location='cpu')['model'];model.load_state_dict(state,strict=True)
        assert all(torch.equal(v.cpu(),state[k].cpu()) for k,v in model.state_dict().items())
        head=model.base_model.fc
        tf=transforms.Compose([transforms.CenterCrop(336),transforms.ToTensor(),transforms.Normalize([.48145466,.4578275,.40821073],[.26862954,.26130258,.27577711])])
    elif det=='npr':
        sys.path.insert(0,str(REPOS/'NPR'))
        from networks.resnet import resnet50
        model=resnet50(num_classes=1);checkpoint=REPOS/'NPR/NPR.pth'
        state=torch.load(checkpoint,map_location='cpu')['model'];state={k.removeprefix('module.'):v for k,v in state.items()}
        model.load_state_dict(state,strict=True);assert all(torch.equal(v,state[k]) for k,v in model.state_dict().items())
        head=model.fc1;tf=transforms.Compose([transforms.ToTensor(),transforms.Normalize((.485,.456,.406),(.229,.224,.225))])
    elif det=='univfd':
        sys.path.insert(0,str(REPOS/'UniversalFakeDetect'))
        from models import get_model
        model=get_model('CLIP:ViT-L/14');checkpoint=REPOS/'UniversalFakeDetect/pretrained_weights/fc_weights.pth'
        state=torch.load(checkpoint,map_location='cpu');model.fc.load_state_dict(state,strict=True)
        assert all(torch.equal(v,state[k]) for k,v in model.fc.state_dict().items())
        head=model.fc
        tf=transforms.Compose([transforms.CenterCrop(224),transforms.ToTensor(),transforms.Normalize((.48145466,.4578275,.40821073),(.26862954,.26130258,.27577711))])
    elif det=='rine4':
        sys.path.insert(0,str(REPOS/'UniversalFakeDetect/models'));sys.path.insert(0,str(REPOS/'rine'))
        cwd=os.getcwd();os.chdir(REPOS/'rine')
        try:
            from src.utils import get_our_trained_model,get_transforms
            model=get_our_trained_model(4,str(device));_,tf,_=get_transforms()
        finally:os.chdir(cwd)
        checkpoint=REPOS/'rine/ckpt/model_4class_trainable.pth';state=torch.load(checkpoint,map_location='cpu')
        assert all(torch.equal(model.state_dict()[k].cpu(),v.cpu()) for k,v in state.items())
        head=model.head
    else:raise ValueError(det)
    model=model.float().to(device).eval()
    for p in model.parameters():p.requires_grad_(False)
    historical=R00 if det=='dda' else R01/det
    expected={r['name']:r['sha256'] for r in json.loads((historical/'loaded_model_tensor_hashes.json').read_text())}
    assert set(expected)==set(model.state_dict())
    for name,value in model.state_dict().items():
        assert hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()==expected[name], 'Loaded native state mismatch: '+name
    return model,head,tf,checkpoint,historical
