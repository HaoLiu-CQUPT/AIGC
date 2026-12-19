"""Official complete frozen detectors; deterministic read-only feature taps."""
from r07_common import *
import ast,math,types,zipfile
import torch
from torchvision import transforms as T
from PIL import Image
sys.path.insert(0,str(ROOT/'vendor'))

def tile_small(image):
    if min(image.size)>=224:return image
    w,h=image.size;out=Image.new('RGB',(w*math.ceil(224/w),h*math.ceil(224/h)))
    for x in range(0,out.width,w):
        for y in range(0,out.height,h):out.paste(image,(x,y))
    return out

class Adapter:
    def __init__(self,det,device):
        self.det=det;self.hooks=[];self.capture={};self.weights=ROOT/'weights'/('fatformer_4class.pth' if det=='fatformer' else 'c2p_clip_20240901.pth')
        meta=json.loads(self.weights.with_suffix('.json').read_text());assert sha(self.weights)==meta['sha256']
        assert meta['official_google_drive_id']==('1Q_Kgq4ygDf8XEHgAf-SgDN6Ru_IOTLkj' if det=='fatformer' else '1_bvSoxsllTpyVJRShQlKyh7jJk3lAlci')
        name='FatFormer' if det=='fatformer' else 'C2P-CLIP'
        with zipfile.ZipFile(ROOT/'evidence'/(name+'.zip')) as archive:
            prefix=archive.namelist()[0].split('/')[0]+'/'
            for member in archive.namelist():
                if member.endswith('.py') or member.endswith('.txt.gz'):
                    actual=ROOT/'repos'/name/member.removeprefix(prefix)
                    assert hashlib.sha256(actual.read_bytes()).digest()==hashlib.sha256(archive.read(member)).digest(),member
        if det=='fatformer':
            state_dict=torch.load(self.weights,map_location='cpu')['model']
            blocks=sorted({int(k.split('.')[4]) for k in state_dict if k.startswith('clip_model.visual.transformer.resblocks.') and '.forgery_aware_adapter.first_conv_layer.weight' in k})
            assert blocks==[7,15,23],('official4class checkpoint adapter layout',blocks)
            repo=ROOT/'repos/FatFormer';sys.path.insert(0,str(repo));cwd=os.getcwd();os.chdir(repo)
            try:
                from models import build_model
                args=types.SimpleNamespace(backbone='CLIP:ViT-L/14',num_classes=2,num_vit_adapter=len(blocks),num_context_embedding=int(state_dict['language_guided_alignment.ctx'].shape[0]),init_context_embedding='',hidden_dim=768,clip_vision_width=1024,frequency_encoder_layer=2,decoder_layer=4,num_heads=12)
                model=build_model(args)
            finally:os.chdir(cwd)
            self.tf=T.Compose([T.Resize((256,256)),T.CenterCrop(224),T.ToTensor(),T.Normalize([.485,.456,.406],[.229,.224,.225])])
            self.feature_definition='concat normalized native CLS768, augmented image768, real text768, fake text768; complete dynamic head input'
        else:
            from transformers import CLIPModel,CLIPConfig
            tree=ast.parse((ROOT/'repos/C2P-CLIP/scripts/inference.py').read_text())
            node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='C2P_CLIP')
            # Initialization-only offline substitution; every surviving state tensor is strictly overwritten below.
            class OfflineCLIP:
                @staticmethod
                def from_pretrained(name):return CLIPModel(CLIPConfig.from_json_file(str(ROOT/'weights/clip_config.json')))
            ns={'torch':torch,'nn':torch.nn,'CLIPModel':OfflineCLIP};exec(compile(ast.Module(body=[node],type_ignores=[]),'official_C2P_CLIP','exec'),ns)
            model=ns['C2P_CLIP']();state_dict=torch.load(self.weights,map_location='cpu')
            self.tf=T.Compose([T.Lambda(tile_small),T.CenterCrop(224),T.ToTensor(),T.Normalize([.48145466,.4578275,.40821073],[.26862954,.26130258,.27577711])])
            self.feature_definition='native FC input: L2-normalized adapted CLIP visual projection768'
        model.load_state_dict(state_dict,strict=True)
        for k,v in model.state_dict().items():assert torch.equal(v.cpu(),state_dict[k].to(v.dtype).cpu()),k
        del state_dict
        self.model=model.float().to(device).eval();self.device=device
        for p in model.parameters():p.requires_grad_(False)
        self.tensor_hashes={k:hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest() for k,v in model.state_dict().items()}
        if det=='fatformer':
            self.hooks.append(model.image_encoder.register_forward_hook(lambda m,a,o:self.capture.setdefault('vision',[]).append(o)))
            self.hooks.append(model.norm2.register_forward_hook(lambda m,a,o:self.capture.setdefault('aug',[]).append(o)))
            self.hooks.append(model.text_encoder.register_forward_hook(lambda m,a,o:self.capture.setdefault('text',[]).append(o)))
        else:self.hooks.append(model.model.fc.register_forward_pre_hook(lambda m,a:self.capture.setdefault('fc',[]).append(a[0])))
        self.contract=dict(detector=det,dimension=CFG['detectors'][det],frozen=True,checkpoint=str(self.weights),checkpoint_sha256=sha(self.weights),feature_definition=self.feature_definition,transform=str(self.tf),dtype='float32',TF32=False,complete_official_forward=True,original_head_retained=True,score_definition='fake_logit minus real_logit' if det=='fatformer' else 'native sigmoid fake logit',comparison='score>0 equals p_fake>0.5',loaded_tensor_hashes=self.tensor_hashes)

    def forward(self,x):
        self.capture.clear();output=self.model(x)
        if self.det=='fatformer':
            assert output.shape==(len(x),2) and len(self.capture['vision'])==len(self.capture['aug'])==1 and len(self.capture['text'])==len(x)
            vision=self.capture['vision'][0];cls=vision[:,0];cls=cls/cls.norm(dim=-1,keepdim=True)
            aug=self.capture['aug'][0].transpose(0,1).mean(1);aug=aug/aug.norm(dim=-1,keepdim=True)
            text=torch.stack(self.capture['text'],dim=0);text=text/text.norm(dim=-1,keepdim=True)
            h=torch.cat([cls,aug,text.flatten(1)],dim=1)
            replay=torch.stack([self.model.logit_scale.exp()*a@t.t()+self.model.logit_scale.exp()*b@t.t() for a,b,t in zip(cls,aug,text)])
            assert torch.allclose(replay,output,atol=2e-4,rtol=2e-5),float((replay-output).abs().max())
            score=output[:,1]-output[:,0]
        else:
            assert len(self.capture['fc'])==1;h=self.capture['fc'][0];score=output.flatten()
            assert torch.equal(self.model.model.fc(h),output)
        assert h.shape==(len(x),CFG['detectors'][self.det]) and torch.isfinite(h).all() and torch.isfinite(score).all()
        return score,h

    def assert_unchanged(self):
        assert all(not p.requires_grad for p in self.model.parameters())
        for k,v in self.model.state_dict().items():assert hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest()==self.tensor_hashes[k],k
