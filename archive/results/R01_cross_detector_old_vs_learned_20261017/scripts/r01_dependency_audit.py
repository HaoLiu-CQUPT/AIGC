"""Read-only installed preprocessing and model-interface audit; no image forward."""
import sys,inspect,platform,shutil
sys.dont_write_bytecode=True
import torch,torchvision,PIL
from PIL import features
from torchvision.transforms import functional as TF
from r01_common import *
def main():
    check_lock();rows=[]
    for obj in [TF.center_crop,TF.to_tensor,TF.normalize,torchvision.transforms.CenterCrop,torchvision.transforms.Normalize,torchvision.transforms.ToTensor]:
        p=Path(inspect.getfile(obj));dest=ROOT/'preprocess_dependency_sources'/p.name;dest.parent.mkdir(exist_ok=True);shutil.copy2(p,dest)
        rows.append({'object':obj.__name__,'path':str(p),'sha256':sha(p),'snapshot':str(dest.relative_to(ROOT)),'source':inspect.getsource(obj)})
    dump(ROOT/'preprocess_dependency_audit.json',{'status':'PASSED','python':sys.version,'torch':torch.__version__,'torchvision':torchvision.__version__,'Pillow':PIL.__version__,'jpeg_codec':features.version_codec('jpg'),'libjpeg_turbo':features.check_feature('libjpeg_turbo'),'platform':platform.platform(),'installed_preprocessing_sources':rows,'image_forwards':0,'VAE_calls':0,'configuration_changed':False})
    vae=[]
    for r in read(ROOT/'reference_E00/weight_hashes.csv').itertuples():
        if '/vae_sd21/' in r.path:
            actual=sha(r.path);assert actual==r.sha256,r.path
            vae.append({'path':r.path,'sha256':actual,'bytes':Path(r.path).stat().st_size})
    assert len(vae)==2
    dump(ROOT/'reconstruction_weight_provenance.json',{'status':'PASSED','files':vae,'VAE_calls':0,'note':'current archived VAE weights/config match E00; R21/JR images are reused byte-for-byte, not regenerated; hashes do not reconstruct missing historical runtime provenance'})
    print('PREPROCESS_DEPENDENCY_AUDIT_PASSED',flush=True)
if __name__=='__main__':main()
