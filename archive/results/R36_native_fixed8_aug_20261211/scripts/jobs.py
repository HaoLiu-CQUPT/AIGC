from r07_common import CFG, ROOT, dump, metadata, verified, utc
import importlib.util,os,subprocess,sys
from pathlib import Path

def upstream(root, script):
    relative=f'scripts/{script}.py'
    path=verified(root/relative,metadata(root/'code_lock.json')['files'][relative])
    spec=importlib.util.spec_from_file_location(f'{root.name}_{script}',path)
    loaded=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded

runner=upstream(Path(CFG['r21']),'pipeline')
assert CFG['gpu_pool']==[1,3,4,5,6,7]
def launch(job,gpu=None):
    env=os.environ.copy()
    if gpu is not None:
        assert gpu in CFG['gpu_pool']
        uuid=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
        assert uuid.startswith('GPU-')
        env['CUDA_VISIBLE_DEVICES']=uuid
    with (ROOT/'logs'/f"{job['key']}.log").open('ab') as log:
        return subprocess.Popen([sys.executable,'-u',str(ROOT/'scripts'/job['script']),*job['arguments']],env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
runner.launch=launch

def verify_stage(name):
    for f,h in metadata(ROOT/(name+'_lock.json'))['files'].items():
        verified(ROOT/f,h)
