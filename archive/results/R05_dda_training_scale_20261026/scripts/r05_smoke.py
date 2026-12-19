from r05_common import *
import subprocess,shutil
import numpy as np
def main():
    try:
        check_lock();smoke=ROOT/'smoke';(smoke/'scripts').mkdir(parents=True,exist_ok=True);(smoke/'logs').mkdir(exist_ok=True)
        rs=rows(ROOT/'audit_shards/00000.jsonl')[:32];assert all(r['decode_ok'] for r in rs)
        for i,r in enumerate(rs):
            r['index']=i;r['content_group']=r['base_id'];r['role']='train' if i<16 else 'validation' if i<24 else 'calibration';r['eligible']=True
        cfg=dict(CONFIG,max_epochs=2,patience=1,seeds=[20261014],train_targets=['all'])
        dump(smoke/'config.json',cfg);write_rows(smoke/'data_manifest.jsonl',rs);np.save(smoke/'common_valid.npy',np.ones(len(rs),bool))
        groups=sorted({r['content_group'] for r in rs if r['role']=='train'});dump(smoke/'training_subsets.json',{'all':dict(images=16,content_groups=len(groups),group_ids=groups)})
        for p in (ROOT/'scripts').glob('*.py'):shutil.copy2(p,smoke/'scripts'/p.name)
        dump(smoke/'code_lock.json',{'sha256':{str(p.relative_to(smoke)):sha(p) for p in [smoke/'config.json',*sorted((smoke/'scripts').glob('*.py'))]}})
        def run(script,args,gpu,key):
            from r05_pipeline import idle
            while not idle(gpu):time.sleep(10)
            env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=str(gpu)
            return subprocess.Popen([sys.executable,'-u',str(smoke/'scripts'/script),*map(str,args)],stdout=(smoke/'logs'/(key+'.log')).open('wb'),stderr=subprocess.STDOUT,env=env)
        p=run('r05_references.py',[0,1],4,'references');assert p.wait()==0,'smoke VAE reference failed'
        for d in CONFIG['detectors']:
            p=run('r05_features.py',[d],4,f'features_{d}');assert p.wait()==0,'smoke native detector extraction failed: '+d
        for d in CONFIG['detectors']:assert np.load(smoke/'features'/d/'valid.npy').all(),d
        for d in CONFIG['detectors']:
            p=run('r05_train.py',[d],4,f'train_{d}');assert p.wait()==0,'smoke module training/calibration/reload failed: '+d
        dump(ROOT/'smoke_passed.json',dict(status='PASSED',images=len(rs),detectors=list(CONFIG['detectors']),training_epochs_max=2,external_test_metrics_computed=False,scope='Actual paired DDA source images; exact VAE contract, all native head replay, 4 feature caches, A/B gradients, validation early stop, independent calibration and checkpoint/scaler reload'))
    except Exception as e:dump(ROOT/'smoke_failed.json',dict(error=type(e).__name__+': '+str(e)));raise
if __name__=='__main__':main()
