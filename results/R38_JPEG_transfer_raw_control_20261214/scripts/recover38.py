from base38 import *
import subprocess
import importlib.util
spec=importlib.util.spec_from_file_location('r38_pilot',OUT/'scripts/pilot.py')
pilot=importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)
assert callable(pilot.worker)
import fixed38
def resume(d):
    configure_torch()
    source=metadata(verified(OUT/'samples.json',metadata(OUT/'sample_lock.json')['sha256']))
    rows=source['chameleon']['rows']
    records,idx,_,receipt=r31_inputs.reference('chameleon',d)
    assert receipt['manifest_sha256']==source['chameleon']['sha256']
    lookup={records[k]['id']:int(k) for k in idx}
    assert len(lookup)==len(idx)
    for row in rows:
        k=lookup[row['id']]
        assert records[k]==row
        row['index']=k
    assert np.all(np.diff([x['index'] for x in rows])>0)
    def with_index(path):
        if path==OUT/'samples.json':return source
        return metadata(path)
    pilot.metadata=with_index
    pilot.worker(d)
    if d in ('univfd','rine4') and not (OUT/f'fixed_{d}.json').exists():fixed38.fixed(d)
if __name__=='__main__':
    check('recover')
    check('pilot')
    check('fixed')
    if len(sys.argv)>1:resume(sys.argv[1])
    else:
        todo=dict(univfd=6,rine4=3,c2pclip=5,dda=4,fatformer=7)
        jobs={};failed=[]
        while todo or jobs:
            for d in list(jobs):
                if jobs[d].poll() is not None:
                    if jobs[d].returncode:failed.append(d)
                    del jobs[d]
            upstream=metadata(OUT/'resume_status.json')
            own={int(row['gpu']):str(row['pid']) for row in metadata(UP/'external_status.json').get('active',{}).values()}
            for d,g in list(todo.items()):
                if d not in upstream['failed']:continue
                args=['nvidia-smi','-i',str(g),'--format=csv,noheader,nounits']
                pids=subprocess.check_output(args+['--query-compute-apps=pid'],text=True).split()
                if pids and pids!=[own.get(g)]:continue
                if int(subprocess.check_output(args+['--query-gpu=memory.free']))<36000:continue
                with (OUT/f'logs/recover_{d}.log').open('ab') as log:
                    jobs[d]=subprocess.Popen([sys.executable,'-u',__file__,d],env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g)),stdout=log,stderr=subprocess.STDOUT)
                del todo[d]
            dump(OUT/'recover_status.json',dict(active=list(jobs),todo=todo,failed=failed,utc=utc()))
            if todo or jobs:time.sleep(6)
        assert not failed,failed
