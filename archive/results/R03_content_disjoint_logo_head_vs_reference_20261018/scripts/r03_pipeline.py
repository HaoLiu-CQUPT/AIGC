import os,sys,subprocess,time,fcntl
from r03_common import *
def seal():
    excluded=['artifact_sha256.csv','artifact_manifest.json','SYNC_VERIFICATION.json','r03_pipeline.py.log']
    rows=[]
    for p in sorted(ROOT.rglob('*')):
        if p.is_file() and '__pycache__' not in p.parts and p.relative_to(ROOT).as_posix() not in excluded:
            rows.append({'path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size,'sha256':sha(p)})
    pd.DataFrame(rows).to_csv(ROOT/'artifact_sha256.csv',index=False);dump(ROOT/'artifact_manifest.json',{'files':len(rows),'bytes':sum(r['bytes'] for r in rows),'manifest_sha256':sha(ROOT/'artifact_sha256.csv'),'excluded':excluded})
def main():
    guard=open(ROOT/'pipeline.guard','a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (ROOT/'protocol_lock.json').exists(),'Already started; no implicit resume or duplicate fitting'
    dump(ROOT/'implementation_amendments.json',[])
    for stage,args in [('audit',[]),('train',['smoke']),('train',[]),('lr',[]),('analyze',[]),('finalize',[])]:
        label='smoke' if args else stage;dump(ROOT/'pipeline_status.json',{'status':'RUNNING','stage':label,'UTC':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())})
        with (ROOT/f'r03_{label}.py.log').open('w') as log:p=subprocess.run([sys.executable,'-B','-u',str(ROOT/'scripts'/f'r03_{stage}.py')]+args,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        if p.returncode:dump(ROOT/'pipeline_status.json',{'status':'FAILED','stage':label,'exit':p.returncode});return
    dump(ROOT/'pipeline_status.json',{'status':'COMPLETE','remaining':None});seal()
if __name__=='__main__':main()
