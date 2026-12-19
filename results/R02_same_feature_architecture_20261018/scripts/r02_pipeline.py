import os,sys,subprocess,time
from r02_common import *
def seal():
    rows=[]
    for p in sorted(ROOT.rglob('*')):
        if p.is_file() and '__pycache__' not in p.parts and p.relative_to(ROOT).as_posix() not in ['artifact_sha256.csv','artifact_manifest.json','SYNC_VERIFICATION.json','pipeline.log']:
            rows.append({'path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size,'sha256':sha(p)})
    pd.DataFrame(rows).to_csv(ROOT/'artifact_sha256.csv',index=False);dump(ROOT/'artifact_manifest.json',{'files':len(rows),'bytes':sum(r['bytes'] for r in rows),'manifest_sha256':sha(ROOT/'artifact_sha256.csv'),'excluded':['artifact_sha256.csv','artifact_manifest.json','SYNC_VERIFICATION.json','pipeline.log (active orchestration log; stage logs included)']})
def main():
    for stage in ['audit','train','lr','analyze','finalize']:
        dump(ROOT/'pipeline_status.json',{'status':'RUNNING','stage':stage,'UTC':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())})
        with (ROOT/f'r02_{stage}.py.log').open('w') as log:
            p=subprocess.run([sys.executable,'-B','-u',str(ROOT/'scripts'/f'r02_{stage}.py')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        if p.returncode:
            dump(ROOT/'pipeline_status.json',{'status':'FAILED','stage':stage,'exit':p.returncode});return
    dump(ROOT/'pipeline_status.json',{'status':'COMPLETE','remaining':None});seal()
if __name__=='__main__':main()
