"""Independent pre-performance byte proof for within-batch pending tensor aliases."""
from common import *
import concurrent.futures,gzip
import torch
from torchvision import transforms
from features import preprocess

def transform(det):
    if det=='npr':return transforms.Compose([transforms.ToTensor(),transforms.Normalize((.485,.456,.406),(.229,.224,.225))])
    size=336 if det=='dda' else 224
    mean=[.48145466,.4578275,.40821073] if det=='dda' else (.48145466,.4578275,.40821073)
    std=[.26862954,.26130258,.27577711] if det=='dda' else (.26862954,.26130258,.27577711)
    return transforms.Compose([transforms.CenterCrop(size),transforms.ToTensor(),transforms.Normalize(mean,std)])

def validate_all():
    torch.set_num_threads(1);folder=ROOT/'tensor_reuse_validation';folder.mkdir(exist_ok=True);summaries=[]
    for det in DETECTORS:
        if (folder/(det+'.json')).exists():
            summaries.append(json.loads((folder/(det+'.json')).read_text()));continue
        start=time.time();source=ROOT/'features'/det/'input_manifest.jsonl';items={};aliases=[]
        for line in source.open():
            r=json.loads(line)
            if 'error' in r:continue
            items[r['position']]={k:r.get(k) for k in ['path','file_sha256','key','position']}
            if r['source_kind']=='A01_exact_tensor' and r.get('source_position') is not None and r['position']//16==r['source_position']//16:
                aliases.append((r['position'],r['source_position']))
        tf=transform(det);assert str(tf)==json.loads((ROOT/'features'/det/'contract.json').read_text())['transform']
        pairs={}
        for a,b in aliases:
            first,second=items[a],items[b];assert first['key']==second['key']
            key=(first['path'],second['path'],first['key']);pairs.setdefault(key,(first,second))
        def check(pair):
            first,second=pair
            if first['path']==second['path']:
                assert first['file_sha256']==second['file_sha256']
                assert sha(first['path'])==first['file_sha256']
                kind='same_immutable_file_and_same_pure_preprocess'
            else:
                t1,f1,_,_,k1=preprocess(first['path'],det,tf);t2,f2,_,_,k2=preprocess(second['path'],det,tf)
                assert f1==first['file_sha256'] and f2==second['file_sha256']
                assert k1==k2==first['key']
                assert torch.equal(t1,t2),'Within-batch cached inputs differ in direct bytes'
                kind='direct_full_tensor_equality'
            return {'first_path':first['path'],'second_path':second['path'],'tensor_key':first['key'],'proof':kind,'equal':True}
        target=folder/(det+'_pairs.csv.gz')
        with gzip.open(target,'wt',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=['first_path','second_path','tensor_key','proof','equal']);writer.writeheader()
            count=0
            with concurrent.futures.ThreadPoolExecutor(8) as pool:
                for proof in pool.map(check,pairs.values()):
                    writer.writerow(proof);count+=1
                    if count%10000==0:print('EXACT_TENSOR_PROOF',det,count,len(pairs),flush=True)
        result={'detector':det,'all_equal':True,'within_batch_alias_entries':len(aliases),'unique_input_path_pairs':len(pairs),
                'source_manifest_sha256':sha(source),'proof_sha256':sha(target),'new_native_forwards':0,'seconds':time.time()-start,
                'other_reuses':'historical and already-computed cache paths checked with direct torch.equal inline during extraction'}
        dump(folder/(det+'.json'),result);summaries.append(result)
        print('EXACT_TENSOR_PROOF_COMPLETE',det,flush=True)
    dump(ROOT/'tensor_reuse_validation.json',{'all_equal':True,'before_TEST_scores':True,'detectors':summaries})

if __name__=='__main__':validate_all()
