from j03_model import *
import joblib
from collections import defaultdict

def bootstats(y,s,t,w):
 order=np.argsort(s,kind='stable');ss=s[order];yy=y[order];starts=np.r_[0,np.flatnonzero(np.diff(ss)!=0)+1];pred=s>t;out=defaultdict(list)
 for off in range(0,len(w),64):
  ww=w[off:off+64].astype(float);v=ww[:,order];pos=np.add.reduceat(v*yy[None,:],starts,axis=1);neg=np.add.reduceat(v*(1-yy)[None,:],starts,axis=1)
  nr=neg.sum(1);nf=pos.sum(1);tn=(ww*((y==0)&~pred)[None,:]).sum(1);tp=(ww*((y==1)&pred)[None,:]).sum(1)
  with np.errstate(divide='ignore',invalid='ignore'):
   auc=(pos*(np.cumsum(neg,1)-neg*.5)).sum(1)/(nr*nf);tnr=tn/nr;tpr=tp/nf
   for k,vv in dict(AUC=auc,ACC=(tn+tp)/(nr+nf),BACC=(tnr+tpr)/2,TNR=tnr,TPR=tpr,FPR=1-tnr).items():out[k].extend(vv)
 return {k:np.array(v) for k,v in out.items()}
def interval(a):return np.nanquantile(a,[.025,.975]).tolist()
def loadscore(det,size,name,seed,z):
 out=taskpath(det,size,name,seed);meta=json.loads((out/'result.json').read_text());sc=joblib.load(out/'scaler.joblib');x=sc.transform(feature(z,name)).astype(np.float32)
 if name.startswith('MLP'):
  net=MLP(x.shape[1]);net.load_state_dict(torch.load(out/'best.pt',map_location='cpu')['state']);net.eval()
  with torch.inference_mode():s=torch.cat([net(torch.tensor(x[b:b+4096])) for b in range(0,len(x),4096)]).numpy().astype(float)
 else:s=joblib.load(out/'model.joblib').decision_function(x)
 return s,meta
def main():
 checklock();freeze=json.loads((ROOT/'development_freeze.json').read_text());assert freeze['status']=='FROZEN';start=time.time();status('EXTERNAL_EVALUATION');torch.set_num_threads(1)
 for p,h in freeze['files'].items():assert sha(ROOT/p)==h,p
 for p,h in json.loads((ROOT/'external_cache_lock.json').read_text())['files'].items():assert sha(p)==h,p
 allmetrics=[];differences=[];errors=[];coverage=[]
 for dataset,condition in [('AIGCDetectBenchmark','source'),('GenImage','source'),('GenImage','common_J90')]:
  archives={d:np.load(J02/'predictions'/f'{dataset}_{condition}_{d}.npz') for d in CFG['detectors']}
  first=archives[CFG['detectors'][0]];ids=first['ids'];y=first['label'].astype(int);gen=first['generator'];comp=first['component_id'];valid=np.ones(len(y),bool)
  for a in archives.values():
   assert np.array_equal(a['ids'],ids) and np.array_equal(a['label'],y);valid&=np.isfinite(a['z']).all(1)&np.isfinite(a['native_full'])
  ids,y,gen,comp=ids[valid],y[valid],gen[valid],comp[valid]
  coverage.append(dict(dataset=dataset,condition=condition,N=len(y),excluded=int((~valid).sum()),real=int((y==0).sum()),fake=int((y==1).sum()),groups=len(set(comp)),seen=True,GenImage_A01_overlap=1400 if dataset=='GenImage' else None))
  unique=np.unique(comp);ixcomp=np.searchsorted(unique,comp);rng=np.random.default_rng(CFG['primary_seed']);weights=rng.multinomial(len(unique),np.full(len(unique),1/len(unique)),size=CFG['bootstrap']).astype(np.uint16)[:,ixcomp]
  gens=sorted(set(gen));groups=[('ALL',np.arange(len(y)))]+[(g,np.flatnonzero(gen==g)) for g in gens]
  for det in CFG['detectors']:
   a=archives[det];z=a['z'][valid].astype(float);native=json.loads((ROOT/f'native_calibration_{det}.json').read_text());nt={r['method']:r['threshold'] for r in native}
   scores={'native_full':a['native_full'][valid].astype(float),'native_aligned':z[:,0]};thresholds=dict(nt);metadata={k:dict(size=0,method=k,seed=0) for k in scores}
   for size,name,seed in specs():
    key=f'{size}_{name}_seed{seed}';s,m=loadscore(det,size,name,seed,z);scores[key]=s;thresholds[key]=m['threshold'];metadata[key]=dict(size=size,method=name,seed=seed)
   out=ROOT/'predictions'/f'{dataset}_{condition}_{det}.npz';out.parent.mkdir(exist_ok=True);np.savez_compressed(out,ids=ids,label=y,generator=gen,component_id=comp,**scores)
   point={};boots={}
   for key,s in scores.items():
    mm=metadata[key];do_boot=mm['seed'] in [0,CFG['primary_seed']]
    for op,t in [('dev_fpr5',thresholds[key]),('fixed_probability_0.5',0.)]:
     entries=[]
     for g,ix in groups:
      m=metric(y[ix],s[ix],t);r=dict(dataset=dataset,condition=condition,detector=det,**mm,key=key,generator=g,operating_point=op,threshold=t,threshold_source='held-out DDA calibration real; strict >' if op=='dev_fpr5' else 'fixed logit0=probability0.5',**m)
      allmetrics.append(r);point[key,op,g]=r
      if g!='ALL':entries.append(r)
      if op=='dev_fpr5' and do_boot:boots[key,g]=bootstats(y[ix],s[ix],t,weights[:,ix])
     macro=dict(dataset=dataset,condition=condition,detector=det,**mm,key=key,generator='MACRO',operating_point=op,threshold=t,threshold_source='held-out DDA calibration real; strict >' if op=='dev_fpr5' else 'fixed logit0=probability0.5',N=len(y),real_N=int((y==0).sum()),fake_N=int((y==1).sum()),**{k:float(np.mean([e[k] for e in entries])) for k in MEASURES})
     allmetrics.append(macro);point[key,op,'MACRO']=macro
     if op=='dev_fpr5' and do_boot:boots[key,'MACRO']={k:np.mean([boots[key,g][k] for g in gens],axis=0) for k in boots[key,'ALL']}
    # All seed error transitions are retained; paired bootstrap uses the preregistered primary seed.
    if key not in ['native_full','native_aligned']:
     references=['native_full','native_aligned']
     if mm['method']=='MLP_raw6':
      references += [f"{mm['size']}_LR_raw6_seed{CFG['primary_seed']}",f"{mm['size']}_LR_handcrafted6_seed{CFG['primary_seed']}",f"{mm['size']}_MLP_original1_seed{mm['seed']}"]
      if mm['size']==10000:references += [f"1320_MLP_raw6_seed{mm['seed']}"]
     for base in references:
      if base not in scores:continue
      p=s>thresholds[key];bp=scores[base]>thresholds[base]
      for g,ix in groups:
       yy=y[ix];aa=bp[ix];bb=p[ix];cf=int(((yy==1)&~aa&bb).sum());cr=int(((yy==0)&aa&~bb).sum());nf=int(((yy==1)&aa&~bb).sum());nr=int(((yy==0)&~aa&bb).sum())
       errors.append(dict(dataset=dataset,condition=condition,detector=det,**mm,key=key,baseline=base,generator=g,corrected_FN=cf,corrected_FP=cr,new_FN=nf,new_FP=nr,corrected_total=cf+cr,new_total=nf+nr,net_corrected=cf+cr-nf-nr))
   # Compare only after every model's bootstrap arrays are available.
   for key in scores:
    mm=metadata[key]
    if mm['seed']!=CFG['primary_seed']:continue
    references=['native_full','native_aligned']
    if mm['method']=='MLP_raw6':
     references += [f"{mm['size']}_LR_raw6_seed{CFG['primary_seed']}",f"{mm['size']}_LR_handcrafted6_seed{CFG['primary_seed']}",f"{mm['size']}_MLP_original1_seed{CFG['primary_seed']}"]
     if mm['size']==10000:references += [f"1320_MLP_raw6_seed{CFG['primary_seed']}"]
    for base in references:
     for g in ['ALL',*gens,'MACRO']:
      for k in boots[key,g]:
       val=point[key,'dev_fpr5',g][k]-point[base,'dev_fpr5',g][k];lo,hi=interval(boots[key,g][k]-boots[base,g][k])
       differences.append(dict(dataset=dataset,condition=condition,detector=det,**mm,key=key,baseline=base,generator=g,metric=k,point=float(val),low=lo,high=hi,bootstrap=CFG['bootstrap'],unit='paired content components',calibration_uncertainty_included=False,multiple_comparison_adjusted=False))
   writecsv(ROOT/'operating_metrics.csv',allmetrics);writecsv(ROOT/'paired_differences.csv',differences);writecsv(ROOT/'error_corrections.csv',errors)
   print('EVALUATED',dataset,condition,det,round(time.time()-start,1),flush=True)
 writecsv(ROOT/'coverage.csv',coverage);dump(ROOT/'evaluation_complete.json',dict(status='COMPLETE',seconds=time.time()-start,metric_rows=len(allmetrics),comparison_rows=len(differences),error_rows=len(errors),test_selection=False,source='reused J02 locked samples; seen; GenImage overlap retained and disclosed'))
if __name__=='__main__':main()
