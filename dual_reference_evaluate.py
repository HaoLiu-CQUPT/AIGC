#!/usr/bin/env python3
"""Locked evaluation, statistics, grouped bootstrap, ablations, plots and report."""
import json, math, hashlib, warnings
from pathlib import Path
import joblib, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import mannwhitneyu, ks_2samp, binomtest
from sklearn.metrics import (roc_auc_score,average_precision_score,balanced_accuracy_score,
 accuracy_score,precision_score,matthews_corrcoef,recall_score,f1_score,
 brier_score_loss,confusion_matrix,roc_curve,precision_recall_curve)
from sklearn.calibration import calibration_curve

warnings.filterwarnings('ignore'); sns.set_theme(style='whitegrid')
OUT=Path('/srv/aigc/DDA_data/eval/results/dual_reference_separability_20260923')
OLD=Path('/srv/aigc/DDA_data/eval/results/dual_reference_20260922')
BOOT=1000; SEED=20260923
STAT_FEATURES=['s_x','delta_jpeg','delta_vae_raw','delta_vae_matched','left_gap','right_gap','reference_span','relative_position','dual_order','min_margin']
MAIN_NAMES=['A_sx','B_response','C_full','D3_scores','D4_scores_rx','abl_sx_djpeg','abl_sx_dvae','abl_sx_djpeg_dvae']

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()

def build_locked(ckpt):
 man=pd.read_csv(OUT/'locked_test_manifest.csv'); f=pd.read_csv(OUT/'locked_test'/f'four_branch_{ckpt}.csv'); v=pd.read_csv(OUT/'locked_test'/'vae_reconstruction_metrics.csv'); p=pd.read_csv(OUT/'locked_test'/f'paired_{ckpt}.csv'); c=pd.read_csv(OUT/'locked_test'/f'jpeg_q80_444_control_{ckpt}.csv')
 d=man[['id','base_image_id','group','label']].merge(f,on=['id','group'],validate='one_to_one').merge(v[['id','content_psnr_db','content_mae','content_change_flag']],on='id',suffixes=('','_v'),validate='one_to_one').merge(p[['id','psnr_db']],on='id',validate='one_to_one').merge(c[['id','s_jx_444','delta_444']],on='id',validate='one_to_one')
 d=d.rename(columns={'delta_vae_matched_jpeg':'delta_vae_matched','psnr_db':'jpeg_psnr','content_psnr_db':'vae_psnr','delta_444':'delta_jpeg_444'})
 d['left_gap']=d.s_x-d.s_jx; d['right_gap']=d.s_jrx-d.s_x; d['reference_span']=d.s_jrx-d.s_jx; d['relative_position']=d.left_gap/(d.reference_span+1e-8); d['min_margin']=np.minimum(d.left_gap,d.right_gap); d['split']='locked'; d['checkpoint']=ckpt
 keep=['id','base_image_id','group','label','checkpoint','split','s_x','s_jx','s_rx','s_jrx','delta_jpeg','delta_vae_raw','delta_vae_matched','left_gap','right_gap','reference_span','relative_position','dual_order','min_margin','jpeg_psnr','vae_psnr','content_change_flag','s_jx_444','delta_jpeg_444']
 d=d[keep]; d.to_csv(OUT/'features'/f'locked_{ckpt}.csv',index=False); return d

def metric_dict(y,s,t):
 pred=s>=t; tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
 return {'roc_auc':roc_auc_score(y,s),'pr_auc':average_precision_score(y,s),
         'accuracy':accuracy_score(y,pred),'balanced_accuracy':balanced_accuracy_score(y,pred),
         'precision':precision_score(y,pred,zero_division=0),
         'sensitivity':tp/(tp+fn) if tp+fn else np.nan,
         'specificity':tn/(tn+fp) if tn+fp else np.nan,
         'real_fpr':fp/(tn+fp) if tn+fp else np.nan,
         'f1':f1_score(y,pred,zero_division=0),'mcc':matthews_corrcoef(y,pred),
         'brier_uncalibrated':brier_score_loss(y,s),'tn':tn,'fp':fp,'fn':fn,'tp':tp}

def group_boot(df,s,t,n=BOOT,seed=SEED):
 rng=np.random.default_rng(seed); gids=df.base_image_id.unique(); blocks={g:np.flatnonzero(df.base_image_id.to_numpy()==g) for g in gids}; y=df.label.to_numpy(int)
 vals=[]
 for _ in range(n):
  ix=np.concatenate([blocks[g] for g in rng.choice(gids,len(gids),replace=True)])
  try: vals.append(metric_dict(y[ix],s[ix],t))
  except ValueError: pass
 keys=['roc_auc','pr_auc','accuracy','balanced_accuracy','precision','sensitivity','specificity','real_fpr','f1','mcc','brier_uncalibrated']; return {k:(float(np.nanpercentile([x[k] for x in vals],2.5)),float(np.nanpercentile([x[k] for x in vals],97.5))) for k in keys}

def paired_delta_boot(df,sa,ta,sb,tb,n=BOOT,seed=SEED):
 rng=np.random.default_rng(seed); gids=df.base_image_id.unique(); blocks={g:np.flatnonzero(df.base_image_id.to_numpy()==g) for g in gids}; y=df.label.to_numpy(int); out=[]
 for _ in range(n):
  ix=np.concatenate([blocks[g] for g in rng.choice(gids,len(gids),replace=True)])
  ma=metric_dict(y[ix],sa[ix],ta); mb=metric_dict(y[ix],sb[ix],tb); out.append({k:mb[k]-ma[k] for k in ('roc_auc','balanced_accuracy')})
 return {k:(float(np.percentile([x[k] for x in out],2.5)),float(np.percentile([x[k] for x in out],97.5))) for k in ('roc_auc','balanced_accuracy')}

def subset_pairs(df,kind):
 real=df[df.label==0]
 if kind=='all_fake': fake=df[df.label==1]
 elif kind in ('SD2.1','SD3.5','FLUX.1'): fake=df[df.group==kind]
 elif kind=='correct': real=real[real.s_x<.5]; fake=df[(df.label==1)&(df.s_x>=.5)]
 elif kind=='errors': real=real[real.s_x>=.5]; fake=df[(df.label==1)&(df.s_x<.5)]
 return real,fake

def feature_auc_group_boot(sub,feature,n=BOOT):
 rng=np.random.default_rng(SEED+7); gids=sub.base_image_id.unique(); blocks={g:np.flatnonzero(sub.base_image_id.to_numpy()==g) for g in gids}; y=sub.label.to_numpy(int); x=sub[feature].to_numpy(float); vals=[]
 for _ in range(n):
  ix=np.concatenate([blocks[g] for g in rng.choice(gids,len(gids),replace=True)])
  if len(np.unique(y[ix]))==2: vals.append(roc_auc_score(y[ix],x[ix]))
 return float(np.percentile(vals,2.5)),float(np.percentile(vals,97.5))

def stats_table(df,ckpt,dataset):
 rows=[]
 for comp in ('all_fake','SD2.1','SD3.5','FLUX.1','correct','errors'):
  real,fake=subset_pairs(df,comp)
  if len(real)<2 or len(fake)<2: continue
  sub=pd.concat([real,fake],ignore_index=True)
  for feat in STAT_FEATURES:
   a=real[feat].to_numpy(float); b=fake[feat].to_numpy(float); u,p=mannwhitneyu(b,a,alternative='two-sided'); ks,kp=ks_2samp(b,a); auc=roc_auc_score(sub.label,sub[feat]); lo,hi=feature_auc_group_boot(sub,feat)
   edges=np.histogram_bin_edges(np.r_[a,b],bins='fd'); ha,_=np.histogram(a,edges,density=True); hb,_=np.histogram(b,edges,density=True); overlap=float(np.sum(np.minimum(ha,hb)*np.diff(edges)))
   rows.append({'checkpoint':ckpt,'dataset':dataset,'comparison':comp,'feature':feat,'n_real':len(a),'n_fake':len(b),'real_median':np.median(a),'real_q1':np.quantile(a,.25),'real_q3':np.quantile(a,.75),'fake_median':np.median(b),'fake_q1':np.quantile(b,.25),'fake_q3':np.quantile(b,.75),'mannwhitney_u':u,'mannwhitney_p':p,'ks_stat':ks,'ks_p':kp,'cliffs_delta_fake_vs_real':2*u/(len(a)*len(b))-1,'hist_overlap_coefficient':overlap,'feature_auc_raw_direction':auc,'feature_auc_orientation_free':max(auc,1-auc),'auc_ci_low':lo,'auc_ci_high':hi})
 return rows

def load_model(ckpt,tag,name):
 meta=json.loads((OUT/'models'/f'{ckpt}__{tag}__{name}.json').read_text()); model=joblib.load(OUT/'models'/f'{ckpt}__{tag}__{name}.joblib'); return meta,model

def predict(df,meta,model): return model.predict_proba(df[meta['features']].to_numpy(float))[:,1]

def eval_models(df,ckpt,dataset):
 predout=df[['id','base_image_id','group','label','s_x','content_change_flag']].copy(); metrics=[]; cis=[]; scores={}; thresholds={}
 for name in MAIN_NAMES:
  meta,model=load_model(ckpt,'main',name); s=predict(df,meta,model); t=meta['threshold']; scores[name]=s; thresholds[name]=t; predout[f'score_{name}']=s; predout[f'pred_{name}']=(s>=t).astype(int)
  m=metric_dict(df.label.to_numpy(),s,t); ci=group_boot(df,s,t)
  metrics.append({'checkpoint':ckpt,'dataset':dataset,'scope':'overall','model':name,'threshold':t,'n':len(df),**m})
  cis.extend({'checkpoint':ckpt,'dataset':dataset,'scope':'overall','model':name,'metric':k,'estimate':m[k],'ci_low':v[0],'ci_high':v[1]} for k,v in ci.items())
 # Raw DDA at its original fixed threshold.
 s=df.s_x.to_numpy(); m=metric_dict(df.label.to_numpy(),s,.5); ci=group_boot(df,s,.5); metrics.append({'checkpoint':ckpt,'dataset':dataset,'scope':'overall','model':'raw_DDA_sx_threshold_0.5','threshold':.5,'n':len(df),**m}); cis.extend({'checkpoint':ckpt,'dataset':dataset,'scope':'overall','model':'raw_DDA_sx_threshold_0.5','metric':k,'estimate':m[k],'ci_low':v[0],'ci_high':v[1]} for k,v in ci.items())
 # Per-generator A/C with independent Real comparator.
 for gen in ('SD2.1','SD3.5','FLUX.1'):
  sub=df[df.group.isin(['Real',gen])].copy(); ix=df.index.get_indexer(sub.index)
  for name in ('A_sx','C_full'):
   ss=scores[name][ix]; mm=metric_dict(sub.label.to_numpy(),ss,thresholds[name]); cc=group_boot(sub,ss,thresholds[name],seed=SEED+len(gen))
   metrics.append({'checkpoint':ckpt,'dataset':dataset,'scope':gen,'model':name,'threshold':thresholds[name],'n':len(sub),**mm}); cis.extend({'checkpoint':ckpt,'dataset':dataset,'scope':gen,'model':name,'metric':k,'estimate':mm[k],'ci_low':v[0],'ci_high':v[1]} for k,v in cc.items())
 predout.to_csv(OUT/'features'/f'predictions_{dataset}_{ckpt}.csv',index=False)
 # Paired improvements and McNemar.
 comps=[]
 for other in ('C_full','D3_scores'):
  ci=paired_delta_boot(df,scores['A_sx'],thresholds['A_sx'],scores[other],thresholds[other]); pa=scores['A_sx']>=thresholds['A_sx']; pb=scores[other]>=thresholds[other]; y=df.label.to_numpy(); ca=pa==y; cb=pb==y; fixed=int(np.sum(~ca&cb)); broken=int(np.sum(ca&~cb)); pval=binomtest(min(fixed,broken),fixed+broken,.5).pvalue if fixed+broken else 1.
  ma=metric_dict(y,scores['A_sx'],thresholds['A_sx']); mb=metric_dict(y,scores[other],thresholds[other])
  comps.append({'checkpoint':ckpt,'dataset':dataset,'comparison':f'{other}-A_sx','auc_delta':mb['roc_auc']-ma['roc_auc'],'auc_delta_ci_low':ci['roc_auc'][0],'auc_delta_ci_high':ci['roc_auc'][1],'balanced_accuracy_delta':mb['balanced_accuracy']-ma['balanced_accuracy'],'balanced_accuracy_delta_ci_low':ci['balanced_accuracy'][0],'balanced_accuracy_delta_ci_high':ci['balanced_accuracy'][1],'A_wrong_other_correct':fixed,'A_correct_other_wrong':broken,'net_correct_change':fixed-broken,'mcnemar_exact_p':pval})
 return metrics,cis,comps,scores,thresholds

def sensitivity(df,ckpt,scores,thresholds):
 rows=[]; y=df.label.to_numpy()
 masks={'all':np.ones(len(df),bool),'content_change_flag_0':df.content_change_flag.to_numpy()==0,'boundary_sx_0.2_0.8':df.s_x.between(.2,.8).to_numpy(),'raw_DDA_errors':((df.s_x.to_numpy()>=.5)!=y)}
 for scope,mask in masks.items():
  for name in ('A_sx','C_full'):
   if mask.sum() and len(np.unique(y[mask]))==2:
    sub=df.loc[mask].copy(); ss=scores[name][mask]; mm=metric_dict(y[mask],ss,thresholds[name]); ci=group_boot(sub,ss,thresholds[name],seed=SEED+33)
    rows.append({'checkpoint':ckpt,'scope':scope,'model':name,'n':int(mask.sum()),**mm,**{f'{k}_ci_low':v[0] for k,v in ci.items()},**{f'{k}_ci_high':v[1] for k,v in ci.items()}})
 # 4:4:4 JPEG-only control, trained on pilot 4:4:4.
 try:
  meta,model=load_model(ckpt,'control444','control_sx_djpeg444'); s=predict(df,meta,model); mm=metric_dict(y,s,meta['threshold']);ci=group_boot(df,s,meta['threshold'],seed=SEED+44);rows.append({'checkpoint':ckpt,'scope':'all','model':'control_sx_djpeg444','n':len(df),**mm,**{f'{k}_ci_low':v[0] for k,v in ci.items()},**{f'{k}_ci_high':v[1] for k,v in ci.items()}})
 except FileNotFoundError: pass
 return rows

def loo(df,ckpt):
 rows=[]
 for gen in ('SD2.1','SD3.5','FLUX.1'):
  sub=df[df.group.isin(['Real',gen])].copy(); y=sub.label.to_numpy()
  for name in ('A_sx','C_full'):
   meta,model=load_model(ckpt,f'loo_{gen}',name); s=predict(sub,meta,model); m=metric_dict(y,s,meta['threshold']); ci=group_boot(sub,s,meta['threshold'],seed=SEED+91)
   rows.append({'checkpoint':ckpt,'held_out_generator':gen,'model':name,'n':len(sub),**m,**{f'{k}_ci_low':v[0] for k,v in ci.items()},**{f'{k}_ci_high':v[1] for k,v in ci.items()}})
 # add deltas
 out=[]
 for gen in ('SD2.1','SD3.5','FLUX.1'):
  a=next(x for x in rows if x['held_out_generator']==gen and x['model']=='A_sx'); c=next(x for x in rows if x['held_out_generator']==gen and x['model']=='C_full')
  for x in (a,c): x['auc_delta_vs_A']=x['roc_auc']-a['roc_auc']; x['balanced_accuracy_delta_vs_A']=x['balanced_accuracy']-a['balanced_accuracy']; out.append(x)
 return out

def plots(df,ckpt,scores,thr):
 figdir=OUT/'figures'; colors={'Real':'black','SD2.1':'#0072B2','SD3.5':'#D55E00','FLUX.1':'#009E73'}
 # 1 distribution and violin
 feats=['s_x','delta_jpeg','delta_vae_matched','reference_span']; fig,ax=plt.subplots(2,2,figsize=(12,8))
 for a,f in zip(ax.flat,feats):
  sns.kdeplot(data=df,x=f,hue='label',common_norm=False,fill=False,ax=a,palette={0:'black',1:'#D55E00'}); a.set_title(f)
 fig.tight_layout(); fig.savefig(figdir/f'{ckpt}_01_distributions.png',dpi=180); plt.close(fig)
 fig,ax=plt.subplots(2,2,figsize=(12,8))
 for a,f in zip(ax.flat,feats): sns.violinplot(data=df,x='group',y=f,order=list(colors),palette=colors,cut=0,ax=a); a.tick_params(axis='x',rotation=20)
 fig.tight_layout();fig.savefig(figdir/f'{ckpt}_02_violins.png',dpi=180);plt.close(fig)
 # 2 delta scatter
 fig,ax=plt.subplots(figsize=(7,6));
 for g,c in colors.items():
  q=df[df.group==g]; ax.scatter(q.delta_jpeg,q.delta_vae_matched,s=8,alpha=.35,label=g,c=c)
 ax.set(xlabel='delta_jpeg',ylabel='delta_vae_matched');ax.legend();fig.tight_layout();fig.savefig(figdir/f'{ckpt}_03_delta_scatter.png',dpi=180);plt.close(fig)
 # 3 sx-response
 fig,ax=plt.subplots(1,2,figsize=(12,5))
 for g,c in colors.items():
  q=df[df.group==g]; ax[0].scatter(q.s_x,q.delta_jpeg,s=7,alpha=.3,c=c,label=g);ax[1].scatter(q.s_x,q.delta_vae_matched,s=7,alpha=.3,c=c,label=g)
 ax[0].set(xlabel='s_x',ylabel='delta_jpeg');ax[1].set(xlabel='s_x',ylabel='delta_vae_matched');ax[1].legend();fig.tight_layout();fig.savefig(figdir/f'{ckpt}_04_sx_response.png',dpi=180);plt.close(fig)
 # 4 relative position
 fig,ax=plt.subplots(figsize=(8,5));sns.kdeplot(data=df,x='relative_position',hue='label',common_norm=False,ax=ax);ax.set_xlim(np.quantile(df.relative_position,[.01,.99]));fig.tight_layout();fig.savefig(figdir/f'{ckpt}_05_relative_position.png',dpi=180);plt.close(fig)
 # 5 generator median profile
 profile=df.groupby('group')[['delta_jpeg','delta_vae_matched','relative_position','min_margin']].median(); z=(profile-profile.mean())/(profile.std()+1e-12);fig,ax=plt.subplots(figsize=(9,5));z.T.plot(marker='o',ax=ax,color=[colors[g] for g in z.index]);ax.set_ylabel('Standardized group median');fig.tight_layout();fig.savefig(figdir/f'{ckpt}_06_generator_profile.png',dpi=180);plt.close(fig)
 # 6 raw correct/error response
 tmp=df.copy();tmp['raw_status']=np.where((tmp.s_x>=.5)==tmp.label,'raw correct','raw error');fig,ax=plt.subplots(1,2,figsize=(11,5));sns.boxplot(data=tmp,x='raw_status',y='delta_jpeg',hue='label',ax=ax[0]);sns.boxplot(data=tmp,x='raw_status',y='delta_vae_matched',hue='label',ax=ax[1]);fig.tight_layout();fig.savefig(figdir/f'{ckpt}_07_correct_error.png',dpi=180);plt.close(fig)
 # ROC/PR
 y=df.label.to_numpy();fig,ax=plt.subplots(1,2,figsize=(11,5))
 for name in ('A_sx','B_response','C_full','D3_scores'):
  fpr,tpr,_=roc_curve(y,scores[name]);pr,re,_=precision_recall_curve(y,scores[name]);ax[0].plot(fpr,tpr,label=f'{name} {roc_auc_score(y,scores[name]):.3f}');ax[1].plot(re,pr,label=f'{name} {average_precision_score(y,scores[name]):.3f}')
 ax[0].plot([0,1],[0,1],'--',c='gray');ax[0].legend();ax[1].legend();ax[0].set(xlabel='FPR',ylabel='TPR');ax[1].set(xlabel='Recall',ylabel='Precision');fig.tight_layout();fig.savefig(figdir/f'{ckpt}_08_roc_pr.png',dpi=180);plt.close(fig)
 # reliability and confusion A/C
 fig,ax=plt.subplots(1,2,figsize=(11,5));
 for name in ('A_sx','C_full'):
  py,pp=calibration_curve(y,scores[name],n_bins=10,strategy='quantile');ax[0].plot(pp,py,'-o',label=name)
 ax[0].plot([0,1],[0,1],'--',c='gray');ax[0].legend();ax[0].set(xlabel='Mean uncalibrated sigmoid score',ylabel='Observed fake fraction')
 cm=confusion_matrix(y,scores['C_full']>=thr['C_full']);sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',ax=ax[1]);ax[1].set(xlabel='Predicted',ylabel='True',title='C_full')
 fig.tight_layout();fig.savefig(figdir/f'{ckpt}_09_calibration_confusion.png',dpi=180);plt.close(fig)

def main():
 allstats=[]; allmetrics=[]; allcis=[]; allcomp=[]; allsens=[]; allloo=[]; summary={}
 for ckpt in ('reproduced','author'):
  locked=build_locked(ckpt); confirm=pd.read_csv(OUT/'features'/f'confirm_{ckpt}_group_clean.csv')
  allstats+=stats_table(confirm,ckpt,'confirm_group_clean'); allstats+=stats_table(locked,ckpt,'locked')
  for dataset,df in [('confirm_group_clean',confirm),('locked',locked)]:
   m,ci,c,s,t=eval_models(df,ckpt,dataset);allmetrics+=m;allcis+=ci;allcomp+=c
   if dataset=='locked':
    allsens+=sensitivity(df,ckpt,s,t); allloo+=loo(df,ckpt); plots(df,ckpt,s,t); summary[ckpt]={'scores':s,'thresholds':t,'df':df}
 pd.DataFrame(allstats).to_csv(OUT/'tables'/'statistical_tests.csv',index=False)
 pd.DataFrame(allmetrics).to_csv(OUT/'tables'/'classification_metrics.csv',index=False)
 pd.DataFrame(allcis).to_csv(OUT/'tables'/'bootstrap_confidence_intervals.csv',index=False)
 pd.DataFrame(allcomp).to_csv(OUT/'tables'/'paired_model_comparisons.csv',index=False)
 pd.DataFrame(allsens).to_csv(OUT/'tables'/'ablation_and_sensitivity.csv',index=False)
 pd.DataFrame(allloo).to_csv(OUT/'tables'/'leave_one_generator_out.csv',index=False)
 # Per-generator correction transitions A -> C.
 trans=[]
 for ckpt,z in summary.items():
  df=z['df'];y=df.label.to_numpy();a=z['scores']['A_sx']>=z['thresholds']['A_sx'];c=z['scores']['C_full']>=z['thresholds']['C_full']
  for g in ('Real','SD2.1','SD3.5','FLUX.1','All'):
   mask=np.ones(len(df),bool) if g=='All' else df.group.to_numpy()==g; ca=a[mask]==y[mask];cc=c[mask]==y[mask]
   trans.append({'checkpoint':ckpt,'group':g,'n':int(mask.sum()),'A_wrong_C_correct':int(np.sum(~ca&cc)),'A_correct_C_wrong':int(np.sum(ca&~cc)),'net_correct_change':int(np.sum(~ca&cc)-np.sum(ca&~cc))})
 pd.DataFrame(trans).to_csv(OUT/'tables'/'error_transitions_by_generator.csv',index=False)
 # Concise machine-readable verdict and Markdown report.
 met=pd.DataFrame(allmetrics);cmp=pd.DataFrame(allcomp);loo_df=pd.DataFrame(allloo);stat=pd.DataFrame(allstats);tr=pd.DataFrame(trans)
 verdict={}
 for ckpt in ('reproduced','author'):
  q=cmp[(cmp.checkpoint==ckpt)&(cmp.dataset=='locked')&(cmp.comparison=='C_full-A_sx')].iloc[0]
  b=met[(met.checkpoint==ckpt)&(met.dataset=='locked')&(met.scope=='overall')].set_index('model')
  gens={g:{'A_auc':float(b.loc['A_sx','roc_auc']) if False else float(met[(met.checkpoint==ckpt)&(met.dataset=='locked')&(met.scope==g)&(met.model=='A_sx')].roc_auc.iloc[0]),'C_auc':float(met[(met.checkpoint==ckpt)&(met.dataset=='locked')&(met.scope==g)&(met.model=='C_full')].roc_auc.iloc[0])} for g in ('SD2.1','SD3.5','FLUX.1')}
  verdict[ckpt]={'A_auc':float(b.loc['A_sx','roc_auc']),'C_auc':float(b.loc['C_full','roc_auc']),'auc_delta':float(q.auc_delta),'auc_delta_ci':[float(q.auc_delta_ci_low),float(q.auc_delta_ci_high)],'A_bacc':float(b.loc['A_sx','balanced_accuracy']),'C_bacc':float(b.loc['C_full','balanced_accuracy']),'bacc_delta':float(q.balanced_accuracy_delta),'bacc_delta_ci':[float(q.balanced_accuracy_delta_ci_low),float(q.balanced_accuracy_delta_ci_high)],'B_response_auc':float(b.loc['B_response','roc_auc']),'fixed_errors':int(q.A_wrong_other_correct),'new_errors':int(q.A_correct_other_wrong),'net':int(q.net_correct_change),'mcnemar_p':float(q.mcnemar_exact_p),'per_generator':gens}
 support=any(v['auc_delta']>=.01 and v['auc_delta_ci'][0]>0 or v['bacc_delta']>=.01 and v['bacc_delta_ci'][0]>0 for v in verdict.values())
 all_loo_positive=True
 for ckpt in ('reproduced','author'):
  for g in ('SD2.1','SD3.5','FLUX.1'):
   q=loo_df[(loo_df.checkpoint==ckpt)&(loo_df.held_out_generator==g)].set_index('model'); all_loo_positive &= (q.loc['C_full','roc_auc']>=q.loc['A_sx','roc_auc'])
 label='支持' if support and all_loo_positive else ('部分支持' if support or any(v['B_response_auc']>.6 for v in verdict.values()) else '不支持')
 result={'verdict':label,'criterion':'locked C vs A: practical delta >=0.01 and preferably CI lower>0; plus generator/LOO consistency','checkpoints':verdict,'all_leave_one_generator_auc_nonnegative':bool(all_loo_positive)}
 (OUT/'result_summary.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
 lines=['# DDA 双参考响应可分性验证最终报告','',f'**预注册式结论：{label}研究假设。**','', '本报告的模型与阈值只用 pilot 内部分组交叉验证冻结；confirm 删除了与 pilot 重叠的 126 个基础 COCO ID；最终 locked 集由 1000 个全新基础 ID 构成，四类各 1000 张，并且只评估一次。','', '## 锁定测试核心结果','', '| checkpoint | A: s_x AUC | C: 完整双参考 AUC | ΔAUC (95% CI) | A bAcc | C bAcc | ΔbAcc (95% CI) | B: 仅响应 AUC | 修正/新增/净改善 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
 for ckpt,v in verdict.items(): lines.append(f"| {ckpt} | {v['A_auc']:.4f} | {v['C_auc']:.4f} | {v['auc_delta']:+.4f} [{v['auc_delta_ci'][0]:+.4f}, {v['auc_delta_ci'][1]:+.4f}] | {v['A_bacc']:.4f} | {v['C_bacc']:.4f} | {v['bacc_delta']:+.4f} [{v['bacc_delta_ci'][0]:+.4f}, {v['bacc_delta_ci'][1]:+.4f}] | {v['B_response_auc']:.4f} | {v['fixed_errors']}/{v['new_errors']}/{v['net']:+d} |")
 lines += ['', '## 逐生成器 locked AUC（A → C）','', '| checkpoint | SD2.1 | SD3.5 | FLUX.1 |','|---|---:|---:|---:|']
 for ckpt,v in verdict.items(): lines.append('| '+ckpt+' | '+' | '.join(f"{v['per_generator'][g]['A_auc']:.4f} → {v['per_generator'][g]['C_auc']:.4f}" for g in ('SD2.1','SD3.5','FLUX.1'))+' |')
 lines += ['', '## 解释边界','', '- 响应特征分类器没有使用路径、生成器名、格式、文件大小、JPEG/VAE PSNR 或 content_change_flag。质量字段仅用于剔除敏感性分析。','- `left_gap`、`reference_span`、`right_gap` 的精确线性重复已从主要响应模型删除；因此增益不是靠把同一列复制多次获得。','- 4:4:4 控制仅检验 JPEG 响应臂，因为上一轮已有控制没有生成 4:4:4 的 VAE+JPEG 分支。','- Brier 与可靠性图描述的是未额外校准的 sigmoid 输出，不能直接称作真实概率。','- 两个 checkpoint 都是 DDA 同架构；DDA 分数响应可分性不等于跨鉴伪模型的取证特征可分性。','', '## 完整交付物','', '- `features/`: pilot、泄漏清理后的 confirm、locked 全部逐图特征及逐图预测。','- `tables/statistical_tests.csv`: 中位数/IQR、Mann–Whitney、KS、Cliff delta、重叠系数、单特征 AUC 与分组 bootstrap CI。','- `tables/classification_metrics.csv` 与 `bootstrap_confidence_intervals.csv`: 全指标及 CI。','- `tables/paired_model_comparisons.csv`: ΔAUC、ΔbAcc、McNemar 与错误转移。','- `tables/leave_one_generator_out.csv`: 留一生成器外推。','- `tables/ablation_and_sensitivity.csv`: 全消融、内容变化剔除、边界样本、原始误判、4:4:4 控制。','- `figures/`: 分布、小提琴、散点、响应轮廓、判对/判错、ROC/PR、可靠性和混淆矩阵。','', '具体数字以 CSV 与 `result_summary.json` 为准。']
 (OUT/'final_report.md').write_text('\n'.join(lines),encoding='utf-8')
 manifest=[]
 for p in sorted(OUT.rglob('*')):
  if p.is_file(): manifest.append({'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)})
 pd.DataFrame(manifest).to_csv(OUT/'artifact_manifest_sha256.csv',index=False)
 print(json.dumps(result,indent=2,ensure_ascii=False))
 print('COMPLETE',OUT)
if __name__=='__main__':main()
