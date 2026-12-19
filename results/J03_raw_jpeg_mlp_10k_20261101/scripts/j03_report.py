from j03_model import *
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

def pick(rs,**kv):
 out=[r for r in rs if all(str(r.get(k))==str(v) for k,v in kv.items())];assert len(out)==1,(kv,len(out));return out[0]
def f(r,k):return float(r[k])
def main():
 checklock();start=time.time();allm=csvread(ROOT/'operating_metrics.csv');dif=csvread(ROOT/'paired_differences.csv');err=csvread(ROOT/'error_corrections.csv')
 details=[];development=[]
 for d in CFG['detectors']:
  details+=csvread(ROOT/f'training_details_{d}.csv');development+=csvread(ROOT/f'development_metrics_{d}.csv')
 writecsv(ROOT/'training_details.csv',details);writecsv(ROOT/'development_metrics.csv',development)
 # Independently replay every saved external prediction's confusion matrix and rates.
 replay=0
 for dataset,condition in [('AIGCDetectBenchmark','source'),('GenImage','source'),('GenImage','common_J90')]:
  for d in CFG['detectors']:
   a=np.load(ROOT/'predictions'/f'{dataset}_{condition}_{d}.npz');y=a['label'];g=a['generator']
   for r in allm:
    if r['dataset']!=dataset or r['condition']!=condition or r['detector']!=d or r['generator']=='MACRO':continue
    ix=np.arange(len(y)) if r['generator']=='ALL' else np.flatnonzero(g==r['generator']);m=metric(y[ix],a[r['key']][ix],f(r,'threshold'))
    for k in MEASURES+['TN','FP','FN','TP']:
     assert np.isclose(f(r,k),m[k],equal_nan=True,atol=1e-10),(r['key'],k)
    replay+=1
 # Verify empirical calibration FPR, all task counts, and immutable selected weights.
 for d in CFG['detectors']:
  for size,name,seed in specs():
   p=taskpath(d,size,name,seed);r=json.loads((p/'result.json').read_text());a=np.load(p/'calibration_predictions.npz');real=a['label']==0
   assert int((a['score'][real]>r['threshold']).sum())==r['calibration_FP'] and r['calibration_FP']/r['calibration_real_N']<=.05
 frozen=json.loads((ROOT/'development_freeze.json').read_text())
 for p,h in frozen['files'].items():assert sha(ROOT/p)==h
 dump(ROOT/'verification.json',dict(status='PASSED',metric_rows_replayed=replay,calibration_FPR_verified=True,development_freeze_unchanged=True,task_count=len(details),seconds=time.time()-start))
 primary=[r for r in allm if r['operating_point']=='dev_fpr5' and (r['method'] in ['native_full','native_aligned'] or (r['seed']==str(CFG['primary_seed']) and r['size']==str(CFG['primary_size'])))]
 writecsv(ROOT/'primary_metrics.csv',primary)
 # All three seeds remain visible; never select a seed by external results.
 seedstats=[]
 for dataset,condition in [('AIGCDetectBenchmark','source'),('GenImage','source'),('GenImage','common_J90')]:
  for d in CFG['detectors']:
   for size in CFG['train_sizes']:
    for name in ['MLP_raw6','MLP_original1']:
     for g in ['ALL','MACRO']+(['biggan_imagenet'] if dataset=='GenImage' else []):
      rs=[pick(allm,dataset=dataset,condition=condition,detector=d,size=size,method=name,seed=seed,generator=g,operating_point='dev_fpr5') for seed in CFG['seeds']]
      seedstats.append(dict(dataset=dataset,condition=condition,detector=d,size=size,method=name,generator=g,seeds=3,**{k+'_mean':float(np.mean([f(r,k) for r in rs])) for k in MEASURES},**{k+'_std':float(np.std([f(r,k) for r in rs],ddof=1)) for k in MEASURES},**{k+'_min':min(f(r,k) for r in rs) for k in ['AUC','BACC']},**{k+'_max':max(f(r,k) for r in rs) for k in ['AUC','BACC']}))
 writecsv(ROOT/'seed_summary.csv',seedstats)
 for path in ['/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc','/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc']:
  if Path(path).exists():font_manager.fontManager.addfont(path);plt.rcParams['font.family']=font_manager.FontProperties(fname=path).get_name();break
 plt.rcParams.update({'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','font.size':10})
 plots=ROOT/'plots';plots.mkdir(exist_ok=True);names=['DDA','UnivFD','RINE'];colors=['#8895A7','#4B89AB','#336EA5','#B8753E','#655C9C']
 fig,axs=plt.subplots(1,3,figsize=(14,4.9),constrained_layout=True)
 methods=[('native_full','原图原头'),('LR_handcrafted6','手工特征LR'),('LR_raw6','原始六分数LR'),('MLP_original1','仅原图MLP'),('MLP_raw6','原始六分数MLP')]
 for ax,d,title in zip(axs,CFG['detectors'],names):
  yy=[]
  for name,label in methods:
   rs=dict(dataset='AIGCDetectBenchmark',condition='source',detector=d,method=name,generator='ALL',operating_point='dev_fpr5')
   if name!='native_full':rs.update(size=10000,seed=CFG['primary_seed'])
   yy.append(f(pick(allm,**rs),'BACC')*100)
  bars=ax.bar(range(len(yy)),yy,color=colors)
  for b,v in zip(bars,yy):ax.text(b.get_x()+b.get_width()/2,v+1,f'{v:.2f}',ha='center',fontsize=9)
  ax.set(title=title,ylim=(0,104),xticks=range(5),xticklabels=[p[1] for p in methods],ylabel='BACC（%）');ax.tick_params(axis='x',rotation=30);ax.grid(axis='y',alpha=.15)
 fig.suptitle('J03：同一万张训练数据的模型对照｜A01已见6800图｜主seed预先指定')
 fig.savefig(plots/'model_comparison_A01.png',dpi=150);plt.close(fig)
 fig,axs=plt.subplots(3,2,figsize=(13,10),constrained_layout=True)
 for row,(d,title) in enumerate(zip(CFG['detectors'],names)):
  for col,size in enumerate(CFG['train_sizes']):
   ax=axs[row,col]
   for seed in CFG['seeds']:
    p=taskpath(d,size,'MLP_raw6',seed);hh=csvread(p/'history.csv');r=json.loads((p/'result.json').read_text());epochs=[int(h['epoch']) for h in hh]
    line=ax.plot(epochs,[f(h,'validation_BCE') for h in hh],label=f'验证 seed{str(seed)[-2:]}')[0]
    ax.plot(epochs,[f(h,'train_BCE') for h in hh],c=line.get_color(),ls='--',alpha=.65)
    best=r['selected_epoch'];ax.scatter([best],[f(hh[best-1],'validation_BCE')],c=line.get_color(),s=28)
   ax.set(title=f'{title}｜训练{size}张',xlabel='实际epoch',ylabel='类别平衡BCE');ax.grid(alpha=.15);ax.legend(fontsize=8)
 fig.suptitle('主MLP学习曲线：实线验证、虚线训练、圆点为开发选中epoch；外部不参与选模')
 fig.savefig(plots/'learning_curves.png',dpi=145);plt.close(fig)
 fig,axs=plt.subplots(1,3,figsize=(14,4.7),constrained_layout=True)
 scopes=[('AIGCDetectBenchmark','source','ALL','A01已见6800'),('GenImage','source','biggan_imagenet','BigGAN未发现A01重叠200'),('GenImage','common_J90','biggan_imagenet','同一BigGAN先追加Q90')]
 for ax,(ds,co,g,title) in zip(axs,scopes):
  for i,d in enumerate(CFG['detectors']):
   r=pick(dif,dataset=ds,condition=co,detector=d,size=10000,method='MLP_raw6',seed=CFG['primary_seed'],baseline='native_full',generator=g,metric='BACC');v,lo,hi=[f(r,k)*100 for k in ['point','low','high']]
   ax.errorbar(i,v,yerr=[[v-lo],[hi-v]],fmt='o',ms=8,capsize=5,color=colors[i]);ax.annotate(f'{v:+.2f}',(i,v),xytext=(6,6),textcoords='offset points',fontsize=10)
  ax.axhline(0,c='#7A8490',ls='--');ax.set(title=title,xticks=range(3),xticklabels=names,ylabel='主MLP相对原头BACC变化（百分点）');ax.grid(axis='y',alpha=.15)
 fig.suptitle('主seed的迁移诊断：95%内容组件配对区间；样本已见、外部不用于调参')
 fig.savefig(plots/'transfer_differences.png',dpi=150);plt.close(fig)
 lines=['# J03 原始JPEG分数MLP：实际结果','状态：已完成。主配置为10000张训练、6→32→16→1 MLP、seed20261101；其余seed/规模/模型全部保留。改善是逐格判断，不按外部挑选配置。',
 '模型只输入六个标准化原始分数，不输入手工差分/斜率/弯曲。完整鉴伪器冻结；隐藏层与输出头联合BCE训练。训练来源为DDA官方COCO-SD-2真图/SD2.1假图，不等于多生成器训练。',
 '标签0真1假，高分判假，严格score>threshold；dev_fpr5阈值由同一独立DDA校准真图按经验FPR≤5%确定。固定概率0.5即logit0另列，外部FPR不保证5%。',
 '## A01已见6800图：主seed、主训练量、ALL汇总',
 '|鉴伪器|方法|AUC|ACC|BACC|TNR|TPR|FPR|precision|F1|TN|FP|FN|TP|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 for d in CFG['detectors']:
  for name,label in methods:
   kv=dict(dataset='AIGCDetectBenchmark',condition='source',detector=d,method=name,generator='ALL',operating_point='dev_fpr5')
   if name!='native_full':kv.update(size=10000,seed=CFG['primary_seed'])
   r=pick(allm,**kv);lines.append('|'+d+'|'+label+'|'+'|'.join(f'{f(r,k)*100:.2f}' for k in MEASURES[:3]+['TNR','TPR','FPR','precision','F1'])+'|'+'|'.join(str(r[k]) for k in ['TN','FP','FN','TP'])+'|')
 lines+=['','## 主MLP相对完整原图原头：逐范围汇总','|范围|鉴伪器|原图BACC|MLP BACC|差/百分点[95%区间]|净纠正张数|','|---|---|---:|---:|---|---:|']
 for ds,co,g,title in scopes+[('GenImage','source','ALL','GenImage1600含重叠'),('GenImage','common_J90','ALL','GenImage1600含重叠先Q90')]:
  for d in CFG['detectors']:
   b=pick(allm,dataset=ds,condition=co,detector=d,method='native_full',generator=g,operating_point='dev_fpr5');m=pick(allm,dataset=ds,condition=co,detector=d,size=10000,method='MLP_raw6',seed=CFG['primary_seed'],generator=g,operating_point='dev_fpr5');r=pick(dif,dataset=ds,condition=co,detector=d,size=10000,method='MLP_raw6',seed=CFG['primary_seed'],baseline='native_full',generator=g,metric='BACC');e=pick(err,dataset=ds,condition=co,detector=d,size=10000,method='MLP_raw6',seed=CFG['primary_seed'],baseline='native_full',generator=g)
   lines.append(f"|{title}|{d}|{f(b,'BACC')*100:.2f}|{f(m,'BACC')*100:.2f}|{f(r,'point')*100:+.2f} [{f(r,'low')*100:+.2f},{f(r,'high')*100:+.2f}]|{e['net_corrected']}|")
 lines+=['','## 必须保留的边界','A01已见，GenImage本轮1600张中1400与A01重叠，BigGAN200未检测到所定义精确/严格近重复，且本批也已在J02查看。不是新盲测，不保证语义/预训练独立。common_J90只统一本轮追加处理。无Synthbuster二分类结果。',
 '这是六维分数MLP的机制和模型对照，不等于高维A/B框架扩量验证。1320/10000为同来源嵌套；J02旧1320构成不同，只能另列历史锚点。bootstrap不含训练/阈值不确定性，未校正多重比较；三个seed见seed_summary.csv。',
 '## 实际训练记录','|鉴伪器|训练图|模型|seed|参数|实际epoch/最大|选中epoch|步数|秒|','|---|---:|---|---:|---:|---|---:|---:|---:|']
 for r in details:
  if r['method'].startswith('MLP'):lines.append('|'+ '|'.join(str(r.get(k,'')) for k in ['detector','size','method','seed','parameters'])+'|'+str(r['actual_epochs'])+'/300|'+str(r['selected_epoch'])+'|'+str(r['optimizer_steps'])+'|'+f"{f(r,'seconds'):.2f}"+'|')
 lines+=['','## 交付','operating_metrics.csv：全部seed/规模/模型/生成器/ALL/MACRO/两操作点完整指标与混淆矩阵。paired_differences.csv：主seed配对差值，包含对LR/原图MLP/规模的消融。error_corrections.csv：纠正及新增错误。training_details.csv、development_metrics.csv、tasks/*/history.csv：真实训练与逐epoch反馈。verification.json：逐预测回放。','', '![模型比较](plots/model_comparison_A01.png)','', '![学习曲线](plots/learning_curves.png)','', '![迁移诊断](plots/transfer_differences.png)']
 (ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
 print('REPORT_COMPLETE',len(details),replay,flush=True)
if __name__=='__main__':main()
