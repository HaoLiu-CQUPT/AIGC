"""Presentation/review only, after all J03 predictions were frozen; no model changes."""
import csv,json,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
R=Path('/srv/aigc/DDA_data/eval/results/J03_raw_jpeg_mlp_10k_20261101')
L='/srv/aigc/DDA_data/eval/results/J03_raw_jpeg_mlp_10k_20261101'
def read(p):
 with (R/p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def pick(rs,**kv):
 out=[r for r in rs if all(str(r.get(k))==str(v) for k,v in kv.items())];assert len(out)==1,(kv,len(out));return out[0]
def f(r,k):return float(r[k])
def pct(r,k):return f'{f(r,k)*100:.2f}'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
m=read('operating_metrics.csv');d=read('paired_differences.csv');s=read('seed_summary.csv');train=read('training_details.csv')
lines=['# J03：一万张训练、原始JPEG分数MLP实验解读','','实验已完成。按预先指定的主seed20261101，MLP在A01已见6800图上相对原图原头有收益；但MLP没有在每个鉴伪器上超过同输入LR，扩量也没有带来一致BACC改善。外部压缩条件下仍存在退化。','','## 实际做了什么','','每张图片独立生成Q95/90/80/60/40，取得原图与五档JPEG的六个原始判假分数。仅做训练侧逐坐标标准化，直接输入6→32→16→1 MLP（GELU，隐藏层dropout0.1，769参数），不手工计算跳变/漂移/弯曲/收缩残余。鉴伪器骨干、头、已有适配器整体冻结。每个鉴伪器训练一套，跨数据集固定使用；未调用VAE。','','训练10000张=5000真+5000假，5000内容组；验证5000张/2500组；校准5000张/2499组，内容组互斥。新增同来源1320张/660组嵌套对照，验证/校准不变。来源为既有审计DDA官方COCO-SD-2配对数据，假图主要为SD2.1重建，不代表多生成器扩量。J02旧1320来源/构成不同。','','同数据另训：只看原图分数MLP、原始六分数LR、J02手工六特征LR。LR为额外对照，主baseline始终是同一完整冻结鉴伪器的完整视野原图原分类头，另保留同视野原图对照。三个seed20261101/02/03全报告，20261101开跑前指定为主seed，不选最优seed。','','## 主seed：完整原图baseline与一万张MLP','','以下为A01已见6800图、ALL汇总，率为%。本批真假各3400、各生成器平衡，因此ACC=BACC。标签0真1假，高分判假，严格score>threshold；阈值仅用独立校准侧2500张真图按经验FPR≤5%规则确定。外部FPR不保证5%，固定概率0.5操作点另存CSV。','','**校准集与旧J02不同，因此本轮原图BACC也不同，不能把新旧表直接相减归因为换MLP或增加训练量。**','','|鉴伪器|方法|AUC|ACC/BACC|TNR|TPR|FPR|TN|FP|FN|TP|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for det in ['dda','univfd','rine4']:
 for method,label in [('native_full','原图原头'),('MLP_raw6','原始六分数MLP')]:
  kv=dict(dataset='AIGCDetectBenchmark',condition='source',detector=det,generator='ALL',method=method,operating_point='dev_fpr5')
  if method!='native_full':kv.update(size=10000,seed=20261101)
  r=pick(m,**kv);lines.append('|'+det+'|'+label+'|'+'|'.join(pct(r,k) for k in ['AUC','BACC','TNR','TPR','FPR'])+'|'+'|'.join(r[k] for k in ['TN','FP','FN','TP'])+'|')
lines+=['','三种鉴伪器在该主操作点均减少真图误报、提高假图检出；净少错DDA46张、UnivFD128张、RINE112张。BACC差95%配对区间分别为+0.68[+0.28,+1.10]、+1.88[+0.99,+2.86]、+1.65[+0.89,+2.39]个百分点。区间只含测试内容组件抽样不确定性，不含开发训练/校准不确定性，未校正多重比较。','','## 非线性是否比线性好','','同10000训练、同六个原始分数、同校准规则：','','|鉴伪器|原始六分数LR BACC|原始六分数MLP BACC|MLP-LR/百分点|LR AUC→MLP AUC|','|---|---:|---:|---:|---|']
for det in ['dda','univfd','rine4']:
 kv=dict(dataset='AIGCDetectBenchmark',condition='source',detector=det,generator='ALL',operating_point='dev_fpr5',size=10000,seed=20261101)
 a=pick(m,method='LR_raw6',**kv);b=pick(m,method='MLP_raw6',**kv)
 lines.append(f"|{det}|{pct(a,'BACC')}|{pct(b,'BACC')}|{(f(b,'BACC')-f(a,'BACC'))*100:+.2f}|{pct(a,'AUC')}→{pct(b,'AUC')}|")
lines+=['','DDA、RINE的MLP在当前阈值指标上更好；UnivFD的MLP比LR低2.00个百分点。RINE的MLP虽然BACC更高，AUC反而略低，所以不能称所有指标全面改善。手工特征LR的BACC为DDA83.43、UnivFD85.62、RINE89.01，同样不支持MLP一律胜出。','','只看原图分数的MLP BACC为83.85/81.51/87.78，接近原头；主六分数MLP相对它增加0.75/1.90/1.63个百分点，说明本批收益不只是这套单分数MLP校准的作用。','','## 一万张是否比1320张好','','两档为同来源嵌套，以下报告三个seed均值±样本标准差，仍是同一A01固定测试集。','','|鉴伪器|1320张：BACC均值±标准差|10000张：BACC均值±标准差|均值差/百分点|','|---|---:|---:|---:|']
for det in ['dda','univfd','rine4']:
 kv=dict(dataset='AIGCDetectBenchmark',condition='source',detector=det,generator='ALL',method='MLP_raw6')
 a=pick(s,size=1320,**kv);b=pick(s,size=10000,**kv)
 lines.append(f"|{det}|{pct(a,'BACC_mean')}±{pct(a,'BACC_std')}|{pct(b,'BACC_mean')}±{pct(b,'BACC_std')}|{(f(b,'BACC_mean')-f(a,'BACC_mean'))*100:+.2f}|")
lines+=['','DDA基本持平、UnivFD下降、RINE小幅增加，不能说扩量带来一致改善。三个种子不是重新抽样三份数据，标准差只反映本轮初始化/优化波动。','','## 宏平均与逐生成器退化','','ALL AUC混合不同生成器，MACRO AUC逐生成器等权，二者分开。','','|鉴伪器|原头MACRO AUC|MLP MACRO AUC|MACRO BACC 原头→MLP|17生成器BACC升/降/平|','|---|---:|---:|---|---|']
group_summary=[]
for det in ['dda','univfd','rine4']:
 a=pick(m,dataset='AIGCDetectBenchmark',condition='source',detector=det,generator='MACRO',method='native_full',operating_point='dev_fpr5');b=pick(m,dataset='AIGCDetectBenchmark',condition='source',detector=det,generator='MACRO',method='MLP_raw6',size=10000,seed=20261101,operating_point='dev_fpr5')
 changes=[r for r in d if r['dataset']=='AIGCDetectBenchmark' and r['condition']=='source' and r['detector']==det and r['size']=='10000' and r['method']=='MLP_raw6' and r['baseline']=='native_full' and r['metric']=='BACC' and r['generator'] not in ['ALL','MACRO']]
 up=sum(f(r,'point')>1e-12 for r in changes);down=sum(f(r,'point')<-1e-12 for r in changes);tie=len(changes)-up-down
 lines.append(f"|{det}|{pct(a,'AUC')}|{pct(b,'AUC')}|{pct(a,'BACC')}→{pct(b,'BACC')}|{up}/{down}/{tie}|")
 group_summary.append(dict(detector=det,up=up,down=down,tie=tie,degraded=[(r['generator'],f(r,'point')*100) for r in changes if f(r,'point')<-1e-12]))
lines+=['','各模型均有7个生成器退化，平均收益不代表逐生成器都改善。全部逐格差值、混淆矩阵和退化记录保留在CSV。','','## 换数据和压缩条件','','GenImage抽样1600张中1400与A01重叠，整体结果不能当新独立验证。BigGAN200张未检测到本轮定义的开发/A01精确或严格近重复，但这批已在J02看过，不能称新盲测。','','|BigGAN200条件|DDA原头→MLP BACC|UnivFD|RINE|','|---|---|---|---|','|原始条件|91.50→91.00|90.00→90.00|90.50→95.00|','|先追加Q90|89.00→89.50|86.50→76.50|88.00→94.50|','','RINE两条件三个seed的BACC均相同，分别净少错9/13张，主seed差95%配对区间分别[+1.24,+8.08]和[+2.88,+10.35]个百分点，是这个已见小子集的正向结果；不能推广成跨所有生成器稳定改善。UnivFD追加Q90后净多错20张。','','GenImage全部1600（含重叠）source的BACC为DDA91.44→91.81、UnivFD76.94→82.94、RINE90.44→90.75；先追加Q90后89.75→90.50、69.50→65.25、83.44→81.81，保留UnivFD/RINE退化。追加Q90不能消除未知的完整编码史。','','## 实际训练与学习曲线','','训练隐藏层及输出头，单一类别平衡BCEWithLogits，w_c=N/(2N_c)，本批平衡两类权重均1；无额外重建/JPEG/对比损失。AdamW lr0.001、weight_decay0.01、batch128，无调度；max300、patience25、min_delta1e-5，以独立DDA验证BCE选checkpoint，不并回验证/校准。训练CPU运行，鉴伪器推理在服务器GPU进行；所有科学计算均在服务器。','','|主seed主MLP|实际epoch/300|选中epoch|训练步数|训练秒|选中训练BCE|选中验证BCE|','|---|---:|---:|---:|---:|---:|---:|']
for det in ['dda','univfd','rine4']:
 r=pick(train,detector=det,size=10000,method='MLP_raw6',seed=20261101);h=read(f'tasks/{det}/10000_MLP_raw6_seed20261101/history.csv')[int(r['selected_epoch'])-1]
 lines.append(f"|{det}|{r['actual_epochs']}/300|{r['selected_epoch']}|{r['optimizer_steps']}|{float(r['seconds']):.2f}|{f(h,'train_BCE'):.5f}|{f(h,'validation_BCE'):.5f}|")
lines+=['','主模型训练/验证差距不大，不能仅凭外部退化断言过拟合。来源/生成器依赖和压缩史敏感性是待验证解释。本轮仅一套固定结构，结果不能代表所有MLP结构。','','## 完成与核验','','48/48模型拟合完成（36个MLP、12个LR），三个鉴伪器各20000开发图共同有效，新增图片处理失败0。成功主推理流程新增255168次前向，原图/Q80/full复用已校验缓存；初次DDA batch64回放因约0.000324浮点差中止，保留失败尝试，按原batch16重跑，未放宽容差。成功流程计数不包含首次失败尝试，日志与最初两个分片仍保留。','','逐外部预测回放3888行非宏指标通过，324行宏指标由各生成器等权汇总，全部4212指标行保留；另有16146差值行、5724纠错行。所有模型/阈值在本轮外部评测前冻结且哈希未变。历史R05/J02结果未修改。','','## 文件与图','','[完整技术报告]('+L+'/REPORT.md)；[全指标与混淆矩阵]('+L+'/operating_metrics.csv)；[配对差值]('+L+'/paired_differences.csv)；[三个seed汇总]('+L+'/seed_summary.csv)；[实际训练配置与记录]('+L+'/training_details.csv)。','','![模型对照]('+L+'/plots/model_comparison_A01.png)','','![学习曲线]('+L+'/plots/learning_curves.png)','','![迁移诊断]('+L+'/plots/transfer_differences_review.png)']
(R/'REVIEW_ZH.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
(R/'per_generator_change_summary.json').write_text(json.dumps(group_summary,ensure_ascii=False,indent=2),encoding='utf-8')
# Preserve the original plot; add margin for annotations in this review version.
font=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc');font_manager.fontManager.addfont(str(font));plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(font)).get_name(),'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False})
fig,axs=plt.subplots(1,3,figsize=(14,4.8),constrained_layout=True)
for ax,(ds,co,g,title) in zip(axs,[('AIGCDetectBenchmark','source','ALL','A01已见6800图'),('GenImage','source','biggan_imagenet','BigGAN已见200图：未发现A01重叠'),('GenImage','common_J90','biggan_imagenet','同一BigGAN先追加Q90')]):
 for i,det in enumerate(['dda','univfd','rine4']):
  r=pick(d,dataset=ds,condition=co,detector=det,size=10000,method='MLP_raw6',seed=20261101,baseline='native_full',generator=g,metric='BACC');v,lo,hi=[f(r,k)*100 for k in ['point','low','high']];ax.errorbar(i,v,yerr=[[v-lo],[hi-v]],fmt='o',ms=8,capsize=5,color=['#8895A7','#4B89AB','#336EA5'][i]);ax.annotate(f'{v:+.2f}',(i,v),xytext=(7,6),textcoords='offset points')
 ax.axhline(0,c='#7A8490',ls='--');ax.set(xlim=(-.35,2.6),title=title,xticks=range(3),xticklabels=['DDA','UnivFD','RINE'],ylabel='MLP相对原图原头BACC变化（百分点）');ax.grid(axis='y',alpha=.15)
fig.suptitle('主seed迁移诊断：95%内容组件配对区间；全部模型/阈值先于本轮外部评测冻结')
fig.savefig(R/'plots/transfer_differences_review.png',dpi=150);plt.close(fig)
# Independent macro-average replay, complementary to the pre-existing confusion check.
for r in [r for r in m if r['generator']=='MACRO']:
 ix=[q for q in m if all(q[k]==r[k] for k in ['dataset','condition','detector','key','operating_point']) and q['generator'] not in ['ALL','MACRO']]
 for k in ['AUC','ACC','BACC','TNR','TPR','FPR','precision','F1']:assert np.isclose(f(r,k),np.mean([f(q,k) for q in ix]),equal_nan=True,atol=1e-10)
provenance={'phase':'posthoc presentation/review only; no training/inference/threshold/model changes','source_hashes':{p:sha(R/p) for p in ['operating_metrics.csv','paired_differences.csv','seed_summary.csv','training_details.csv','development_freeze.json']},'macro_rows_replayed':sum(r['generator']=='MACRO' for r in m),'status':'PASSED'}
(R/'review_provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
print(json.dumps(provenance))
