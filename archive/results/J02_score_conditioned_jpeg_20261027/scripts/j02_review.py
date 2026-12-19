"""Render all pre-registered primary results without selecting a winning method."""
from j02_common import *
import numpy as np

def main():
    assert json.loads((ROOT/'result_verification.json').read_text())['status']=='PASSED'
    ms=csvread(ROOT/'operating_metrics.csv');ds=csvread(ROOT/'paired_differences.csv');fl=csvread(ROOT/'error_corrections.csv');sh=csvread(ROOT/'shrinkage_external.csv');mt=csvread(ROOT/'matched_response.csv');cv=csvread(ROOT/'matched_coverage.csv');ct=csvread(ROOT/'controlled_response.csv')
    scopes=[('AIGCDetectBenchmark','source','ALL','A01已见固定样本6800'),('GenImage','source','ALL','GenImage全部抽样1600，含1400重叠'),('GenImage','common_J90','ALL','GenImage统一追加Q90，含重叠'),('GenImage','source','biggan_imagenet','GenImage-BigGAN不重叠子集200'),('GenImage','common_J90','biggan_imagenet','BigGAN子集统一追加Q90')]
    def get(ds,co,de,me,g):return next(r for r in ms if r['dataset']==ds and r['condition']==co and r['detector']==de and r['method']==me and r['generator']==g and r['operating_point']=='dev_fpr5')
    def pct(x):return f'{float(x)*100:.2f}'
    def delta(ds0,co,de,g,k):
        r=next(r for r in ds if r['dataset']==ds0 and r['condition']==co and r['detector']==de and r['method']=='LR_zx_shape' and r['baseline']=='native_aligned' and r['generator']==g and r['metric']==k)
        return f"{float(r['point'])*100:+.2f} [{float(r['low'])*100:+.2f}, {float(r['high'])*100:+.2f}]"
    text=['# J02：JPEG轨迹是否提供原图分数之外的信息','日期：2026-10-27。状态：服务器计算、逐预测指标回放核验已完成；本报告保留正、负和覆盖不足结果。','## 本轮究竟做了什么','DDA、UnivFD、RINE整体冻结，NPR不纳入。复用J01开发2257图和A01固定6800图的6视图分数；另审计GenImage全部8生成器的固定1600图，生成source和统一追加Q90两种条件。每鉴伪器20800次新增前向，共62400；JPEG实际编码16000次。图像和推理失败均0。历史A01的17条处理失败不在J01抽样池，本轮没有补换它们。','这轮为低维线性机制诊断，没有训练新的模块A/B，也没有重训鉴伪器或调用VAE。不能把它当作5万训练图的主线实验或完整框架提升结论。','## 开发划分与训练反馈','内容组隔离：fit 1320图/1178组（338真、982假），validation 450图/401组（111真、339假），calibration 487图/431组（120真、367假）。全部模型和阈值先于GenImage推理冻结；验证只反馈，不选择超参或模型。','主要诊断LR_zx_shape使用原图z与5个固定轨迹量：初次Q95跳变、Q95到Q40漂移、Q80到Q40漂移、固定质量间隔的弯曲度、Q95到Q40总变差。另列LR_zx、shape-only、去仿射残余、原图加全部Δ。主方法预先指定，没有按测试成绩挑选。','scaler只拟合fit；LR使用fit类平衡的二元交叉熵和L2，C=1、L-BFGS、max_iter=2000、tol=1e-8、seed=20261027、全批次、线搜索学习率、无调度/epoch/早停/选模。截距不受L2惩罚；类权重N_fit/(2N_fit,c)。A/B可训练参数0，LR主诊断7个系数（含截距），另有fit侧scaler统计。仿射残余诊断还使用每q的a,b共10个fit侧回归参数。实际优化迭代、收敛、用时与各划分loss/完整指标见training_details.csv、development_metrics.csv；没有把迭代伪装为epoch。','## 操作点与原头baseline','以下表格为每方法在同一J02 calibration真图上校准经验FPR≤5%，严格score>t判假。0真/1假；分数越大越假；BACC=(TNR+TPR)/2。校准只有120真图，阈值不确定性较大，外部FPR不保证等于5%。固定概率0.5/logit0全部另存在operating_metrics.csv。','原生完整视野native_full另列在CSV，因旧开发池缺该视野完整缓存，采用R05独立校准侧2500真图的历史full阈值，其来源不同。公平的净纠错主比较是native_aligned：同一个完整冻结鉴伪器原分类头，只看与轨迹相同视野的原图。LR_zx是额外校准对照，不替代原头baseline。','## 完整主结果：ALL或预定BigGAN子集','以下率均为%，TN/FP/FN/TP为整数。每个scope中两方法使用完全相同有效图片。','|范围|鉴伪器|方法|AUC|ACC|BACC|TNR|TPR|FPR|precision|F1|TN|FP|FN|TP|','|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for ds0,co,g,title in scopes:
        for de in DETS:
            for me,label in [('native_aligned','原图原头'),('LR_zx_shape','原图+轨迹')]:
                r=get(ds0,co,de,me,g);text.append('|'+ '|'.join([title,de,label,*[pct(r[k]) for k in ['AUC','ACC','BACC','TNR','TPR','FPR','precision','F1']],*[r[k] for k in ['TN','FP','FN','TP']]])+'|')
    text+=['## 配对差值及净纠错','差值单位为百分点；区间为2000次共用内容组件bootstrap的95%区间，不含拟合/校准不确定性，多重比较未校正。macro为各生成器等权，ALL为样本汇总；BigGAN只有一个生成器。','|范围|鉴伪器|AUC差 [95%区间]|BACC差 [95%区间]|纠正原错误|新增错误|净纠正|','|---|---|---|---|---|---|---|']
    for ds0,co,g,title in scopes:
        for de in DETS:
            gg='MACRO' if g=='ALL' else g
            e=next(r for r in fl if r['dataset']==ds0 and r['condition']==co and r['detector']==de and r['method']=='LR_zx_shape' and r['baseline']=='native_aligned' and r['generator']==g and r['operating_point']=='dev_fpr5')
            text.append('|'+ '|'.join([title,de,delta(ds0,co,de,gg,'AUC'),delta(ds0,co,de,gg,'BACC'),e['corrected_total'],e['new_total'],e['net_corrected']])+'|')
    text+=['具体纠正FN/FP和新增FN/FP、相对LR_zx的差值、逐生成器及最差组全部保存在CSV；不能以总体改善覆盖某些生成器的退化。','## 收缩近似：Q40','a,b只在fit侧无标签拟合z40≈a*zx+b；以下R²在外部原始source条件ALL计算。R²是近似解释率，可为负，不等于因果贡献比例。','|数据集|鉴伪器|a|b|外部z40 R²|外部Δ40 R²|真图Δ>0比例%|假图Δ<0比例%|','|---|---|---|---|---|---|---|']
    for ds0 in ['AIGCDetectBenchmark','GenImage']:
        for de in DETS:
            rr=[r for r in sh if r['dataset']==ds0 and r['condition']=='source' and r['detector']==de and r['q']=='40' and r['generator']=='ALL'];a=next(r for r in rr if r['label']=='-1');real=next(r for r in rr if r['label']=='0');fake=next(r for r in rr if r['label']=='1')
            text.append('|'+ '|'.join([ds0,de,*[f"{float(a[k]):.4f}" for k in ['a','b','R2_logit','R2_delta']],pct(real['delta_positive_rate']),pct(fake['delta_negative_rate'])])+'|')
    text+=['全部q、分真假/生成器、开发拟合/验证/校准的拟合度在shrinkage_external.csv与shrinkage_development.csv；过原点拟合参数在shrinkage_fit.csv。这些结果只能判断简单仿射收缩是否为充分近似。','## 控制原图分数：A01匹配后的结果','每生成器1:1无放回匹配，原图logit距离≤fit标准差0.1倍；每行至少20对。数值为配对真假排序正确率，不是普通ROC AUC。方向仅由fit确定；同时列原图zx自身在配对中的排序率，防止忽略不完美匹配的残余差。','|鉴伪器|信号|配对数|响应排序率% [95%区间]|zx排序率%|相对zx差/百分点 [95%区间]|','|---|---|---|---|---|---|']
    for de in DETS:
        for signal in ['oriented_delta95','oriented_delta40','oriented_tail_drift','oriented_bend','oriented_affine_residual40']:
            rr=[r for r in mt if r['dataset']=='AIGCDetectBenchmark' and r['condition']=='source' and r['detector']==de and r['generator']=='ALL' and r['signal']==signal]
            if not rr:text.append(f'|{de}|{signal}|不足20对|不报告|不报告|不报告|');continue
            r=rr[0];text.append('|'+ '|'.join([de,signal,r['pairs'],f"{pct(r['paired_ordering_rate'])} [{pct(r['low'])},{pct(r['high'])}]",pct(r['zx_paired_ordering_rate']),f"{float(r['ordering_gain_vs_zx'])*100:+.2f} [{float(r['gain_low'])*100:+.2f},{float(r['gain_high'])*100:+.2f}]"])+'|')
    text+=['配对覆盖不足的生成器保留在matched_coverage.csv，不将有限共同支持推广到全体。配对仍有微小分数差，不能视为严格条件独立证明；更灵活的原图分数控制也未在本轮检验。','## 同编码等可观测属性控制','下表为A01中同时按zx二十分位、格式、量化表/采样、尺寸及纹理分箱且每层至少10真10假的共同支持。AUC为层内min(Nreal,Nfake)加权后对覆盖生成器等权；覆盖生成器不足17时不是全17宏平均。','|鉴伪器|方法|覆盖生成器/17|真/假条目|层内宏AUC%|','|---|---|---|---|---|']
    for de in DETS:
        for me in ['native_aligned','LR_zx_shape']:
            rs=[r for r in ct if r['dataset']=='AIGCDetectBenchmark' and r['condition']=='source' and r['detector']==de and r['method']==me and r['control']=='zx20_encoding_resolution_texture']
            text.append('|'+ '|'.join([de,me,str(len(rs)),f"{sum(int(r['covered_real']) for r in rs)}/{sum(int(r['covered_fake']) for r in rs)}",f"{np.mean([float(r['within_stratum_AUC']) for r in rs])*100:.2f}" if rs else '共同支持不足'])+'|')
    text+=['## 独立性和解释边界','GenImage样本实际1600个内容组件；与旧开发2257图及R05候选66001个可读审计条目未发现需排除的精确或所定义严格近重复。与A01全部可读清单152597条比对，1400张被标记重叠：除BigGAN外7个生成器各200张均重叠。剩余BigGAN 100真+100假可做一格无可检出A01重叠的迁移诊断；不等于证明所有语义重复或冻结鉴伪器预训练重叠均已排除。GenImage的总体结果与A01高度相关，不能算8个独立新确认。','统一追加Q90使本轮末次处理相同，不能恢复或统一未知既往压缩历史；同编码分层也只控制可观测属性。本轮没有用测试选择q、特征、模型、阈值或方向，未重新校准common_J90。','最初审计尝试因Python3.9没有int.bit_count而中止，尚未产生本轮新鉴伪器前向；兼容性修复保持采样规则、模型、特征和阈值不变，记录于implementation_amendments.json及失败状态快照。主结果来自修复后的完整审计与执行；不能把脚本错误计成图片自身损坏。','## 可复核文件','protocol.md、config.json、code_lock*.json、fit_freeze.json、sample_lock.json：时序与冻结。training_details.csv、development_metrics.csv：实际拟合与验证反馈。operating_metrics.csv：所有生成器、宏/汇总/最差、两个操作点及精确混淆矩阵。paired_differences.csv、error_corrections.csv、matched_response.csv、matched_coverage.csv、controlled_response.csv、audit_overlap_relations.csv：配对、条件化和范围。result_verification.json：逐预测重放与计数核验。','## 对应图','![原图分数与Q40响应](plots/zx_vs_delta40.png)','![预登记主诊断BACC对照](plots/primary_BACC_comparison.png)']
    import re
    rendered=re.sub(r'(?<=\|)\n\n(?=\|)','\n','\n\n'.join(text))
    (ROOT/'REVIEW.md').write_text(rendered+'\n',encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,3,figsize=(14,4.8),constrained_layout=True)
    selected=[scopes[0],scopes[3],scopes[4]]
    titles=['A01 seen sample (N=6800)','GenImage BigGAN disjoint (N=200)','BigGAN + common JPEG90 (N=200)']
    for ax,(ds0,co,g,_),title in zip(axs,selected,titles):
        xs=np.arange(3);a=[float(get(ds0,co,de,'native_aligned',g)['BACC'])*100 for de in DETS];b=[float(get(ds0,co,de,'LR_zx_shape',g)['BACC'])*100 for de in DETS]
        ax.bar(xs-.18,a,width=.36,label='Original head, same view',color='#537fa8');ax.bar(xs+.18,b,width=.36,label='Original score + trajectory',color='#d68c46')
        ax.set(xticks=xs,xticklabels=['DDA','UnivFD','RINE'],ylim=(0,100),ylabel='Balanced accuracy (%)',title=title);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
        for x0,v in zip(xs-.18,a):ax.text(x0,v+1,f'{v:.1f}',ha='center',fontsize=8)
        for x0,v in zip(xs+.18,b):ax.text(x0,v+1,f'{v:.1f}',ha='center',fontsize=8)
    axs[0].legend(fontsize=8,loc='lower left');fig.suptitle('Fixed development calibration rule; external FPR may differ. Exploratory linear probes.');fig.savefig(ROOT/'plots/primary_BACC_comparison.png',dpi=160);plt.close(fig)
    files=[p for p in ROOT.rglob('*') if p.is_file() and (p.suffix in ['.py','.json','.csv','.md','.joblib'] or p.parent.name=='plots' and p.suffix=='.png') and p.name not in ['artifact_sha256.csv','review_artifact_sha256.csv','status.json']]
    writecsv(ROOT/'review_artifact_sha256.csv',[dict(path=p.relative_to(ROOT).as_posix(),sha256=sha(p),bytes=p.stat().st_size) for p in sorted(files)])
    print('REVIEW_READY',len(files),flush=True)

if __name__=='__main__':main()
