import time
from common import *
assert load(ROOT/'analysis_summary.json')['status']=='COMPLETE'
assert load(ROOT/'validation.json')['passed'] is True
config=load(ROOT/'config.json');prep=load(ROOT/'prepare_summary.json');score=load(ROOT/'score_summary.json');analysis=load(ROOT/'analysis_summary.json');review=load(ROOT/'duplicate_review.json')
metrics={r['method']:r for r in analysis['metrics']};deltas=read(ROOT/'paired_delta_auc.csv');transfers=read(ROOT/'error_transfers.csv')
def delta(a,b,g='macro'):
 return next(r for r in deltas if r['candidate']==a and r['reference']==b and r['metric']==g+'_AUC')
def fmt(v):return f'{float(v):.4f}'
gr=delta('GR','GJ');g4=delta('G4','GJ');mingroup=min(float(delta('GR','GJ',g)['delta']) for g in ['SD2.1','SD3.5','FLUX.1'])
if float(gr['low'])>0 and mingroup>=-.01:
 conclusion='GR在本轮开发比较中有明确宏AUC增益且通过逐组稳定性线，可登记为作者DDA的入围候选；仍需另行安排复现权重确认。'
elif float(gr['low'])>0:
 conclusion='GR在本轮开发比较中有明确宏AUC增益，但未通过逐组ΔAUC≥−0.01的稳定性线，不能自动入围；保留GJ。'
elif float(gr['high'])<0:
 conclusion='GR在本轮开发比较中宏AUC明确下降，生成侧去掉JPEG未获支持；保留GJ。'
else:
 conclusion='GR相对GJ的开发宏AUC差异尚不明确，按冻结协议保留GJ；不据区间跨零调整方案。'
primary=['B0_raw','B0_LR','BJ','GJ','GR','G4'];sensitivity=['sigmoid_'+name for name in primary]
lines=['# E01：DDA作者权重，生成侧去掉JPEG','', '日期：2026-10-14（Asia/Shanghai）。状态：**E01完成，已同步关键结果；仅开发证据。**', '',conclusion,'',f"主比较GR−GJ：宏AUC Δ={fmt(gr['delta'])}，2,000次内容组配对bootstrap 95%区间 [{fmt(gr['low'])}, {fmt(gr['high'])}]。逐生成器最小Δ={fmt(mingroup)}；稳定性线为−0.01。",'', '## 1. 执行边界与冻结协议','',f"全部JPEG控制生成、像素/近重复检查、detector前向、融合训练及统计评估均在compute.example.invalid（researcher）完成；GPU为{score['device']} / {score['gpu_name']}。本地只准备实现和同步结果。采用E00-v1-aligned，共同2,257图、2,010个base ID，Real/SD2.1/SD3.5/FLUX.1=569/561/560/567。未重做E00；未重新VAE，未评分旧locked/EvalGEN/AIGC，未运行复现DDA或其他detector，未启动E02/E03/E10。",'',f"核验E00登记的9,028个现有分支字节SHA256、作者checkpoint和VAE权重/config及相关源文件哈希；现有R21和J80R21完全复用。363张Real按E00原坐标保存identity/crop-only PNG及J80(crop)，其余1,894图沿用现有像素并登记别名。JPEG固定q80、4:2:0、optimize=False、progressive=False。Pillow={config.get('Pillow',prep['Pillow'])}。无变换或前向失败，所有方法共同使用全2,257图。",'', '官方DDA入口保持EXIF转正、RGB、CenterCrop336、ToTensor、CLIP归一化。detector以float32/eval运行、不启用autocast，作者checkpoint strict load；不修改现有VAE posterior sample、seed、fp16、truncate或crop。实际输出raw=model(images)，sigmoid直接由该raw输出计算；没有逆sigmoid。融合线性分数单独命名score，未作为detector logit。','', '## 2. 训练前内容审查及共享缓存','',f"对full/aligned两视野完成尺寸+RGB decoded-pixel精确SHA256检查；跨base-ID精确关系={prep['exact_cross_base_relations']}。可执行近重复筛查对所有跨base-ID视野对进行pHash（≤8）或dHash（≤6）筛选，并计算64×64 RGB RMSE与局部灰度SSIM。候选视野对={prep['near_candidates_view_pairs']}，严格像素确认对={prep['strict_confirmed_view_pairs']}。审查登记：{review['summary']}。没有确认跨base-ID连通关系，保留E00原折和协议版本，未删除样本。这是像素/感知筛查，不能声称排除全部语义内容关系。",'',f"输入manifest共11,285条（四分支9,028+全图B0 2,257）；以官方预处理张量直接字节比较证明复用，证据在tensor_reuse_proof.csv和tensor_equivalence.csv。实际唯一单图单分支前向={score['forward_calls_single_image_branch']}，E00预算=9,218；不等价全图B0={prep['nonidentical_full_B0']}。smoke只检验strict load、有限值、覆盖和输入哈希，未计算smoke性能选方案；smoke输出纳入共享缓存，没有为凑预算重复前向。",'', '共享缓存每行保存id/base_id/group/label/branch/logit/sigmoid/文件哈希/decoded-pixel哈希/张量哈希/checkpoint哈希/preprocess哈希/reuse_source及协议版本。四分支x/J80/R21/J80R21各2,257图，ID覆盖100%。legacy-full-xJ未加入aligned主表，全图B0单独保存。','', '## 3. 固定同维模板对照','', 'BJR与GJ为完全相同的定义和结果，仅使用GJ一份拟合/记录。GJ=[z_x,z_J−z_x,z_JR−z_J]；GR=[z_x,z_J−z_x,z_R−z_J]，第三项称**未匹配参考差**，不能称纯VAE或matched响应。G4在GJ之外增加z_R−z_JR；它检验新增观测/维度，与三维替换结论分开。','', '所有LR固定StandardScaler+balanced L2 LR(C=1,liblinear,max_iter=5000,seed=20261014)。Scaler仅在相应训练部分拟合；使用E00共同5外折/4内折，base ID整组隔离。每外折阈值只用外层训练集的内折折外Real分数，目标5%，次序统计量阈值，严格score>threshold。没有使用外折标签、训练内分数或旧评估池定阈值。','', '下表AUC为合并外层逐图OOF的排序成绩；fold_metrics.csv另存各折和fold_mean_macro_AUC，避免混淆跨折分数尺度。全开发重拟合模型另存，其训练内成绩未用于本报告。','', '| 方法 | SD2.1 AUC | SD3.5 AUC | FLUX.1 AUC | 宏AUC | 最差AUC | Real FP/569（FPR） | 召回 | bAcc |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
def row(name):
 m=metrics[name];return f"| {name} | {fmt(m['SD2.1_AUC'])} | {fmt(m['SD3.5_AUC'])} | {fmt(m['FLUX.1_AUC'])} | {fmt(m['macro_AUC'])} | {fmt(m['worst_AUC'])} | {m['FP']}/569 ({float(m['FPR'])*100:.2f}%) | {fmt(m['recall'])} | {fmt(m['balanced_accuracy'])} |"
lines.extend(row(name) for name in primary)
lines+=['','| 方法 | 最差生成器 | 各外折宏AUC均值 |','|---|---|---:|']
for name in primary:lines.append(f"| {name} | {metrics[name]['worst_group']} | {fmt(metrics[name]['fold_mean_macro_AUC'])} |")
lines+=['','## 4. 配对差异、不确定性与错误转移','', 'COCO以base ID整组抽样，2,000次、seed=20261014；每轮所有模型共享抽样和Real权重。逐生成器均与同一Real池比较。区间为百分位95%区间；paired_delta_auc.csv保存所有预设对照，auc_intervals.csv保存各模型AUC区间。该bootstrap固定外层预测，未在每次抽样中重训融合器，估计的是当前OOF预测的内容抽样不确定性。','', '| 对照 | 指标 | ΔAUC | 95%区间 |','|---|---|---:|---|']
for a,b in [('GR','GJ'),('G4','GJ'),('GJ','BJ'),('GR','BJ'),('GR','B0_LR')]:
 for g in ['macro','SD2.1','SD3.5','FLUX.1']:
  d=delta(a,b,g);lines.append(f"| {a}−{b} | {g} | {fmt(d['delta'])} | [{fmt(d['low'])}, {fmt(d['high'])}] |")
lines+=['','| 错误转移 | 组 | 修正错误 | 新增错误 | 净修正 |','|---|---|---:|---:|---:|']
for r in transfers:
 if (r['candidate'],r['reference']) in [('GR','GJ'),('G4','GJ')]:lines.append(f"| {r['candidate']}−{r['reference']} | {r['group']} | {r['corrected_errors']} | {r['introduced_errors']} | {r['net_corrected']} |")
lines+=['','| 方法 | SD2.1召回 | SD3.5召回 | FLUX.1召回 | Real FPR Wilson 95%区间 |','|---|---:|---:|---:|---|']
for name in primary:
 m=metrics[name];lines.append(f"| {name} | {fmt(m['SD2.1_recall'])} | {fmt(m['SD3.5_recall'])} | {fmt(m['FLUX.1_recall'])} | [{fmt(m['FPR_wilson_low'])}, {fmt(m['FPR_wilson_high'])}] |")
lines+=['','5%是训练侧开发校准目标，外层实际FPR如上；没有核验通过的新盲测或独立校准集，不保证全量重拟合模型的测试FPR。569张Real不足以作可靠1%尾部控制承诺，本轮不以1%结果选方案。','', '## 5. 全图B0与尺度敏感性（独立附表）','', '全图B0只比较原图视野；其与aligned B0的差异是几何影响，不能归入去生成侧JPEG增益。原始logit保持正向Fake，无标签翻方向。','', '| 方法 | SD2.1 AUC | SD3.5 AUC | FLUX.1 AUC | 宏AUC | 最差AUC | Real FP/569（FPR） | 召回 | bAcc |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
lines.extend(row(name) for name in ['Full_B0_raw','Full_B0_LR'])
lines+=['', 'sigmoid敏感性使用本轮直接raw输出对应的torch.sigmoid存档，同一模板、折和固定LR；饱和可能形成并列，不能据此称logit总是最优。此附表未改变预登记raw-logit主比较。','', '| 方法 | SD2.1 AUC | SD3.5 AUC | FLUX.1 AUC | 宏AUC | 最差AUC | Real FP/569（FPR） | 召回 | bAcc |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
lines.extend(row(name) for name in sensitivity)
lines+=['','## 6. 成本、失败与交付','',f"VAE调用=0；JPEG新编码=363；identity/crop PNG各363。前向={score['forward_calls_single_image_branch']}，失败=0。准备={prep['elapsed_seconds']:.1f}s；模型加载={score['model_load_seconds']:.1f}s；smoke={score['smoke_seconds']:.1f}s；其余评分={score['remaining_score_seconds']:.1f}s；融合/统计={analysis['elapsed_seconds']:.1f}s。GPU峰值allocated={score['gpu_peak_allocated_bytes']/2**30:.2f}GiB、reserved={score['gpu_peak_reserved_bytes']/2**30:.2f}GiB。前向计数按唯一单图单分支输入，batch不是独立样本。脚本、依赖、折、模型、阈值来源、逐图外层/内层预测及错误ID均保留。",'', '远端根：`/srv/aigc/DDA_data/eval/results/E01_dda_author_no_generation_jpeg_20261014`。','本地根：`D:\\AIGC\\results\\E01_dda_author_no_generation_jpeg_20261014`。','',f"- 共享四分支缓存：`shared_raw_logits.csv`，SHA256 `{score['shared_cache_sha256']}`。",f"- 单独全图B0：`full_image_B0_logits.csv`，SHA256 `{score['full_B0_sha256']}`。",f"- 共同折：`frozen_E00/group_folds.csv`，SHA256 `{config['fold_sha256']}`。",f"- 作者checkpoint：`/srv/aigc/DDA_data/pretrained/dda/DDA_ckpt.pth`，SHA256 `{config['checkpoint_sha256']}`。",f"- 预处理登记：`preprocess.json`，SHA256 `{config['preprocess_sha256']}`。",'- 控制图像留在远端`controls/`，路径/哈希在同步的controls_manifest.csv；旧四分支图像仍引用原只读缓存。共享CSV在本地可直接用于融合/统计，图像路径为服务器绝对路径。','', 'E03可直接读取共享缓存的x/J80/J80R21构造固定BJR，无需detector前向；不得自动继承GR/G4。E02A可复用x/R21/q80两侧；其他q的Jq与JqR raw logit仍缺，每detector额外四q预算18,056次，额外q图片需按E00契约另行核验。复现DDA、NPR、UnivFD、RINE的本轮aligned/R21缺口仍未执行，E00缺失清单不能当作已完成。本轮到此停止，不自动执行任何后续实验。','']
summary_index=next(i for i,line in enumerate(lines) if line.startswith('## 1.'))
lines.insert(summary_index,f"G4宏AUC={fmt(metrics['G4']['macro_AUC'])}，相对GJ Δ={float(g4['delta']):.6f}，95%区间 [{float(g4['low']):.6f}, {float(g4['high']):.6f}]；本轮没有新增第四观测的宏AUC收益。GR−GJ主区间的精确值为[{float(gr['low']):.6f}, {float(gr['high']):.6f}]。")
lines.insert(summary_index+1,'')
stability_index=next(i for i,line in enumerate(lines) if line.startswith('## 4.'))
lines.insert(stability_index,f"GR替换使SD2.1略增，但SD3.5和FLUX.1下降；各组配对区间见下表。SD2.1的B0_raw AUC={fmt(metrics['B0_raw']['SD2.1_AUC'])}，GJ={fmt(metrics['GJ']['SD2.1_AUC'])}、GR={fmt(metrics['GR']['SD2.1_AUC'])}，保留该相对原图基线的退化。")
lines.insert(stability_index+1,'')
lines=[line.replace('。。','。') for line in lines]
cost_index=next(i for i,line in enumerate(lines) if line.startswith('VAE调用=0'))
lines.insert(cost_index+1,f"输入复用直接字节核验耗时={score['tensor_proof_seconds']:.1f}s；整个评分阶段（含字节核验、权重校验/加载及评分）={score['score_stage_seconds']:.1f}s。新增同一性证明涵盖Real_000000127270及Real_000000504389，见additional_tensor_equivalences.csv；这使实际前向比E00预算少2次。")
(ROOT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
remaining=[{'task':'E03 DDA author BJR fusion comparisons','detector_forward_missing':0,'note':'reuse x/J80/J80R21 from shared_raw_logits.csv; separate explicit task'}, {'task':'E02A DDA author q95/90/70/50','detector_forward_missing':18056,'note':'only q80 scored here; verify extra-q images first'}, {'task':'DDA reproduced E01','detector_forward_missing':9218,'note':'E00 budget; recheck tensor equivalence when authorized'}, {'task':'NPR/UnivFD/RINE','detector_forward_missing':'not executed','note':'refer E00 cache dependencies; no other detector scored'}]
dump(ROOT/'remaining_tasks.json',remaining)
dump(ROOT/'shared_cache_manifest.json',{'protocol':'E00-v1-aligned','remote_root':str(ROOT),'local_root':'D:\\AIGC\\results\\E01_dda_author_no_generation_jpeg_20261014','four_branch_cache':'shared_raw_logits.csv','sha256':score['shared_cache_sha256'],'rows':9028,'ids':2257,'base_groups':2010,'branch_counts':{'x':2257,'J80':2257,'R21':2257,'J80R21':2257},'checkpoint_sha256':config['checkpoint_sha256'],'preprocess_sha256':config['preprocess_sha256'],'group_folds_sha256':config['fold_sha256'],'E03_forward_missing':0,'E02A_additional_q_forward_missing':18056,'VAE_calls':0})
import write_cache_readme
files=[]
for p in sorted(ROOT.rglob('*')):
 if p.is_file() and '__pycache__' not in p.parts and p.name not in ['artifact_sha256.csv','finalize.log'] and not (p.parent==FROZEN and p.name=='artifact_sha256.csv'):
  files.append({'relative_path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size,'sha256':sha(p),'local_sync':not ('controls' in p.parts)})
write(ROOT/'artifact_sha256.csv',files)
print('FINALIZE_COMPLETE',sha(ROOT/'REPORT.md'),flush=True)
