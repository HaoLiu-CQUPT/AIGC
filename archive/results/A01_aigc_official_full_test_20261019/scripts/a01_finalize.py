"""Finalize the completed offline stages; explicitly do not claim A01 test completion."""
import csv,shutil,time,os,platform
from a01_models import *

def table(frame,cols):
 lines=['| '+' | '.join(cols)+' |','| '+' | '.join(['---']*len(cols))+' |']
 for _,r in frame.iterrows():
  lines.append('| '+' | '.join(f'{r[k]:.6f}' if isinstance(r[k],(float,np.floating)) else str(r[k]) for k in cols)+' |')
 return '\n'.join(lines)

def main():
 started=time.time()
 assert os.uname().nodename=='YL3' and os.environ['USER']=='researcher'
 freeze=json.loads((ROOT/'model_freeze.json').read_text());assert freeze['status']=='PASSED'
 ts=json.loads((DEV/'training_summary.json').read_text());ls=json.loads((DEV/'LR_summary.json').read_text())
 assert ts['total_fits']==135 and ls['fits']==105
 # Archive authoritative interface/source/training evidence into this run, never write old roots.
 evidence=ROOT/'evidence';evidence.mkdir(exist_ok=True)
 for source in [R00,R01,R02,ROOT.parent/'R03_content_disjoint_logo_head_vs_reference_20261018',
                ROOT.parent/'E01_dda_author_no_generation_jpeg_20261014',ROOT.parent/'aigc_classic_20261010']:
  target=evidence/source.name;target.mkdir(exist_ok=True)
  for name in ['REPORT.md','protocol.md','config.json','feature_contract.json','model_reload_validation.json',
               'training_code_lock.json','protocol_lock.json','method_source_mapping.csv','fetch_summary.json',
               'SHARED_CACHE.md','reconstruction_weight_provenance.json','verified_weight_hashes.csv']:
   p=source/name
   if p.is_file():shutil.copy2(p,target/name)
  if (source/'scripts').is_dir():
   (target/'scripts').mkdir(exist_ok=True)
   for p in (source/'scripts').glob('*.py'):shutil.copy2(p,target/'scripts'/p.name)
  if source==R01:
   for det in ['npr','univfd','rine4']:
    (target/det).mkdir(exist_ok=True)
    for name in ['feature_contract.json','preprocess.json']:shutil.copy2(source/det/name,target/det/name)
 # Exact DEV completion table; this is not a benchmark result.
 results=[]
 for p in sorted((DEV/'tasks/dda').glob('*/result.json')):
  record=json.loads(p.read_text());assert record['epoch']==int(math.floor(np.median(record['inner_epochs'])+.5))
  results.append(record)
 results+=json.loads((DEV/'LR_results.json').read_text())
 metrics=pd.DataFrame([{k:r[k] for k in ['method','seed','outer_fold','SD2.1_AUC','SD3.5_AUC','FLUX.1_AUC','macro_AUC','threshold']} for r in results])
 metrics['pool']='original_DEV_outer_validation_only'
 metrics.to_csv(DEV/'outer_fold_development_metrics.csv',index=False)
 grouped=metrics.groupby(['method','seed'],as_index=False)[['SD2.1_AUC','SD3.5_AUC','FLUX.1_AUC','macro_AUC']].mean()
 grouped.to_csv(DEV/'seed_development_fold_metric_means.csv',index=False)
 pframes=[read(p) for p in sorted((DEV/'tasks/dda').glob('*/outer_predictions.csv'))]
 pframes.append(read(DEV/'score_outer_predictions.csv'))
 pd.concat(pframes,ignore_index=True).to_csv(DEV/'all_outer_predictions.csv.gz',index=False)
 # Recheck the entire audited read-only dependency scope after all training and replay.
 before=read(ROOT/'historical_before.csv');mismatches=[]
 shutil.copy2(ROOT/'historical_before.csv',ROOT/'readonly_dependencies.csv')
 for i,row in enumerate(before.itertuples()):
  p=Path(row.path)
  if not p.is_file() or p.stat().st_size!=row.bytes or sha(p)!=row.sha256:mismatches.append(row.path)
  if i%4000==0:print('HISTORY_POSTCHECK',i,len(before),flush=True)
 dump(ROOT/'historical_archive_readonly_validation.json',{'status':'PASSED' if not mismatches else 'FAILED',
  'files_rehashed_after':len(before),'mismatches':mismatches,'before_manifest_sha256':sha(ROOT/'historical_before.csv')})
 assert not mismatches
 dump(ROOT/'implementation_amendments.json',[{'stage':'initial preflight before any fit','issue':'E01 hash manifest uses relative_path while R00/R01/R02 use path',
  'fix':'read both explicit schemas','configuration_changed':False,'fits_before_fix':0,'test_performance_accessed':False},
  {'stage':'outer replay before test','issue':'LR binary equality initially failed because numeric libraries were imported before original one-thread environment was applied',
   'fix':'set OMP/MKL/OPENBLAS/NUMEXPR thread environment before importing numerical libraries, matching original training',
   'configuration_changed':False,'new_fits':0,'tolerance_changed':False,'final_binary_replay_exact':True},
  {'stage':'remote data access','issue':'DNS/HTTPS timeout and campus HTTP authentication redirect','effect':'complete official test unavailable; no test performance computed; no substitute subset used'}])
 dump(ROOT/'execution_costs.json',{'compute_host':'compute.example.invalid','new_DDA_neural_fits':135,'new_DDA_LR_fits':105,
  'new_DDA_neural_training_seconds':ts['wall_seconds'],'new_DDA_LR_training_seconds':ls['wall_seconds'],
  'model_reload_seconds':freeze['seconds'],'training_workers':4,'threads_per_training_worker':1,'training_device':'CPU',
  'new_test_VAE_calls':0,'new_test_JPEG_encodes':0,'new_test_detector_forwards':0,'new_test_scores':0,
  'new_test_bootstrap_replicates_executed':0,'bootstrap_replicates_preregistered':2000,
  'new_DDA_model_bytes':sum(p.stat().st_size for p in DEV.rglob('*') if p.is_file())})
 availability=json.loads((ROOT/'data_availability.json').read_text())
 catalog=read(ROOT/'model_catalog.csv')
 cm=catalog.groupby(['detector','method']).size().rename('outer_models').reset_index()
 cm['A01_test_images_scored']=0;cm['AUC/FPR/recall/ACC/bAcc/CI']='未执行：缺完整官方test'
 cm.to_csv(ROOT/'four_detector_execution_coverage.csv',index=False)
 # The report is complete about this attempt's scope, never a claim that the requested evaluation completed.
 lines=['# A01 执行报告：全量测试未完成（数据下载阻塞）','',
 '2026-10-19（Asia/Shanghai）。状态：**BLOCKED_DATA_DOWNLOAD；不能称完整test评估完成。**','',
 '目前无法回答四个鉴伪器在官方完整test上是否有效、是否超过Hx_LR、VAE是否有增量、响应结构是否必要或外部误报代价。这些外部指标均未计算。已实际完成缺失DDA开发对照、四检测器外挂模型重载、阈值核验及历史只读核验。','',
 '## 数据覆盖与具体阻碍','',
 '远端历史 `aigc_classic_20261010` 的 selection/fetch_summary/source_audit 和实际 source/test 记录为8个生成器各100 Real＋100 Fake，总1600图。原获取脚本以HTTP Range抽样，传输脚本也显式要求1600；没有完整归档SHA256证据。A01没有以该pilot代替完整test，也未在其上补做新框架外测。','',
 '本轮在服务器的DDA_data、用户home及扩展路径查找完整归档，详见test_archive_search.csv、expanded_data_search.json。没有找到可用的完整官方test。服务器DNS查询超时；ModelScope两个已解析IP及GitHub IP直连443也超时；HTTP请求返回302，指向gateway.example.invalid校园网认证页。证据见network_diagnostics.json、network_redirect_evidence.json。没有修改系统网络配置或使用他人任务。','',
 '官网README当前链接是ModelScope的test.zip形式页面，eval_config.py列16项，README另有SDXL扩充说明；这些不构成本轮完整目录核验。历史test_set.zip的36,422,769,596字节及声明SHA256仅为旧定位信息。本轮没有下载完整资源，不能确认test.zip与test_set.zip身份、版本、大小、目录或实际SHA256。','',
 '**缺失范围：当前官方完整test归档、全部生成器/子类别/Real/Fake的实际完整目录和全体合法图；精确总图数N、生成器总数与内容组件数尚未知。新test下载=0，外部评分=0；覆盖率分母未知，不伪造百分比。**','',
 '## 已实际执行的独立阶段','',
 f'全部训练、重载与哈希核验在compute.example.invalid。起始数据盘可用约873 GiB，GPU有其他用户进程；本轮只做CPU开发模型拟合，4 worker各1线程，未终止任何他人任务。','',
 f'历史依赖{len(before):,}个文件前后逐一SHA256一致，包括R00/R01/R02/E01模型和特征、既有DEV图像及相关权重/源码。清单为historical_before.csv；前后核验为historical_archive_readonly_validation.json。历史目录只读。','',
 '实查R02仅包含NPR/UnivFD/RINE，没有DDA的Hx_LR/D_R。本轮只在原2257图/2010内容组DEV的冻结DDA特征上补齐：D_R=60 probe＋60 inner refit＋15 outer=135次，Hx_LR=100内层C候选＋5outer=105次。三seed全保留；没有新增配置、额外seed或全DEV部署模型。','',
 f'D_R墙钟{ts["wall_seconds"]:.1f}s，Hx_LR墙钟{ls["wall_seconds"]:.1f}s。Adam .001、wd .01、batch64、max500、patience30，原5外/4内/显式内容早停、每fit自身Scaler；LR五C按原内层宏AUC选择。完整checkpoint、Adam/NumPy/Torch RNG状态、Scaler、轨迹、训练角色、内外层预测、选epoch/C及阈值均在dda_dev/。','',
 '本轮逐一重载320个实际outer外挂模型及Scaler，使用各自合法DEV完整形状输入复现二进制预测和响应/拼接激活，逐位相等。另重载全部240个新增DDA拟合模型（含20个已在outer核验中出现的模型），合计540个不同保存模型。每个Scaler由其合法fit行重拟合核验；每outer阈值均由自身四inner OOF Real恢复，容差1e-12，严格score>threshold。B0的20份开发折阈值也恢复核验。model_catalog.csv、outer_reload_validation.csv、dda_all_fit_reload_validation.csv、threshold_validation.csv、b0_threshold_catalog.csv和model_freeze.json为证据。','',
 '## 四个鉴伪器的外部执行覆盖','',table(cm,['detector','method','outer_models','A01_test_images_scored','AUC/FPR/recall/ACC/bAcc/CI']),'',
 'B0_raw_aligned与B0_raw_full的官方完整test基础前向均未执行；原头AUC和二值指标均缺失。NPR/UnivFD/RINE使用其原完整模型的固定头前接口（512/768/1024维），DDA作者权重为1024维且保留LoRA；本轮已核验历史权重/接口依赖，未把历史重载或DEV分数冒充新test前向。','',
 '## DDA开发对照补齐结果（仅原DEV，非A01测试成绩）','',
 '下表先对同seed五外折验证指标求均值。它只用于完整登记新增对照的开发产物；不与本轮不存在的完整test结果混淆，也不据此改框架或挑模型。全部seed和外折在dda_dev/outer_fold_development_metrics.csv。','',
 table(grouped,['method','seed','SD2.1_AUC','SD3.5_AUC','FLUX.1_AUC','macro_AUC']),'',
 '## 固定框架与尚未执行的评估','',
 '主输入固定同视野x/JPEG80/纯SD2.1 VAE PNG。冻结鉴伪器h经各模型自身Scaler、共享P(d→32)，两64→16关系编码器拼成r32，再由独立MLP32→16→1融合。S_X/S_J/S_V/S_R、Hx_LR、D_R及两种B0均保留。D_R是共享P后三路96→27→1，参数比S多22；不拿原logit替代h，不直接把三个logit叫响应特征。','',
 'VAE的ID种子、posterior sample、fp16、8倍数中心裁、uint8 truncate与JPEG80/420规则已登记；历史pilot使用round及后置JPEG的VAE分支不自动复用。尚未生成任何新test参考或h，N×预算待完整目录核验后冻结；没有先看部分TEST再补基线。','',
 '官方实际范围/稳定ID/内容组件/重叠与近重复筛查尚未建立；外部内容bootstrap预登记为2000次、seed20261019但实际执行0次。逐生成器和等权宏/最差/排除ProGAN宏的AUC、AP、ACC/bAcc、FPR/召回、配对差异区间、错误转移和示例全部待执行，不能从开发集或旧1600图填补。','',
 '最终主指标定义仍是每个冻结模型在同一外部test的指标，先5outer均值、再3seed均值；不是分数集成，也不把15模型当15倍独立样本。外部内容组件配对bootstrap共权，不复用COCO 2010组抽样。区间不含训练/校准/选择不确定性，未校正多重比较；5%只为开发目标，不保证外部FPR。','',
 '## 恢复入口与交付边界','',
 f'远端目录：`{ROOT}`。本地目录：`D:\\AIGC\\results\\{ROOT.name}`。','',
 '首先恢复服务器校园网/提供其可用代理，或给出完整官方test归档的服务器路径。之后从官方资源身份与完整范围核验阶段继续；保留已完成DDA模型与model_freeze，不重训、不更换阈值。当前准备代码覆盖审计、DEV补齐与重载；完整test数据构建、提取、评分和统计阶段尚未实现/运行，不能声称已有一键完成全流程。详见RESUME.md。','',
 '本轮阻塞交付包括完整新增DDA模型/Scaler及逐图内外层记录、历史只读依赖索引、四检测器模型/阈值清单、重载证据、实际网络失败证据、协议/代码/成本及PPT_SUMMARY.md。本地逐文件同步校验见SYNC_VERIFICATION.json。官方全集来源和指标缺失，所以这份是执行阻塞报告，不是完整A01性能报告。没有自动启动其他实验、调参、监控或定时重试。','']
 (ROOT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
 slides=['# A01 向老师汇报提纲（当前为受阻进度，尚无全量结果）','',
 '## 1. 想回答什么','',
 '加入JPEG和VAE参考后，鉴伪是否比只看原图更准？核心对手是强原图线性头，而不只是原来的分类头。还要看真实图会不会被多误判。','',
 '## 2. 方法是什么','',
 '同一图构造原图、JPEG80和纯SD2.1 VAE重建。四个鉴伪器分别冻结，读取分类头前的特征；小网络学习原图和参考之间的响应，再用独立MLP融合。保留原图控制、单参考和直接拼接。外挂模型在原DEV训练，测试时不重新学习。','',
 '## 3. 目前测试数据的真实情况','',
 '以前确实在服务器评估过AIGCDetectBenchmark，但现有归档是8个生成器各200图，共1600张pilot。它不是官方完整test。本次要求的完整归档尚未取得，总规模还不能可靠给出。服务器外网被校园网认证拦截，ModelScope HTTPS不可达。','',
 '## 4. 已经实际做完什么','',
 f'- 原DEV的DDA直接拼接对照135次拟合、原图LR对照105次拟合，全部保存。\n- 四个鉴伪器的320个outer外挂模型与Scaler重载通过，所有阈值来自各自开发侧。\n- {len(before):,}项历史依赖前后哈希一致。\n- 未用TEST训练、调阈值或挑seed。','',
 '## 5. 可以汇报的结果边界','',
 '四个鉴伪器在完整test上的AUC、检出率、误报率及区间均未产生。现在不能说参考有效、VAE有收益或结构必要。新增DDA的开发指标只列在附表，不当作外部泛化结果。没有合法的本轮test成功/失败示例可展示，不能拿旧图冒充。','',
 '## 6. 下一步卡在哪里','',
 '恢复服务器外网，或定位完整官方test归档。随后核验全部生成器、固定内容组件与预算，生成参考、提取四个冻结鉴伪器特征、评价所有固定模型、做2000次配对bootstrap并补齐示例和最终表。已完成模型直接复用，不再调参。','',
 '## 附：DDA开发对照，不能作为完整test结论','',table(grouped,['method','seed','SD2.1_AUC','SD3.5_AUC','FLUX.1_AUC','macro_AUC']),'']
 (ROOT/'PPT_SUMMARY.md').write_text('\n'.join(slides),encoding='utf-8')
 dump(ROOT/'completion.json',{'status':'BLOCKED_DATA_DOWNLOAD','requested_A01_complete':False,
  'completed_stages':['historical_hash_audit','DDA_DEV_missing_controls','all_outer_model_reload','own_inner_OOF_threshold_validation','history_postcheck'],
  'missing_stages':['complete_official_test_archive_and_inventory','test_ID_component_overlap_freeze','test_reference_images','four_detector_test_h_and_logits','all_model_test_scores','external_bootstrap_and_errors','test_case_images'],
  'test_entries_scored':0,'pilot_substituted':False,'new_DDA_fits':240,'outer_model_count':320,'follow_on_experiments':False})
 paths=[ROOT/'protocol.md',ROOT/'config.json']+list((ROOT/'scripts').glob('*.py'))
 dump(ROOT/'code_lock.json',{'before_any_test_performance':True,'test_performance_never_accessed':True,
  'files':{str(p.relative_to(ROOT)):sha(p) for p in paths}})
 # Hash all run artifacts after they are closed. finalizer log is added by the seal command after exit.
 print('BLOCKED_DELIVERY_PREPARED',time.time()-started,flush=True)

if __name__=='__main__':main()
