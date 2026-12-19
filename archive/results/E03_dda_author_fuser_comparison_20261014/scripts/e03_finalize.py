from e03_run import *
assert json.loads((ROOT/'analysis_summary.json').read_text())['status']=='COMPLETE'
ids,folds,early,X,outer=data();y=ids.label.to_numpy(int);bases=ids.base_id.to_numpy()
reloadchecks=[]
for name,kind,seed in specs():
    xx=X[:,:1] if kind=='B0_LR' else X[:,:2] if kind=='BJ' else X
    if kind.endswith('_raw'):continue
    for of in range(5):
        p=ROOT/'tasks'/f'{name}_outer{of}';r=json.loads((p/'result.json').read_text())
        pred=read(p/'outer_predictions.csv').set_index('id')
        if kind=='MLP':
            ck=torch.load(p/'outer_model.pt',map_location='cpu');sc=joblib.load(p/'outer_model.scaler.joblib');net=network(ck['meta']['params']['width']);net.load_state_dict(ck['state_dict']);net.eval()
            with torch.no_grad():ss=net(torch.tensor(sc.transform(xx),dtype=torch.float32)).flatten().numpy()
        else:
            ck=joblib.load(p/'outer_model.joblib');sc=ck['scaler'];mod=ck['model'];zz=sc.transform(xx);ss=mod.predict_proba(zz)[:,1] if kind=='RF' else mod.decision_function(zz)
        assert np.allclose(sc.mean_,xx[outer!=of].mean(axis=0),rtol=0,atol=1e-10)
        mask=outer==of;delta=float(np.max(np.abs(ss[mask]-pred.loc[ids.id[mask],'score'].to_numpy())))
        assert delta<1e-6,(name,of,delta)
        inn=np.array([int(folds.loc[b,'inner_fold_outer_'+str(of)]) if outer[i]!=of else -1 for i,b in enumerate(bases)])
        allpred=read(p/'inner_grid_predictions.csv.gz')
        for inf in range(4):
            ci=r['selected_config'];stem=p/f'config{ci}_inner{inf}';tr=(outer!=of)&(inn!=inf);va=(outer!=of)&(inn==inf)
            if kind=='MLP':
                sc2=joblib.load(str(stem)+'.scaler.joblib');ck2=torch.load(str(stem)+'.pt',map_location='cpu');net2=network(ck2['meta']['params']['width']);net2.load_state_dict(ck2['state_dict']);net2.eval()
                with torch.no_grad():s2=net2(torch.tensor(sc2.transform(xx),dtype=torch.float32)).flatten().numpy()
                role=early[(early.outer_fold==of)&(early.inner_fold==inf)].set_index('base_id').role
                fitmask=tr&np.array([role.get(b)=='fit' for b in bases]);psc=joblib.load(p/f'config{ci}_inner{inf}_probe.scaler.joblib')
                assert np.allclose(psc.mean_,xx[fitmask].mean(axis=0),rtol=0,atol=1e-10)
            else:
                ck2=joblib.load(str(stem)+'.joblib');sc2=ck2['scaler'];mod2=ck2['model'];z2=sc2.transform(xx);s2=mod2.predict_proba(z2)[:,1] if kind=='RF' else mod2.decision_function(z2)
            assert np.allclose(sc2.mean_,xx[tr].mean(axis=0),rtol=0,atol=1e-10)
            ip=allpred[(allpred.config_index==ci)&(allpred.inner_fold==inf)].set_index('id')
            d2=float(np.max(np.abs(s2[va]-ip.loc[ids.id[va],'score'].to_numpy())))
            assert d2<1e-6,(name,of,inf,d2)
        reloadchecks.append({'method':name,'outer_fold':of,'outer_score_max_abs_reload_difference':delta,'all_selected_inner_models_reproduce_predictions':True,'outer_inner_and_probe_scalers_fit_only_on_training':True})
dump(ROOT/'model_reload_validation.json',{'status':'PASSED','outer_models_checked':len(reloadchecks),'selected_inner_models_checked':len(reloadchecks)*4,'checks':reloadchecks})
metrics=read(ROOT/'metrics.csv');delta=read(ROOT/'paired_deltas.csv');means=read(ROOT/'seed_mean_paired_deltas.csv');summary=json.loads((ROOT/'training_summary.json').read_text());analysis=json.loads((ROOT/'analysis_summary.json').read_text());repro=json.loads((ROOT/'E01_reproduction_check.json').read_text());costs=read(ROOT/'costs.csv');seedsummary=read(ROOT/'seed_summary.csv');fits=json.loads((ROOT/'fit_details.json').read_text());sat=read(ROOT/'mlp_saturation_checks.csv')
def fmt(v):return f'{v:.6f}'
def table(df,columns,formats=None):
    formats=formats or {};lines=['| '+' | '.join(columns)+' |','| '+' | '.join(['---']*len(columns))+' |']
    for _,r in df.iterrows():lines.append('| '+' | '.join(formats.get(c,str)(r[c]) for c in columns)+' |')
    return '\n'.join(lines)
maincols=['method','SD2.1_AUC','SD3.5_AUC','FLUX.1_AUC','macro_AUC','worst_AUC','fold_mean_macro_AUC','FP','FPR','recall','balanced_accuracy']
mm=metrics.copy();mm['FP']=mm.FP.astype(int)
lines=['# E03：固定 GJ/BJR 输入的 LR、RF、小 MLP 对照','',
'日期：2026-10-14（Asia/Shanghai）。状态：E03 完成，全部融合训练、统计和模型重载验证在 compute.example.invalid（researcher）执行；仅开发证据。',
'', '## 结论', '']
for kind in ['RF','MLP']:
    row=means[(means.candidate==kind+'_seed_mean')&(means.reference=='GJ_fixed_LR')&(means.metric=='macro_AUC')].iloc[0]
    fr=seedsummary[(seedsummary.model==kind)&(seedsummary.metric=='macro_AUC')].iloc[0]
    fd=seedsummary[(seedsummary.model==kind)&(seedsummary.metric=='fold_mean_macro_AUC')].iloc[0]
    lines.append(f"{kind} 三 seed 宏 OOF AUC 均值 {fr['mean']:.6f}，范围 [{fr['min']:.6f}, {fr['max']:.6f}]；相对固定 LR 的均值 Δ={row.delta:+.6f}，内容组配对 95% 区间 [{row.low:+.6f}, {row.high:+.6f}]。折均宏 AUC 均值 {fd['mean']:.6f}。")
    lines.append('')
linear=metrics[metrics.method=='LR_tuned'].iloc[0];fixed=metrics[metrics.method=='GJ_fixed_LR'].iloc[0]
lines.append(f'调参 LR 宏 AUC={linear.macro_AUC:.6f}，固定 C=1 LR={fixed.macro_AUC:.6f}。')
lr_delta=delta[(delta.candidate=='LR_tuned')&(delta.reference=='GJ_fixed_LR')&(delta.metric=='macro_AUC')].iloc[0]
lines += ['',f'调参 LR−固定 LR 的 Δ={lr_delta.delta:+.6f}，95% 区间 [{lr_delta.low:+.6f}, {lr_delta.high:+.6f}]。本轮 RF 未显示优于 LR；MLP 的平均排序和 bAcc 有小幅开发增益，但相对两种 LR 的配对宏 AUC 区间均跨零，优势尚不明确。按冻结规则继续保留固定 C=1 LR 主线，完整保存 MLP 作为开发观察，不能宣布非线性有效。']
stability=[]
for kind in ['RF','MLP']:
    eligible=True
    for seed in SEEDS:
        name=f'{kind}_seed{seed}';rr=metrics[metrics.method==name].iloc[0]
        dd=delta[(delta.candidate==name)&(delta.reference=='GJ_fixed_LR')&(delta.metric=='macro_AUC')].iloc[0]
        dc=delta[(delta.candidate==name)&(delta.reference=='LR_tuned')&(delta.metric=='macro_AUC')].iloc[0]
        min_gj=min(rr[g+'_AUC']-fixed[g+'_AUC'] for g in FAMILIES)
        bj=metrics[metrics.method=='BJ'].iloc[0];min_bj=min(rr[g+'_AUC']-bj[g+'_AUC'] for g in FAMILIES)
        stable=min_gj>=-.01 and min_bj>=-.01
        eligible=eligible and dd.low>0 and dc.low>0 and stable
        stability.append({'method':name,'min_generator_delta_vs_fixed_LR':min_gj,'min_generator_delta_vs_BJ':min_bj,'stable_at_minus_0_01':stable,'macro_delta_vs_fixed_LR':dd.delta,'macro_CI_low_vs_fixed_LR':dd.low,'macro_CI_high_vs_fixed_LR':dd.high,'macro_CI_low_vs_tuned_LR':dc.low,'Real_FP':int(rr.FP),'FPR':rr.FPR,'note':'intervals and stability are descriptive frozen-protocol checks; no model retuning'})
    lines += ['', f"{kind} 的三个 seed {'均呈现相对固定及调参 LR 的正向宏 AUC 区间，并通过最差家族 −0.01 稳定性检查，可登记为后续独立确认候选；仍须保留误报与成本约束' if eligible else '未同时满足相对固定及调参 LR 的三 seed 正向宏 AUC 区间和最差家族稳定性，当前证据不支持替换 LR 主线'}。"]
pd.DataFrame(stability).to_csv(ROOT/'candidate_stability_checks.csv',index=False)
lines += ['', '以上比较完整保留各 seed、最差生成器、误报和跨折尺度。入围判断采用冻结的宏 AUC、最差组相对 BJ/GJ 不低于 −0.01、误报与成本约束；不能用训练 AUC 提高宣布非线性有效，差异不明确优先 LR。报告不启动 E02 或任何后续实验。','', '## 冻结执行与复现核验','',
'共同 2,257 图 / 2,010 base ID；Real/SD2.1/SD3.5/FLUX.1=569/561/560/567。采用 E00-v1-aligned，按字符串读 ID/base ID并按 (id,branch) 键 pivot；只取 x/J80/J80R21，固定 [z_x,z_J80−z_x,z_J80R21−z_J80]。B0_raw 为 aligned 原图，Full_B0_raw 单列全图视野。没有额外 R21 项、GR/G4、embedding、扩数据、q 搜索、图像生成、逆 sigmoid 或旧外部评估池。',
'', '缓存、checkpoint、preprocess、共同折、早停文件的 SHA256 全部通过核验，标签、ID、分支覆盖、唯一键及 finite 值检查通过。E01 frozen_E00 缺少早停 CSV，从 E00 原归档按冻结哈希复制到 E03，未修改 E00/E01。完整文件均已读取并验证每个早停划分恰好覆盖对应内层训练内容。',
'',f"固定 LR 与 E01 的逐图 score 最大绝对差 {repro['max_absolute_score_difference']:.3g}，仅浮点舍入，逐图阈值判定完全一致；宏 OOF AUC={repro['macro_AUC']:.12f}，折均宏 AUC={repro['fold_mean_macro_AUC']:.12f}。",'',
'## 选择、早停与校准','',
'共用冻结 5 外折/4 内折。每个训练部分独立拟合 StandardScaler，LR/RF balanced，MLP 使用同等 n/(2*n_class) 类别加权 BCE；不另调 Fake 家族权重。LR C={0.1,1,10}；RF 300 树，depth={3,6}×leaf={10,30}，禁用 OOB；MLP width={16,32}×weight_decay={1e-4,1e-2}。RF/MLP seed={20261014,20261015,20261016} 全报，不挑最好 seed。网格配置数 LR3/RF4/MLP4，不声称完全等搜索预算。',
'', '内层选参目标为四内折逐生成器宏 AUC 的均值，相等时取网格首项。MLP 单隐层 ReLU、单输出、Adam lr=0.001、batch=64、最多 500 epochs、patience=30、min_delta=0；按显式内容早停文件，在 fit 部分拟合 Scaler，用早停集加权 BCE 选 epoch。随后丢弃探测模型，在完整内层训练部分从头拟合 Scaler/模型。外层 epoch 来自选定配置的四内折 epoch 中位数，半整数向上取整。外折标签不参与 epoch、参数或阈值选择。所有 probe/refit 历史、权重和 Scaler 均已保存。',
'', '实际 score：B0=缓存 detector raw logit；LR=decision_function；RF=Fake predict_proba；MLP=未过 sigmoid 的单输出融合分数（不是 detector logit）。训练、校准和外层验证保持相同定义，同时存概率。每外折仅用已选配置的内层折外 Real，按满足经验 FP≤floor(0.05*n_real) 的最低次序统计量定阈值，判定 score>threshold。阈值来源、样本和 FP 计数见 thresholds.csv。',
'', '未保存可用于部署的全开发重拟合；交付外层和全部内层模型。无独立校准或新盲测，阈值为开发阈值，不能保证未来测试 FPR；569 张 Real 不足以可靠控制 1% 尾部。','', '## 外层开发成绩','',table(mm,maincols,{c:fmt for c in maincols if c not in ['method','FP']}),'',
'逐组召回、最差生成器、Real FPR Wilson 95% 区间和折最小宏 AUC 均见 metrics.csv。共享 Real 只计 569 张。','', '## 配对区间、seed 与错误转移','',
'2,000 次 base-ID 整组成对 bootstrap，seed=20261014；每轮所有模型共用抽样，三个家族共用 Real multiplicities。bootstrap_content_draws.npz 保留实际抽样。区间仅估计固定 OOF 预测的内容抽样不确定性，不含模型重训不确定性。seed 均值为三个 seed 指标的平均，不是集成预测，seed 不是独立测试图。','',
table(delta[(delta.metric=='macro_AUC')&delta.reference.isin(['GJ_fixed_LR','LR_tuned','BJ'])],['candidate','reference','delta','low','high'],{c:fmt for c in ['delta','low','high']}),'',
'逐生成器/最差 AUC、FPR、召回和 bAcc 的全部配对差异及区间见 paired_deltas.csv；候选同时对固定 LR、调参 LR、B0_raw、B0_LR、BJ。error_transfers.csv/error_transfer_ids.csv 完整报告修正与新增错误及 ID，不据净修正替换主 AUC 目标。','', '## 泛化差距、收敛及尺度','',
table(metrics,['method','mean_train_validation_gap','fold_mean_macro_AUC','macro_AUC'],{c:fmt for c in ['mean_train_validation_gap','fold_mean_macro_AUC','macro_AUC']}),'',
'fold_metrics.csv 保留逐折训练/验证宏 AUC、差距及阈值效果；score_scale_checks.csv 保留每折内层校准/外层验证的真假分数分位、范围和阈值，避免仅依赖合并 OOF 排序。内层完整网格训练/验证差距见 inner_grid_metrics.csv。','',
table(sat,['method','pre_sigmoid_macro_AUC','float64_probability_macro_AUC','float32_probability_macro_AUC','float64_exact_one','float32_exact_one'],{c:fmt for c in ['pre_sigmoid_macro_AUC','float64_probability_macro_AUC','float32_probability_macro_AUC']}),'']
probes=[r for r in fits if r['phase']=='probe'];lines.append(f"MLP probe 共 {len(probes)} 次，提前停止 {sum(r['early_stopped'] for r in probes)} 次，到达 500 epoch {sum(r['epochs_executed']==500 for r in probes)} 次；选定 epoch 范围 {min(r['selected_epoch'] for r in probes)}–{max(r['selected_epoch'] for r in probes)}。选择 epoch 的早停 BCE 轨迹逐次保存为 *.history.csv。所有 LR 均在 max_iter=5000 前收敛；RF 为固定树数拟合。")
lines += ['', 'MLP 参数量为 width16=81、width32=161；LR 1/2/3 输入含截距分别为 2/3/4 参数。RF 不与 dense 参数量强行对应，报告 300 树的节点数与模型字节。','', '## 成本与验证','',f"训练阶段墙钟 {summary['wall_seconds']:.1f}s，统计阶段 {analysis['elapsed_seconds']:.1f}s；四 CPU worker、每 worker 单线程，无 GPU。detector 前向=0、VAE 调用=0、图像生成=0、失败=0，全部模型共享完整 2,257 图。",'']
for name in metrics.method:
    cc=costs[costs.method==name]
    lines.append(f"- {name}：含完整网格/早停/refit 的任务墙钟求和 {cc.task_wall_seconds.sum():.1f}s；外层 fit 求和 {cc.outer_fit_seconds.sum():.2f}s；worker 峰值 RSS 最大 {cc.peak_worker_RSS_MiB.max():.1f}MiB；五个外层模型及元数据字节 {int(cc.serialized_outer_model_bytes.sum())}。")
lines += ['', '任务墙钟求和因并行会大于全程墙钟；RSS 是该 worker 进程生命周期峰值，不是独立模型增量内存。costs.csv 存逐折成本。全部 50 个训练型外层模型、200 个选定内层模型重载验证通过，重算分数与存档吻合；外/内/MLP probe Scaler 的拟合均值核对通过。','', '## 交付与限制','',f'远端根：`{ROOT}`。',r'本地根：`D:\AIGC\results\E03_dda_author_fuser_comparison_20261014`。','',
'- 报告 REPORT.md、主表 metrics.csv、逐折 fold_metrics.csv。',
'- 外层逐图 outer_predictions.csv；选定内层逐图 inner_oof_predictions.csv.gz；完整网格内层逐图 tasks/*/inner_grid_predictions.csv.gz。',
'- 模型/Scaler：tasks/<method>_outer<fold>/outer_model*；全部内层 config*_inner*；MLP 早停 probe 与轨迹另存。',
'- 完整网格 inner_grid_metrics.csv；选参/epoch selected_parameters_epochs.json；校准 thresholds.csv；依赖 dependencies.json；冻结协议 frozen_E00/。',
'- 配对区间 paired_deltas.csv、seed_mean_paired_deltas.csv；seed_summary.csv；错误转移及 ID；尺度/饱和检查与 costs.csv。',
'- artifact_sha256.csv 为全部交付文件 SHA256 清单（排除自身、清单摘要文件和 Python bytecode）；清单摘要 artifact_manifest.json；本地 SYNC_VERIFICATION.json 记录同步核验。','',
'基础 detector 训练语料未知，不能声称整个系统训练未见。E01 已做像素/感知跨 base 筛查，但不能排除所有语义关系；E03不重做整个 E00 审计。结果只用于当前固定开发池的融合器比较。E03 到此停止。','']
(ROOT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
dump(ROOT/'completion.json',{'status':'COMPLETE','experiment':'E03','training_and_statistics_host':'compute.example.invalid','detector_forwards':0,'VAE_calls':0,'other_experiments_started':False,'model_reload_validation':'PASSED'})
# No stdout after manifest generation: finalized log bytes must remain stable.
rows=[]
for p in sorted(ROOT.rglob('*')):
    if p.is_file() and '__pycache__' not in p.parts and p.name not in ['artifact_sha256.csv','artifact_manifest.json','SYNC_VERIFICATION.json']:
        rows.append({'path':p.relative_to(ROOT).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)})
pd.DataFrame(rows).to_csv(ROOT/'artifact_sha256.csv',index=False)
dump(ROOT/'artifact_manifest.json',{'files':len(rows),'artifact_sha256_csv_sha256':sha(ROOT/'artifact_sha256.csv'),'exclusions':['artifact_sha256.csv (self reference)','artifact_manifest.json','SYNC_VERIFICATION.json (local transport receipt)','__pycache__'],'complete_delivery_manifest':True})
