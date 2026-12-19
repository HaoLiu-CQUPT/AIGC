from r00_train import *
def table(df,cols):
    rows=['| '+' | '.join(cols)+' |','| '+' | '.join(['---']*len(cols))+' |']
    for _,r in df.iterrows():rows.append('| '+' | '.join(f'{r[c]:.6f}' if isinstance(r[c],(float,np.floating)) else str(r[c]) for c in cols)+' |')
    return '\n'.join(rows)
def validate_models():
    ids,folds,early,H,outer=data();y=ids.label.to_numpy(int);bases=ids.base_id.to_numpy();checks=[]
    for name,v,seed in specs():
        hh=H[:,VARIANTS[v],:]
        for of in range(5):
            folder=ROOT/'tasks'/f'{name}_outer{of}';train=outer!=of;inn=np.array([int(folds.loc[b,'inner_fold_outer_'+str(of)]) if train[i] else -1 for i,b in enumerate(bases)])
            inner=read(folder/'inner_oof_predictions.csv.gz');result=json.loads((folder/'result.json').read_text());assert abs(threshold(inner.loc[inner.label==0,'score'].to_numpy())-result['threshold'])<1e-12
            assert result['epoch']==int(math.floor(np.median(result['inner_epochs'])+.5))
            for stem in ['outer_model']+[f'inner{i}_model' for i in range(4)]+[f'inner{i}_probe' for i in range(4)]:
                p=folder/stem
                if stem=='outer_model':tr=train
                else:
                    inf=int(stem[5]);tr=train&(inn!=inf)
                    if stem.endswith('probe'):
                        roles=early[(early.outer_fold==of)&(early.inner_fold==inf)].set_index('base_id').role;tr=tr&np.array([roles.get(b)=='fit' for b in bases])
                sc=joblib.load(str(p)+'.scaler.joblib');expected=hh[tr].reshape(-1,1024);assert np.allclose(sc.mean_,expected.mean(axis=0,dtype=np.float64),rtol=0,atol=1e-12)
                sc2=StandardScaler().fit(expected);assert np.array_equal(sc.scale_,sc2.scale_)
                obj=torch.load(str(p)+'.pt',map_location='cpu');model=ResponseModel();model.load_state_dict(obj['state_dict'],strict=True);model.eval();assert obj['meta']['train_images']==int(tr.sum()) and obj['meta']['seed']==seed and obj['meta']['parameter_count']==35425
                delta=0.;rd=0.
                if not stem.endswith('probe'):
                    reps=np.load(str(p)+'.responses.npz');assert np.array_equal(reps['id'],ids.id.to_numpy(str));assert reps['model_sha256'].item()==sha(str(p)+'.pt') and reps['scaler_sha256'].item()==sha(str(p)+'.scaler.joblib')
                    with torch.no_grad():ss,rr=model(torch.from_numpy(sc.transform(hh.reshape(-1,1024)).reshape(hh.shape).astype(np.float32)))
                    delta=float(np.max(abs(ss.numpy().astype(float)-reps['score'])));rd=float(np.max(abs(rr.numpy()-reps['r'])));assert delta==0 and rd==0
                    # Fusion sees only r; explicit rerun of the independent module.
                    with torch.no_grad():rs=model.fusion_mlp(torch.from_numpy(reps['r'])).flatten().numpy()
                    assert np.array_equal(rs,ss.numpy())
                    predicted=read(folder/'outer_predictions.csv') if stem=='outer_model' else inner[inner.inner_fold==int(stem[5])]
                    imap=pd.Series(ss.numpy(),index=ids.id);assert np.max(abs(imap.loc[predicted.id].to_numpy()-predicted.score.to_numpy()))<1e-12
                checks.append({'method':name,'outer_fold':of,'model':stem,'scaler_train_images':int(tr.sum()),'scaler_fit_verified':True,'strict_reload':True,'score_max_abs_difference':delta,'r_max_abs_difference':rd,'model_sha256':sha(str(p)+'.pt')})
    pd.DataFrame(checks).to_csv(ROOT/'model_reload_validation.csv',index=False)
    dump(ROOT/'model_reload_validation.json',{'status':'PASSED','models':len(checks),'probe_scalers':240,'inner_model_and_r_reloads':240,'outer_model_and_r_reloads':60,'max_score_difference':max(c['score_max_abs_difference'] for c in checks),'max_r_difference':max(c['r_max_abs_difference'] for c in checks)})
def report():
    metrics=read(ROOT/'metrics.csv');new=metrics[~metrics.method.str.startswith('HIST_')];hist=metrics[metrics.method.str.startswith('HIST_')];seeds=read(ROOT/'seed_summary.csv');ci=read(ROOT/'seed_mean_paired_deltas.csv');pc=read(ROOT/'paired_deltas.csv');cost=read(ROOT/'costs.csv');ext=json.loads((ROOT/'extraction_summary.json').read_text());train=json.loads((ROOT/'training_summary.json').read_text());analysis=json.loads((ROOT/'analysis_summary.json').read_text());smoke=json.loads((ROOT/'smoke_check.json').read_text());rows=[]
    for v in VARIANTS:
        m=new[new.method.str.startswith(v+'_seed')];a=seeds[(seeds.model==v)&(seeds.metric=='macro_AUC')].iloc[0];rows.append({'variant':v,'macro_mean':a['mean'],'macro_min':a['min'],'macro_max':a['max'],'worst_mean':m.worst_AUC.mean(),'FPR_mean':m.FPR.mean(),'recall_mean':m.recall.mean(),'bAcc_mean':m.balanced_accuracy.mean(),'train_validation_gap_mean':m.mean_train_validation_gap.mean()})
    selected=ci[(ci.candidate=='Full_response_seed_mean')&(ci.metric=='macro_AUC')]
    relevant=pc[pc.candidate.str.startswith('Full_response_seed')&(pc.metric=='macro_AUC')&(pc.reference.str.startswith(('X_control','JPEG_only','VAE_only')))]
    probes=json.loads((ROOT/'fit_details.json').read_text());pr=[p for p in probes if p['phase']=='probe'];eps=[p['selected_epoch'] for p in pr]
    causal=[]
    for ref in ['X_control','JPEG_only','VAE_only']:
        r=selected[selected.reference==ref].iloc[0];causal.append(f'Full_response 对 {ref} 的三 seed 宏 AUC 均值差为 {r.delta:+.6f}，95% 内容抽样区间 [{r.low:+.6f}, {r.high:+.6f}]。'+('本开发池排序改善的内容抽样区间为正。' if r.low>0 else '本开发池未形成明确正向排序优势。'))
    text=f'''# R00：可学习响应提取器 + 独立 MLP 融合

日期：2026-10-17（Asia/Shanghai）。状态：完成。所有特征提取、训练、统计及重载验证在 compute.example.invalid / researcher 执行；本地仅代码准备与同步。本轮只提供开发证据。

{' '.join(causal)} 这些消融反映训练流程对分支观测的利用，不把隐坐标或 AUC 差解释为独立因果机制。没有按成绩选层、配置、seed 或追加训练。

## 架构、冻结与输入核验

依据 V2；未执行 L00。固定作者 DDA strict load，checkpoint SHA256 `{CONFIG['checkpoint_sha256']}`，完整 state 与作者权重逐张量相等，LoRA 保留，DDA/LoRA/原分类头全部冻结。实际接口 return_feature=True 返回 (h,fc(h))，h 为最后归一化 CLS，即 base_model.fc 输入，1024 维。hook 验证 h 与分类头输入逐位一致，fc(h) 与同时返回 logit 一致，没有额外 backbone 前向。模型源码、DINOv2源码及初始化权重哈希、加载后每个 state tensor 哈希、实际层/池化契约分别保存在 dda_source/、model_source_sha256.csv、loaded_model_tensor_hashes.json、feature_contract.json。

共享 P=Linear(1024,32)+ReLU；E_J/E_R 各 Linear(64,16)+ReLU；r 拼接为32维。独立 fusion_mlp=Linear(32,16)+ReLU+Linear(16,1)，输入只允许 r。响应提取器34880参数，融合器545参数，总35425；所有四组同容量。历史三分数 MLP 只有81/161参数，且输入信息不同，不能把本轮差异归于非线性或比较成等容量。

四组 X_control=(hx,hx,hx)、JPEG_only=(hx,hJ,hx)、VAE_only=(hx,hx,hR)、Full_response=(hx,hJ,hR) 均从头训练，替换在全部 probe/训练/校准/验证阶段一致。没有手工比值/顺序/间隔，不强制旧五特征。r 由真假监督学习，可能同时编码内容/绝对表示；不同模型的第 k 维不能自动视作相同语义。

共同2257图/2010内容组，Real/SD2.1/SD3.5/FLUX.1=569/561/560/567。E00-v1-aligned、363 Real 的 E01 控制路径与哈希逐条核验，R21 全为现有 PNG，无后置JPEG。所有图像文件/官方预处理张量SHA256重核验，ID/base_id 按字符串与键关联；源文件、张量、模型、预处理和特征数组哈希由 feature_manifest.csv 关联。无可验证 embedding 缓存；只提取固定层。

smoke {smoke['unique_single_branch_forwards']} 次唯一单图分支前向，检查接口/1024维/finite/头输入/logit一致性，不计算 smoke 性能。所有6771条分支与E01逐图 logit 均满足预登记 atol=1e-4,rtol=1e-5，最大绝对差 {ext['max_E01_logit_abs_difference']:.9g}；完整差异见 feature_manifest.csv。实际唯一前向 {ext['unique_forward_inputs']}，预算6771；张量字节同一性节省 {ext['saved_by_tensor_equivalence']}。VAE=0，图像/JPEG生成=0，失败=0，全部方法同一有效集。

## 嵌套训练与阈值来源

沿用冻结5外折/4内折与显式内容组早停文件。Adam lr=.001, weight_decay=.01, batch64, max500, patience30, min_delta0，在任何本轮成绩之前冻结；没有网格。每个 probe/inner/outer 都从头联合拟合响应提取器与融合器，独立拟合共享 StandardScaler（只用其训练行实际使用的3路 embedding）。权重为训练部分 n/(2*n_class)，类别平衡BCE，无生成器加权；早停加权 BCE 用 fit 类权重并以早停权重和归一化。

丢弃 probe 后在完整内层训练重新拟合 Scaler/模型，固定所选 epoch；外层 epoch 为四个内层 epoch 中位数半整数向上，完整外层训练从头 refit。外折不选择模型、层、epoch 或阈值。共240 probe +240完整内层 refit +60外层 refit。probe 最佳 epoch 范围 {min(eps)}–{max(eps)}；{sum(p['early_stopped'] for p in pr)} /240 提前停止。全部历史、选epoch与来源保存。

score 为融合器 pre-sigmoid 输出，同时保存概率。每外折阈值只用其外层训练侧的4内折OOF Real，以 sort(real)[n-1-floor(.05*n)] 选择，严格 score>threshold；thresholds.csv 和内层逐图记录含来源/Real数/FP。实际外层FPR见下表；没有独立校准，不保证未来FPR，不作可靠1%尾部承诺。跨折分数量纲见 score_scale_checks.csv；合并OOF与折均均报。模型与Scaler全部540项核验，内外层300套模型/r重载逐位复核，独立融合器只读取保存的r仍重现分数。

## 三 seed 与四组主结果

{table(pd.DataFrame(rows),list(rows[0]))}

均值为3个seed指标的算术平均，不是集成预测，也不把seed视为独立测试图。全部seed如下：

{table(new,['method','SD2.1_AUC','SD3.5_AUC','FLUX.1_AUC','macro_AUC','worst_AUC','fold_mean_macro_AUC','FP','FPR','recall','balanced_accuracy'])}

FPR Wilson区间、各生成器召回、最小折宏AUC及训练验证差距在 metrics.csv；各折完整AUC/FPR/召回/bAcc在 fold_metrics.csv，内层差距在 inner_metrics.csv。

## 配对消融与历史独立对照

Full_response 三 seed 指标均值相对对照的宏AUC差及95%区间：

{table(selected,['candidate','reference','delta','low','high'])}

每seed消融配对：

{table(relevant,['candidate','reference','delta','low','high'])}

下表完全来自E01/E03既有OOF逐图分数及原阈值；未重做历史实验。HIST_E01_GR 也使用 R21 的分数级方案，GJ/BJR含生成侧JPEG；这些是独立历史对照，输入信息与容量不同。本轮不要求复现旧三分数融合成绩。

{table(hist,['method','macro_AUC','worst_AUC','fold_mean_macro_AUC','FP','FPR','recall','balanced_accuracy'])}

2000次base-ID整组成对bootstrap，直接复用E03冻结抽样矩阵，所有新旧模型共用抽样与Real multiplicities。逐生成器、宏、最差AUC、FPR、召回、bAcc的模型区间与配对差异见 metric_intervals.csv / paired_deltas.csv / seed_mean_paired_deltas.csv。区间仅是固定OOF预测的内容抽样不确定性，不含重训/跨实验选择不确定性，多个开发比较不形成独立确认。

error_transfers.csv / error_transfer_ids.csv 保留相对B0、BJ、GJ、调参LR、E01 GR、历史同seed MLP与同seed消融的修正/新增错误，分Real/SD2.1/SD3.5/FLUX.1报告；不能只用净修正替代AUC或忽略Real/SD2.1退化。

## 资源、交付与限制

提取墙钟 {ext['seconds']:.1f}s，GPU峰值allocated={ext['gpu_peak_allocated']/2**30:.3f}GiB / reserved={ext['gpu_peak_reserved']/2**30:.3f}GiB，device={ext['device']}。训练 {train['wall_seconds']:.1f}s，4 CPU worker 各1线程，训练GPU显存0；统计 {analysis['seconds']:.1f}s。逐折成本和生命周期峰值RSS在costs.csv，提取GPU快照及依赖在server_environment.json/dependencies.json；任务墙钟求和因并行可能大于总墙钟。

远端：`{ROOT}`。本地：`D:\\AIGC\\results\\{ROOT.name}`。

- protocol.md/config.json/protocol_lock.json/training_code_lock.json；frozen_E00/完整折与早停文件。
- features.npy/feature_manifest.csv/feature_contract.json/unique_forward_outputs.csv，全部图像/张量/模型/预处理来源哈希；E01控制清单副本。
- tasks/<variant>_seed<seed>_outer<fold>/：所有 inner*_probe、inner*_model、outer_model .pt/.scaler.joblib/.json/.history.csv；checkpoint 中 response_extractor 与 fusion_mlp 为明确独立模块。
- *.responses.npz 保存每套内/外模型对应全部ID、base ID、train/held_out角色、32维r、分数、模型/Scaler/缓存哈希；预测CSV含模型来源。仅使用各折held_out预测做OOF报告；不同模型r不混为统一坐标。
- 内外层预测、逐组/逐折指标、bootstrap抽样/统计、配对区间、错误转移、资源和重载验证；完整artifact_sha256.csv与摘要，SYNC_VERIFICATION.json为本地同步核验。

E00/E01/E03全部既有归档逐文件前后SHA256核验一致。原归档只读，不重复历史训练/评分，不触碰旧测试。当前无新盲测或独立校准，仅开发证据；DDA原训练语料未知，不能宣称整个系统训练未见。E01像素/感知审查不穷尽全部语义关系。未扩池、加q/残差、微调backbone、运行其他实验或全开发部署模型；R00完成后停止，后续扩展依据本轮消融另行决定。
'''
    (ROOT/'REPORT.md').write_text(text,encoding='utf-8')
def main():
    start=time.time();assert json.loads((ROOT/'analysis_summary.json').read_text())['status']=='COMPLETE';validate_models()
    before=read(ROOT/'historical_archive_before.csv');bad=[]
    for r in before.itertuples():
        if not Path(r.path).is_file() or sha(r.path)!=r.sha256:bad.append(r.path)
    assert not bad,bad;dump(ROOT/'historical_archive_readonly_validation.json',{'status':'PASSED','files':len(before),'changed':[],'note':'all pre-existing E00/E01/E03 files unchanged byte-for-byte; new user-independent files added elsewhere are not part of before inventory'})
    report();dump(ROOT/'completion.json',{'status':'COMPLETE','R00_only':True,'validation_seconds':time.time()-start,'historical_archives_unchanged':True,'new_test':False,'independent_calibration':False})
    excluded={'artifact_sha256.csv','artifact_manifest.json','SYNC_VERIFICATION.json','r00_finalize.py.log'};files=[]
    for p in sorted(ROOT.rglob('*')):
        if p.is_file() and '__pycache__' not in p.parts and p.name not in excluded:files.append({'path':p.relative_to(ROOT).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)})
    pd.DataFrame(files).to_csv(ROOT/'artifact_sha256.csv',index=False);dump(ROOT/'artifact_manifest.json',{'files':len(files),'bytes':sum(r['bytes'] for r in files),'manifest_sha256':sha(ROOT/'artifact_sha256.csv'),'excluded':sorted(excluded)+['__pycache__']})
if __name__=='__main__':main()
