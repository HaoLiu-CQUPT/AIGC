"""Reload every learned checkpoint, verify read-only archives, report and hash."""
from r01_train import *
import re
def table(df,cols):
    lines=['| '+' | '.join(cols)+' |','| '+' | '.join(['---']*len(cols))+' |']
    for _,r in df.iterrows():lines.append('| '+' | '.join(f'{r[c]:.6f}' if isinstance(r[c],(float,np.floating)) else str(r[c]) for c in cols)+' |')
    return '\n'.join(lines)
def reload_all():
    t=time.time();checks=[]
    for det in DETECTORS:
        ids,folds,early,H0,outer=data(det);dim=H0.shape[-1]
        for v in CONFIG['variants']:
            H=H0[:,CONFIG['variants'][v],:]
            for seed in SEEDS:
                for of in range(5):
                    folder=ROOT/'tasks'/det/f'{v}_seed{seed}_outer{of}'
                    outertrain=outer!=of;innerpred=read(folder/'inner_oof_predictions.csv.gz');result=json.loads((folder/'result.json').read_text())
                    assert set(innerpred.id)==set(ids.loc[outertrain,'id']) and not innerpred.id.duplicated().any()
                    assert abs(threshold(innerpred.loc[innerpred.label==0,'score'].to_numpy())-result['threshold'])<1e-12
                    assert result['epoch']==int(math.floor(np.median(result['inner_epochs'])+.5))
                    inn=np.array([int(folds.loc[b,'inner_fold_outer_'+str(of)]) if outertrain[i] else -1 for i,b in enumerate(ids.base_id)])
                    for p in sorted(folder.glob('*.pt')):
                        ck=torch.load(p,map_location='cpu');scaler=joblib.load(str(p)[:-3]+'.scaler.joblib');model=ResponseModel(dim);model.load_state_dict(ck['state_dict'],strict=True);model.eval();meta=ck['meta']
                        a=np.load(str(p)[:-3]+'.responses.npz',allow_pickle=False)
                        assert np.array_equal(a['id'],ids.id.to_numpy(str)) and np.array_equal(a['base_id'],ids.base_id.to_numpy(str))
                        assert a['model_sha256'].item()==sha(p) and a['scaler_sha256'].item()==sha(str(p)[:-3]+'.scaler.joblib')
                        assert a['feature_manifest_sha256'].item()==sha(ROOT/det/'feature_manifest.csv')
                        train=np.isin(a['role'],['train','fit']);expected=StandardScaler().fit(H[train].reshape(-1,dim))
                        if p.stem=='outer_model':expected_train=outertrain
                        else:
                            inf=int(p.stem[5]);expected_train=outertrain&(inn!=inf)
                            if p.stem.endswith('probe'):
                                roles=early[(early.outer_fold==of)&(early.inner_fold==inf)].set_index('base_id').role
                                expected_train=expected_train&np.array([roles.get(b)=='fit' for b in ids.base_id])
                        assert np.array_equal(train,expected_train)
                        assert np.array_equal(expected.mean_,scaler.mean_) and np.array_equal(expected.scale_,scaler.scale_)
                        xx=torch.from_numpy(scaler.transform(H.reshape(-1,dim)).reshape(H.shape).astype(np.float32))
                        with torch.no_grad():s,r=model(xx);s=s.numpy().astype(float);r=r.numpy()
                        assert np.array_equal(s,a['score']) and np.array_equal(r,a['r'])
                        with torch.no_grad():fusion_only=model.fusion_mlp(torch.from_numpy(a['r'])).flatten().numpy()
                        assert np.array_equal(fusion_only,s.astype(np.float32))
                        if not p.stem.endswith('probe'):
                            pp=read(folder/'outer_predictions.csv') if p.stem=='outer_model' else innerpred[innerpred.inner_fold==int(p.stem[5])]
                            smap=pd.Series(s,index=ids.id);assert np.max(abs(smap.loc[pp.id].to_numpy()-pp.score.to_numpy()))<1e-12
                        assert meta['parameter_count']==32*dim+2657
                        assert meta['selected_epoch']<=500 and meta['epochs_executed']<=500
                        checks.append({'detector':det,'model':str(p.relative_to(ROOT)),'model_sha256':sha(p),'scaler_training_only_exact':True,'score_max_abs_diff':float(abs(s-a['score']).max()),'response_max_abs_diff':float(abs(r-a['r']).max()),'parameter_count':meta['parameter_count']})
        print('RELOAD_PASSED',det,len(checks),flush=True)
    assert len(checks)==2025
    pd.DataFrame(checks).to_csv(ROOT/'model_reload_validation.csv',index=False)
    dump(ROOT/'model_reload_validation.json',{'status':'PASSED','models':len(checks),'all_score_and_r_bitwise_equal':True,'all_scalers_refit_match_training_only':True,'seconds':time.time()-t})
def history():
    before=read(ROOT/'historical_archive_before.csv');bad=[]
    for r in before.itertuples():
        if not Path(r.path).is_file() or sha(r.path)!=r.sha256:bad.append(r.path)
    statbefore=read(ROOT/'historical_stat_before.csv');statbad=[]
    for r in statbefore.itertuples():
        if not Path(r.path).exists():statbad.append(r.path);continue
        st=Path(r.path).stat()
        if st.st_size!=r.bytes or st.st_mtime_ns!=r.mtime_ns:statbad.append(r.path)
    sourcebad=[]
    for r in read(ROOT/'model_source_sha256.csv').itertuples():
        if sha(r.path)!=r.sha256:sourcebad.append(r.path)
    for r in read(ROOT/'verified_weight_hashes.csv').itertuples():
        if sha(r.path)!=r.sha256:sourcebad.append(r.path)
    dump(ROOT/'historical_archive_readonly_validation.json',{'status':'PASSED' if not bad and not statbad and not sourcebad else 'FAILED','full_SHA256_files_checked':len(before),'other_preexisting_files_stat_checked':len(statbefore),'original_source_files_checked':len(read(ROOT/'model_source_sha256.csv')),'SHA256_mismatches':bad,'stat_mismatches':statbad,'source_mismatches':sourcebad,'E00_original_remote_root':'absent; local original copied under R01/reference_E00; local source hashes retained in local_reference_provenance.json'})
    assert not bad and not statbad and not sourcebad
def report():
    metrics=read(ROOT/'metrics.csv');mean=read(ROOT/'seed_summary.csv');delta=read(ROOT/'seed_mean_paired_deltas.csv');lines=['# R01：三个鉴伪器上的旧五响应架构与可学习响应架构','', '日期：2026-10-17（Asia/Shanghai）。仅开发证据。所有图像/张量处理、训练、统计与重载验证在 compute.example.invalid / researcher 完成。','']
    previous=ROOT.parent/'R00_learned_response_mlp_20261017';previous_summary=read(previous/'seed_summary.csv');previous_macro=previous_summary[(previous_summary.model=='Full_response')&(previous_summary.metric=='macro_AUC')]['mean'].iloc[0]
    dump(ROOT/'R00_readonly_reference.json',{'experiment':'R00 DDA author, historical reference only','Full_response_three_seed_macro_AUC_mean':float(previous_macro),'seed_summary_sha256':sha(previous/'seed_summary.csv'),'REPORT_sha256':sha(previous/'REPORT.md'),'DDA_forwards_in_R01':0,'DDA_retraining_in_R01':0,'usage':'context only; not a cross-detector architecture increment or a replacement for six-input C_full'})
    def value(det,m,k):return float(mean[(mean.detector==det)&(mean.model==m)&(mean.metric==k)]['mean'].iloc[0])
    def drow(det,a,b,k):return delta[(delta.detector==det)&(delta.candidate==a)&(delta.reference==b)&(delta.metric==k)].iloc[0]
    def phrase(r):return f"{r['delta']:+.6f}，95%区间 [{r['low']:+.6f}, {r['high']:+.6f}]"
    for det,label in [('npr','NPR'),('univfd','UnivFD'),('rine4','RINE-4class')]:
        dr=drow(det,'Learned_R_full','Old_Cfull_R_tuned','macro_AUC');dj=drow(det,'Learned_JR_full','Old_Cfull_JR_tuned','macro_AUC');ds=drow(det,'Learned_R_full','Old_Cfull_JR_tuned','macro_AUC')
        judge=lambda r:'提升明确' if r.low>0 else ('退化明确' if r.high<0 else '差异尚不明确，区间包含0')
        lines += [f'**{label}：相同PNG参考下{judge(dr)}；相同JPEG80参考下{judge(dj)}。** 相同PNG参考时，新减旧宏AUC为 {phrase(dr)}；相同JPEG80参考时为 {phrase(dj)}。完整新旧系统（新R减旧JR）为 {phrase(ds)}。', '']
        sd_r=drow(det,'Learned_R_full','Old_Cfull_R_tuned','SD2.1_AUC');sd_j=drow(det,'Learned_JR_full','Old_Cfull_JR_tuned','SD2.1_AUC');sd_b=drow(det,'Learned_R_full','B0_raw','SD2.1_AUC')
        lines += [f'SD2.1单列：相同PNG新减旧 {phrase(sd_r)}；相同JPEG80新减旧 {phrase(sd_j)}；新完整R减原图raw基线 {phrase(sd_b)}。逐生成器结果不以宏AUC或净错误数代替。']
        for new,old,desc in [('Learned_R_full','Old_Cfull_R_tuned','相同PNG'),('Learned_JR_full','Old_Cfull_JR_tuned','相同JPEG80'),('Learned_R_full','Old_Cfull_JR_tuned','完整系统')]:
            fp0=value(det,old,'FP');fp1=value(det,new,'FP');f0=value(det,old,'FPR');f1=value(det,new,'FPR');r0=value(det,old,'recall');r1=value(det,new,'recall');b0=value(det,old,'balanced_accuracy');b1=value(det,new,'balanced_accuracy')
            trade='存在更多真实图误报与更高召回同时出现的代价' if f1>f0 and r1>r0 else ('误报更少且召回更高' if f1<=f0 and r1>=r0 else '召回和误报需结合下列数值判断')
            lines += [f'{desc}：{trade}。Real误报旧 {fp0:.2f}/569（{f0:.2%}）→新 {fp1:.2f}/569（{f1:.2%}），召回 {r0:.2%}→{r1:.2%}，bAcc {b0:.4f}→{b1:.4f}。新模型计数为三seed平均，非某个实体模型的整数FP。']
        va=drow(det,'Learned_R_full','Learned_JPEG_only','macro_AUC');vr=drow(det,'Learned_R_full','Learned_JPEG_only','recall');vf=drow(det,'Learned_R_full','Learned_JPEG_only','FPR')
        vae='有额外AUC收益' if va.low>0 else ('额外AUC收益尚不明确' if va.high>=0 else '加入VAE反而降低AUC')
        lines += [f'VAE在JPEG之外：{vae}，完整R减JPEG-only宏AUC {phrase(va)}；召回差 {phrase(vr)}；FPR差 {phrase(vf)}。']
        jp=drow(det,'Learned_R_full','Learned_JR_full','macro_AUC');jo=drow(det,'Old_Cfull_R_tuned','Old_Cfull_JR_tuned','macro_AUC')
        lines += [f'生成侧JPEG影响（R减JR，正值表示保留PNG更好）：可学习架构 {phrase(jp)}；旧调参C_full {phrase(jo)}。', '']
    lines += ['## 结果边界和机制判读','', '主对照使用本轮内层选C的六维Old_Cfull，固定C=1另列。旧模型五候选C，新模型一个冻结配置，搜索预算不同。相同三视图的新旧比较仍同时改变了h与s提供的信息和参数容量，不能把差值全部归因于MLP或响应学习本身。R_full减旧JR同时改变架构和参考处理，不能单因素归因。','', '消融均在训练、早停、内层校准和验证阶段一致替换，并从头训练；X_control同容量。完整模型减X/JPEG-only/VAE-only及单支减X的区间在下表和配对CSV。若X_control已很强，收益仍可能来自原图表征；r的坐标不是预定义独立物理证据。不同折/seed/model的r坐标不自动具有共同含义。','', '三个seed全部报告；seed均值是逐seed指标平均，绝非预测集成。2000次base-ID成组配对bootstrap复用R00/E03同一抽样矩阵并验证可信归档哈希和2010 base-ID顺序，所有检测器/方法/seed及共享Real multiplicities一致。区间仅包含固定OOF内容抽样，不含重训或开发选择不确定性；三个固定检测器不是检测器总体的随机样本。','', '阈值只用对应外层训练侧四内折OOF Real，目标5%，严格score>threshold。外层实际FPR可能更高或更低，不保证未来FPR。没有新盲测或独立校准，旧外部池未重评分。','', '## 完整逐检测器、方法、seed主表','']
    lines.insert(lines.index('## 完整逐检测器、方法、seed主表'),f'既有DDA作者权重R00仅作历史参考：Full_response三seed宏AUC均值 {previous_macro:.6f}。本轮DDA前向/重训为0，未运行复现DDA；不拿这项绝对AUC替代三个鉴伪器内部的新旧增量。来源及哈希见R00_readonly_reference.json。\n')
    cols=['method','seed','SD2.1_AUC','SD3.5_AUC','FLUX.1_AUC','macro_AUC','worst_AUC','fold_mean_macro_AUC','FP','FPR','FPR_wilson_low','FPR_wilson_high','SD2.1_recall','SD3.5_recall','FLUX.1_recall','recall','balanced_accuracy']
    for det in DETECTORS:lines += [f'### {det}', '',table(metrics[metrics.detector==det],cols),'']
    lines += ['## 三seed指标均值的主要配对区间','']
    selected=[]
    wanted=[('Learned_R_full','Old_Cfull_JR_tuned'),('Learned_R_full','Old_Cfull_R_tuned'),('Learned_JR_full','Old_Cfull_JR_tuned'),('Learned_R_full','Learned_JR_full'),('Learned_R_full','Learned_X_control'),('Learned_R_full','Learned_JPEG_only'),('Learned_R_full','Learned_VAE_only'),('Learned_JPEG_only','Learned_X_control'),('Learned_VAE_only','Learned_X_control'),('Old_Cfull_R_tuned','Old_Cfull_JR_tuned')]
    for det in DETECTORS:
        for a,b in wanted:
            for k in ['macro_AUC','worst_AUC','FPR','recall','balanced_accuracy']:selected.append(drow(det,a,b,k))
    lines += [table(pd.DataFrame(selected),['detector','candidate','reference','metric','delta','low','high']),'','逐seed、逐生成器、宏、最差AUC与FPR/召回/bAcc的所有预设比较，包括固定C、各自B0/BJ/GR/BJR，详见paired_deltas.csv和seed_mean_paired_deltas.csv；三固定检测器等权增量见three_detector_equal_mean_deltas.csv。','', '## 接口、训练、缓存及资源','']
    resource_rows=[]
    for det in DETECTORS:
        e=json.loads((ROOT/det/'extraction_summary.json').read_text());c=json.loads((ROOT/det/'feature_contract.json').read_text());resource_rows.append({'detector':det,'d':c['dimension'],'new_parameters':c['new_model_parameters'],'single_image_forwards':e['unique_forward_inputs'],'budget':9028,'extraction_seconds':e['wall_seconds'],'GPU_peak_allocated_GiB':e['GPU_peak_allocated_bytes']/2**30,'failures':e['failures']})
    lines += [table(pd.DataFrame(resource_rows),list(resource_rows[0])),'', '原图x来源均为JPEG；363张Real的同视野crop另存PNG不消除JPEG历史。R21为现有SD2.1 VAE PNG，JR为现有q80/4:2:0 JPEG；全部图像字节复用，不新编码。Old_Cfull_R的delta_T不称JPEG匹配VAE响应。','', '所有鉴伪器包含原分类头和聚合模块全部冻结。NPR原fc1前512维；UnivFD原fc前768维；RINE官方聚合1024维、完整非线性head前。完整源码、权重依赖、loaded-state逐tensor和原生池化契约均留档。预处理保持各自原入口，非统一DDA crop；RINE全float32显式登记，旧raw未认证等价，未用于补分。每次前向同时获取h/z/s，原完整头重放精确复现z；smoke纳入缓存。按张量逐字节同一性去重，四路总预算27084。VAE调用0，图像重编码0。','', '学习模块沿用R00：共享P(d→32)、两关系编码器64→16、独立MLP32→16→1。Adam lr=.001、weight_decay=.01、batch64、max500、patience30；共900 probe+900 inner refit+225 outer refit=2025拟合。Scaler和全部新模块每次从头拟合；显式内容组早停只选epoch，完整内层重拟合；外层epoch四内折中位数半整数向上。完整原始轨迹、类权重、拟合角色与epoch全部保存。','']
    ts=json.loads((ROOT/'training_summary.json').read_text());ls=json.loads((ROOT/'LR_summary.json').read_text());an=json.loads((ROOT/'analysis_summary.json').read_text())
    lines += [f"学习训练墙钟 {ts['wall_seconds']:.1f}s，4 CPU workers、每worker1线程；LR拟合 {ls['fits']} 次、墙钟 {ls['wall_seconds']:.1f}s；统计 {an['seconds']:.1f}s。各任务峰值RSS、epoch、参数量见costs.csv；GPU与磁盘/进程现场见server_environment.json，各鉴伪器extraction_summary.json保存提取显存和耗时。",'', '## 可复核交付','', '- config.json、protocol.md、完整原任务协议、protocol_lock.json及补充代码冻结记录；frozen_E00/为共同划分，reference_E00/保存本地原E00依据。', '- detector_sources/、model_source_sha256.csv、verified_weight_hashes.csv；每检测器preprocess/feature_contract/loaded_model_tensor_hashes、features.npy、feature_manifest.csv、smoke与张量去重证明。图像引用原只读缓存，不复制或重新生成。', '- tasks/<detector>/<variant>_seed<seed>_outer<fold>/保存全部probe/inner/outer .pt、Scaler、轨迹与32维r。checkpoint分开命名response_extractor和fusion_mlp模块；r同时保存模型/Scaler/缓存哈希、ID与角色。', '- score_models/保留旧C_full及独立分数基线的所有候选内层和外层模型、训练/验证预测、选C依据；LR_inner_grid.csv和old_feature_numeric_diagnostics.csv记录极端比值/饱和，不据此追调。', '- outer_predictions.csv.gz、inner_oof_predictions.csv.gz、thresholds.csv、fold_metrics.csv、metrics.csv、metric_intervals.csv、group_operating_metrics.csv、配对区间、bootstrap原抽样/指标、错误转移ID、score_scale_checks.csv、训练验证差距。', '- model_reload_validation.csv/json验证全部2025学习模型和训练部分Scaler精确重载；LR保存时逐模型重载。historical_archive_readonly_validation.json核验历史未变。artifact_sha256.csv是完整交付文件哈希清单（不含其自身及包含清单摘要的artifact_manifest.json）；本地SYNC_VERIFICATION.json核验同步。', '', f'远端：{ROOT}；本地：D:\\AIGC\\results\\{ROOT.name}。','', 'R01到此停止，不运行外部测试或后续实验。']
    (ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
def main():
    check_lock();assert json.loads((ROOT/'analysis_summary.json').read_text())['status']=='COMPLETE';reload_all();history();report()
    dump(ROOT/'completion.json',{'status':'COMPLETE','experiment':'R01','detectors':DETECTORS,'learned_fits':2025,'VAE_calls':0,'image_encoding_calls':0,'external_test_calls':0,'follow_on_experiments':False,'UTC':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())})
    dump(ROOT/'pipeline_status.json',{'status':'COMPLETE','completion':'completion.json','remaining':None})
    rows=[]
    for p in sorted(ROOT.rglob('*')):
        if p.is_file() and '__pycache__' not in p.parts and p.relative_to(ROOT).as_posix() not in ['artifact_sha256.csv','artifact_manifest.json','SYNC_VERIFICATION.json']:
            rows.append({'path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size,'sha256':sha(p)})
    pd.DataFrame(rows).to_csv(ROOT/'artifact_sha256.csv',index=False)
    dump(ROOT/'artifact_manifest.json',{'files':len(rows),'bytes':sum(r['bytes'] for r in rows),'manifest_sha256':sha(ROOT/'artifact_sha256.csv'),'excluded':['artifact_sha256.csv (self)','artifact_manifest.json (contains manifest digest)','SYNC_VERIFICATION.json (local delivery check)']})
    # Do not append to any log after its digest was captured.
if __name__=='__main__':main()
