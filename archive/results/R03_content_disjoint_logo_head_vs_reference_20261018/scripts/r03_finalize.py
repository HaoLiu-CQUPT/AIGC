from r03_train import *
from r03_analyze import KEYS,LEARNED
from concurrent.futures import ThreadPoolExecutor
def reload_models():
    t=time.time();checks=[];lrchecks=[];ledger=[];taskchecks=[]
    for target in FAMILIES:
        for det in DETECTORS:
            ids,folds,early,H0,outer=data(det);y=ids.label.to_numpy(int);dim=H0.shape[-1];xs=score_features(det,H0,ids);feature_digest=sha(SOURCE/det/'features.npy');config_digest=sha(ROOT/'config.json');code_digest=sha(ROOT/'scripts/r03_train.py')
            for of in range(5):
                train,test,inn,parts=split(ids,folds,early,outer,target,of)
                for v in LEARNED:
                    H=H0[:,CONFIG['variants'][v],:]
                    for seed in CONFIG['seeds']:
                        name=f'{v}_seed{seed}';folder=taskdir(target,det,name,of);result=json.loads((folder/'result.json').read_text());ip=read(folder/'inner_oof_predictions.csv.gz');pp=read(folder/'outer_predictions.csv')
                        assert set(ip.id)==set(ids.id[train]) and not ip.id.duplicated().any();assert set(pp.id)==set(ids.id[test]);assert threshold(ip.loc[ip.label==0,'score'].to_numpy())==result['threshold'];assert result['epoch']==int(math.floor(np.median(result['inner_epochs'])+.5))
                        assert result['target']==target and result['seed']==seed and result['detector']==det and result['outer_fold']==of
                        for path in sorted(folder.glob('*.pt')):
                            base=str(path)[:-3];meta=json.loads(Path(base+'.json').read_text());done=json.loads(Path(base+'.completed.json').read_text());assert done['status']=='COMPLETE' and done['model_sha256']==sha(path) and done['scaler_sha256']==sha(base+'.scaler.joblib') and done['prediction_sha256']==sha(base+'.predictions.npz')
                            a=np.load(base+'.predictions.npz',allow_pickle=False);ft=np.isin(a['role'],['train','fit']);assert np.array_equal(a['id'],ids.id.to_numpy(str)) and np.array_equal(a['base_id'],ids.base_id.to_numpy(str));assert a['model_sha256'].item()==sha(path)
                            if path.stem=='outer_model':expected_train=train
                            else:
                                inf=int(path.stem[5]);expected_train=parts[inf][0] if path.stem.endswith('probe') else parts[inf][2]
                                if path.stem.endswith('probe'):assert np.array_equal(a['role']=='early_stop',parts[inf][1])
                            assert np.array_equal(ft,expected_train);assert not (ids.group[ft]==target).any();assert set(ids.base_id[ft]).isdisjoint(ids.base_id[test])
                            for k,val in [('target',target),('detector',det),('seed',seed),('outer_fold',of),('variant',v)]:assert meta[k]==val
                            assert meta['config_sha256']==config_digest and meta['code_sha256']==code_digest and meta['features_sha256']==feature_digest
                            assert 1<=meta['selected_epoch']<=500 and 1<=meta['epochs_executed']<=500;ledger.append({'model':str(path.relative_to(ROOT)),'model_sha256':sha(path),'status':'COMPLETE',**meta})
                            if path.stem=='outer_model':
                                ck=torch.load(path,map_location='cpu',weights_only=False);scaler=joblib.load(base+'.scaler.joblib');expected_scaler=StandardScaler().fit(H[train].reshape(-1,dim));assert np.array_equal(expected_scaler.mean_,scaler.mean_) and np.array_equal(expected_scaler.scale_,scaler.scale_)
                                assert ck['meta']==meta and 'optimizer_state_dict' in ck and 'numpy_rng_state' in ck and 'torch_rng_state' in ck and 'last_state_dict' in ck and 'python_rng_state' in ck
                                m=Model(dim,v);m.load_state_dict(ck['state_dict'],strict=True);m.eval();xx=torch.from_numpy(scaler.transform(H.reshape(-1,dim)).reshape(H.shape).astype(np.float32))
                                with torch.no_grad():s,r=m(xx);s=s.numpy().astype(float);r=r.numpy()
                                assert np.array_equal(s,a['score']) and np.array_equal(r,a['r'])
                                smap=pd.Series(s,index=ids.id);diff=float(np.max(abs(smap.loc[pp.id].to_numpy()-pp.score.to_numpy())));assert diff<=CONFIG['reload']['csv_atol']
                                checks.append({'target':target,'detector':det,'variant':v,'seed':seed,'outer_fold':of,'model':str(path.relative_to(ROOT)),'model_sha256':sha(path),'binary_score_max_abs_diff':0,'representation_max_abs_diff':0,'CSV_max_abs_diff':diff,'scaler_training_only_exact':True,'training_target_excluded':True})
                        assert len(list(folder.glob('*.pt')))==9;taskchecks.append({'target':target,'detector':det,'method':name,'outer_fold':of,'fits':9,'threshold_verified':True,'status':'COMPLETE'})
                for name in ['Hx_LR','Old_Cfull_R_tuned','B0_raw']:
                    folder=taskdir(target,det,name,of,True);ip=read(folder/'inner_oof_predictions.csv.gz');pp=read(folder/'outer_predictions.csv');result=json.loads((folder/'result.json').read_text());assert set(ip.id)==set(ids.id[train]) and set(pp.id)==set(ids.id[test]);assert threshold(ip.loc[ip.label==0,'score'].to_numpy())==result['threshold']
                    if name=='B0_raw':assert len(list(folder.glob('*.joblib')))==0;continue
                    assert len(list(folder.glob('*.joblib')))==21;X=xs[name]
                    for path in sorted(folder.glob('*.joblib')):
                        meta=json.loads(Path(str(path)+'.json').read_text());a=np.load(str(path)+'.predictions.npz',allow_pickle=False);assert a['model_sha256'].item()==sha(path)==meta['model_sha256']
                        expected_train=train if path.stem=='outer_model' else parts[int(path.stem[-1])][2];assert np.array_equal(a['train_mask'],expected_train)
                        assert meta['target']==target and meta['detector']==det and meta['method']==name and meta['outer_fold']==of and meta['seed']==20261014;assert meta['config_sha256']==sha(ROOT/'config.json')
                        if path.stem=='outer_model':
                            m=joblib.load(path);scaler=StandardScaler().fit(X[train]);assert np.array_equal(scaler.mean_,m['scaler'].mean_) and np.array_equal(scaler.scale_,m['scaler'].scale_);s=m.decision_function(X);assert np.array_equal(s,a['score']);assert m['lr'].C==result['selected_C'];diff=float(np.max(abs(pd.Series(s,index=ids.id).loc[pp.id].to_numpy()-pp.score.to_numpy())));assert diff<=CONFIG['reload']['csv_atol'];lrchecks.append({'target':target,'detector':det,'method':name,'outer_fold':of,'model':str(path.relative_to(ROOT)),'binary_score_max_abs_diff':0,'CSV_max_abs_diff':diff,'scaler_training_only_exact':True,'training_target_excluded':True})
            print('RELOAD_COMPLETE',target,det,'MLP',len(checks),'LR',len(lrchecks),flush=True)
    assert len(checks)==810 and len(lrchecks)==90 and len(ledger)==7290 and len(taskchecks)==810
    pd.DataFrame(checks).to_csv(ROOT/'model_reload_validation.csv',index=False);pd.DataFrame(lrchecks).to_csv(ROOT/'LR_reload_validation.csv',index=False);pd.DataFrame(ledger).to_csv(ROOT/'completed_fit_tasks.csv',index=False);pd.DataFrame(taskchecks).to_csv(ROOT/'task_completion.csv',index=False)
    assert len(list((ROOT/'tasks').rglob('*.started.json')))==7290 and len(list((ROOT/'tasks').rglob('*.completed.json')))==7290;assert len(list((ROOT/'score_models').rglob('*.joblib')))==1890
    dump(ROOT/'model_reload_validation.json',{'status':'PASSED','MLP_outer_models_reloaded':810,'LR_outer_models_reloaded':90,'MLP_artifacts_and_training_roles_validated':7290,'LR_artifacts_and_training_roles_validated':1890,'binary_predictions_bitwise_equal':True,'CSV_atol':1e-12,'all_outer_scalers_training_only_exact':True,'seconds':time.time()-t,'claim_scope':'all outer models reloaded, inner/probe artifacts and roles audited; no claim all inner/probe predictions replayed'})
def history():
    rows=read(ROOT/'readonly_dependencies.csv')
    def verify(r):assert Path(r.path).is_file() and Path(r.path).stat().st_size==r.bytes and sha(r.path)==r.sha256,r.path
    with ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(verify,rows.itertuples()))
    dump(ROOT/'historical_archive_readonly_validation.json',{'status':'PASSED','files_SHA256_verified_before_and_after':len(rows),'mismatches':[],'source_image_and_weight_dependencies_included':True})
def table(df,cols):
    lines=['| '+' | '.join(cols)+' |','| '+' | '.join(['---']*len(cols))+' |']
    for _,r in df.iterrows():lines.append('| '+' | '.join(f'{r[c]:.6f}' if isinstance(r[c],(float,np.floating)) else str(r[c]) for c in cols)+' |')
    return '\n'.join(lines)
def report():
    m=read(ROOT/'metrics.csv');ss=read(ROOT/'seed_summary.csv');dd=read(ROOT/'seed_mean_paired_deltas.csv');lines=['# R03：参考增量能否超过强原图重适应，并迁移到融合训练未见的生成器','','2026-10-18（Asia/Shanghai）。全部计算在compute.example.invalid、researcher完成。以下先回答实际问题。三seed数值为指标平均，不是预测集成。','']
    def val(g,d,v,k):return float(ss[(ss.target==g)&(ss.detector==d)&(ss.model==v)&(ss.metric==k)]['mean'].item())
    def delta(g,d,a,b,k):return dd[(dd.target==g)&(dd.detector==d)&(dd.candidate==a)&(dd.reference==b)&(dd.metric==k)].iloc[0]
    def phrase(r):return f"{r['delta']:+.4f} [{r['low']:+.4f}, {r['high']:+.4f}]"
    def judge(r):return '改善，区间完全高于0' if r.low>0 else ('退化，区间完全低于0' if r.high<0 else '证据不足，区间跨0')
    core=[]
    for d,label in [('npr','NPR'),('univfd','UnivFD'),('rine4','RINE-4class')]:
        lines += [f'## {label}：逐个未见生成器回答','']
        for g in FAMILIES:
            hx=delta(g,d,'Hx_LR','B0_raw','AUC');rh=delta(g,d,'S_R','Hx_LR','AUC');rx=delta(g,d,'S_R','S_X','AUC');rd=delta(g,d,'S_R','D_R','AUC');rj=delta(g,d,'S_R','S_J','AUC');fp=delta(g,d,'S_R','Hx_LR','FPR');rec=delta(g,d,'S_R','Hx_LR','recall');ba=delta(g,d,'S_R','Hx_LR','balanced_accuracy')
            practical='参考同时超过强原图重适应和同结构原图控制。' if rh.low>0 and rx.low>0 else ('同结构参考增量存在，但实用优势尚未超过强原图重适应基线。' if rx.low>0 and rh.low<=0 else '当前不能证明参考同时超过强原图重适应和同结构原图控制。')
            structure='本任务支持专门响应结构优于拼接。' if rd.low>0 else ('专门响应结构退化，弱于拼接。' if rd.high<0 else '不能宣布专门响应结构必要。')
            lines += [f'**留出 {g}：{practical}**',f"原图重适应把AUC从 B0={val(g,d,'B0_raw','AUC'):.4f} 提到 Hx_LR={val(g,d,'Hx_LR','AUC'):.4f}，差 {phrase(hx)}（{judge(hx)}）。完整参考S_R={val(g,d,'S_R','AUC'):.4f}；S_R−Hx_LR {phrase(rh)}（{judge(rh)}）；S_R−S_X {phrase(rx)}（{judge(rx)}）。",f'S_R−D_R {phrase(rd)}（{judge(rd)}）；{structure} VAE在JPEG之外的增量S_R−S_J {phrase(rj)}（{judge(rj)}）。',f"真实图误报：Hx_LR {val(g,d,'Hx_LR','FP'):.2f}/569、{val(g,d,'Hx_LR','FPR'):.2%}；S_R {val(g,d,'S_R','FP'):.2f}/569、{val(g,d,'S_R','FPR'):.2%}。FPR差 {phrase(fp)}（{'点估计增加' if fp['delta']>0 else '点估计减少' if fp['delta']<0 else '点估计持平'}；{judge(fp)}；FPR正差表示误报更多）。召回差 {phrase(rec)}，bAcc差 {phrase(ba)}。",'']
            core.append({'detector':d,'held_out':g,'B0_AUC':val(g,d,'B0_raw','AUC'),'Hx_AUC':val(g,d,'Hx_LR','AUC'),'S_R_AUC':val(g,d,'S_R','AUC'),'S_R-Hx_95CI':phrase(rh),'S_R-S_X_95CI':phrase(rx),'S_R-D_R_95CI':phrase(rd),'Hx_FPR':val(g,d,'Hx_LR','FPR'),'S_R_FPR':val(g,d,'S_R','FPR')})
    lines += ['## 九项核心结果','','方括号为2000次base-ID配对bootstrap的95%区间。AUC越高越好，FPR越低越好。','',table(pd.DataFrame(core),list(core[0])),'','仅超过S_X不足以说明实用胜过强原图基线；Hx_LR是预登记竞争基线，未根据本轮外折成绩挑基线。CI跨0表示证据不足，不是证明完全无作用。没有把多个AUC差或比例当作独立因果贡献。','', '## 完整方法与各seed结果','','所有S/D模块、Scaler、LR和阈值均为本任务从头拟合；未复用历史模型、epoch、C、Scaler、阈值或预测。Hx_LR和旧六维LR各只有一套确定性结果，未复制为三个独立seed。FP三seed均值可为非整数，单seed计数和Wilson区间如下。','']
    cols=['method','seed','AUC','fold_mean_AUC','FP','FPR','FPR_wilson_low','FPR_wilson_high','TP','recall','balanced_accuracy']
    for g in FAMILIES:
        for d in DETECTORS:lines += [f'### 留出 {g} / {d}','',table(m[(m.target==g)&(m.detector==d)],cols),'']
    lines += ['## 三seed指标均值与全部预登记比较','','seed_summary.csv提供均值、最小/最大和seed间标准差；不集成预测。paired_deltas.csv提供每个seed的全部主要/次要比较及交互差，覆盖AUC、FPR、召回、bAcc。下表为指标均值的完整配对区间。交互差仅是描述性增量。','',table(dd,['target','detector','candidate','reference','metric','delta','low','high']),'','## 内容隔离、实际规模与校准','','完整池2257图/2010 base，不是每任务训练规模。合并测试逐键覆盖：Real+SD2.1=1130、Real+SD3.5=1129、Real+FLUX.1=1136。每层ID/base清单在isolation/，isolation_counts.csv列实际fit/stop/inner_val/outer_test数量与家族，isolation_assertions.csv保存360条层内两两base交集为0的断言。外层训练先隔离全部测试base，再排除目标家族；目标家族从未进入训练、早停、Scaler、选C/epoch或校准。','']
    counts=read(ROOT/'isolation_counts.csv');lines += [table(counts[counts.role.isin(['outer_train','outer_test'])&(counts.inner_fold==-1)],['target','outer_fold','role','images','bases','groups']),'','thresholds.csv及inner_oof_predictions.csv.gz保存每个模型/seed/任务/外折自己的四inner OOF Real来源及FP，5%目标、sort[n-1-floor(.05*n)]、严格score>threshold。B0由对应训练侧Real直接冻结分数重定阈值。实际outer FPR不保证相同，未借用outer/目标标签回调阈值。','', '## 跨折量纲、训练验证差距及错误','','合并OOF排序可能受跨折分数量纲影响；各折AUC/FP/Wilson/召回/bAcc在fold_metrics.csv。下表并列合并及折均值，不以合并值掩盖折内表现。train_validation_gap比较两个训练家族的训练AUC与未见目标测试AUC，混合了过拟合及家族变化；learned_inner_metrics.csv/LR_inner_grid.csv另保存同训练家族的内层训练验证差距。score_scale_checks.csv列各折校准及外测各家族分数分位数。','',table(m,['target','detector','method','AUC','fold_mean_AUC','fold_min_AUC','merged_minus_fold_mean_AUC','mean_train_validation_gap']),'','error_transfers.csv和error_transfer_ids.csv.gz保存全部预登记配对的错误修正/新增及ID，Real单列，不能用净错误数掩盖误报代价。','', '## 统计与研究边界','','2000次base-ID成组配对抽样逐字节复用可信R01/R00档案。先核验原始manifest及抽样SHA256，再读取object base ID，原2010顺序不变。每任务有效行按base multiplicities加权，缺席base为0；所有方法、检测器、seed和任务共享抽样及Real权重。bootstrap_task_validity.csv逐任务/抽样登记两类有效性，没有重抽。区间仅覆盖固定OOF内容抽样，不包含重训或选择不确定性，也未做多重比较校正。任务间重复Real/内容有相关性，未将任务当独立重复；未用检测器平均掩盖任何失败。三个固定检测器不是检测器总体随机样本。','','“未见”仅指融合训练未见生成器；基础鉴伪器预训练覆盖未知。内容按既有base ID隔离，跨base近重复未穷尽核验。这是已研究开发池上的迁移诊断，不是新外部盲测，不保证未来FPR。项目training free仅指原鉴伪器全部冻结；外挂模块使用开发标签监督训练，不能称完全无额外训练或无标签。PNG不代表源图没有JPEG历史。没有执行配对打乱实验，不能声称证明了特定配对响应机制。','', '## 参数、预算、保存与核验','','| detector | d | S参数 | D参数 | Hx_LR参数 | 旧LR参数 |','| --- | --- | --- | --- | --- | --- |','| NPR |512|19041|19063|513|7|','| UnivFD |768|27233|27255|769|7|','| RINE-4class |1024|35425|35447|1025|7|','','D比S多22参数，只能称近似容量。Hx_LR是实用竞争基线，非等容量架构对照。LR五C候选、MLP单固定配置，搜索预算不同。所有模块与Scaler每fit从头初始化。probe按显式fit/stop选epoch后丢弃；完整inner从头重训；outer epoch四内折中位数半整数向上。','']
    ts=json.loads((ROOT/'training_summary.json').read_text());ls=json.loads((ROOT/'LR_summary.json').read_text());an=json.loads((ROOT/'analysis_summary.json').read_text());rv=json.loads((ROOT/'model_reload_validation.json').read_text())
    lines += [f"正式MLP完整7290拟合：3240 probe+3240 inner refit+810 outer，墙钟{ts['wall_seconds']:.1f}s。LR完整1890拟合：1800候选inner+90 outer，每种945；墙钟{ls['wall_seconds']:.1f}s。smoke另计6个小任务、12次optimizer.step，batch64、只用首任务outer0/inner0允许fit行、无性能选型；状态保存在smoke/且未用于正式初始化。训练24 CPU workers，每worker一线程，GPU未用于训练；统计墙钟{an['seconds']:.1f}s。VAE调用0、图像编码0、新鉴伪器前向0。",'',f"保存全部7290个MLP的checkpoint/Scaler/Adam/模型末态/最佳态/NumPy和Torch及Python RNG/轨迹/epoch/角色与绑定预测，1890 LR及全部C选择与预测。远端逐一重载810个MLP outer和90个LR outer及Scaler，二进制完整形状预测逐位相等；CSV容差1e-12预先冻结。全部7290 MLP和1890 LR的文件哈希、训练角色、目标/seed/折/来源均审计。未宣称内层/探针预测全部重放。重载与审计耗时{rv['seconds']:.1f}s。中间r只保存outer、绑定具体模型/Scaler；不同折不共享坐标语义。",'','protocol_lock.json在smoke和本轮性能前冻结全部实现/输入依赖/资源/预算/主要比较/重载容差。启动与完成标记逐fit保存，未发生隐瞒重跑；故障若有见implementation_amendments.json。readonly_dependencies.csv为可解析绝对路径/长度/SHA256，含历史档案、图像、权重与源码。历史前后核验见historical_archive_readonly_validation.json；E00快照来源见E00_source_registration.json。R01大缓存不重复复制，按已验证只读依赖复用。','',f'远端：{ROOT}。本地：D:\\AIGC\\results\\{ROOT.name}。完整文件清单artifact_sha256.csv；本地同步及压缩包核验见SYNC_VERIFICATION.json。','','本轮仅R03。未执行配对打乱、其他参考条件、后续实验、独立校准或外部测试；完成交付后停止。']
    (ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');pd.DataFrame(core).to_csv(ROOT/'core_findings.csv',index=False)
def main():
    check_lock();reload_models();history();report()
    dump(ROOT/'completion.json',{'status':'COMPLETE','experiment':'R03','formal_MLP_fits':7290,'formal_LR_fits':1890,'smoke_tasks':6,'smoke_optimizer_steps':12,'MLP_outer_models_reloaded':810,'LR_outer_models_reloaded':90,'VAE_calls':0,'image_encoding_calls':0,'detector_forwards':0,'external_test_calls':0,'follow_on_experiments':False})
if __name__=='__main__':main()
