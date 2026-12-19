from r02_train import *
import re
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
                        a=np.load(str(p)[:-3]+'.activations.npz',allow_pickle=False)
                        assert np.array_equal(a['id'],ids.id.to_numpy(str)) and np.array_equal(a['base_id'],ids.base_id.to_numpy(str))
                        assert a['model_sha256'].item()==sha(p) and a['scaler_sha256'].item()==sha(str(p)[:-3]+'.scaler.joblib')
                        assert a['feature_manifest_sha256'].item()==sha(SOURCE/det/'feature_manifest.csv')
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
                        with torch.no_grad():fusion_only=model.concat_mlp(torch.from_numpy(a['r'])).flatten().numpy()
                        assert np.array_equal(fusion_only,s.astype(np.float32))
                        if not p.stem.endswith('probe'):
                            pp=read(folder/'outer_predictions.csv') if p.stem=='outer_model' else innerpred[innerpred.inner_fold==int(p.stem[5])]
                            smap=pd.Series(s,index=ids.id);assert np.max(abs(smap.loc[pp.id].to_numpy()-pp.score.to_numpy()))<1e-12
                        assert meta['parameter_count']==32*dim+2679
                        assert meta['selected_epoch']<=500 and meta['epochs_executed']<=500
                        checks.append({'detector':det,'model':str(p.relative_to(ROOT)),'model_sha256':sha(p),'scaler_training_only_exact':True,'score_max_abs_diff':float(abs(s-a['score']).max()),'response_max_abs_diff':float(abs(r-a['r']).max()),'parameter_count':meta['parameter_count']})
        print('RELOAD_PASSED',det,len(checks),flush=True)
    assert len(checks)==810
    pd.DataFrame(checks).to_csv(ROOT/'model_reload_validation.csv',index=False)
    dump(ROOT/'model_reload_validation.json',{'status':'PASSED','models':len(checks),'all_score_and_r_bitwise_equal':True,'all_scalers_refit_match_training_only':True,'seconds':time.time()-t})

def table(df,cols):
    lines=['| '+' | '.join(cols)+' |','| '+' | '.join(['---']*len(cols))+' |']
    for _,r in df.iterrows():lines.append('| '+' | '.join(f'{r[c]:.6f}' if isinstance(r[c],(float,np.floating)) else str(r[c]) for c in cols)+' |')
    return '\n'.join(lines)
def validate_lr():
    checks=[]
    for det in DETECTORS:
        ids,folds,early,H,outer=data(det);X=H[:,0,:]
        for path in sorted((ROOT/'score_models'/det).rglob('*.joblib')):
            m=joblib.load(path);a=np.load(str(path)+'.predictions.npz',allow_pickle=False);ft=a['train_mask'];expected=StandardScaler().fit(X[ft]);assert np.array_equal(expected.mean_,m['scaler'].mean_) and np.array_equal(expected.scale_,m['scaler'].scale_)
            s=m.decision_function(X);assert np.array_equal(s,a['score']);assert a['model_sha256']==sha(path)
            of=int(path.parent.name[-1]);tr=outer!=of
            if path.stem=='outer_model':assert np.array_equal(ft,tr)
            else:
                inf=int(path.stem[-1]);inn=np.array([int(folds.loc[b,'inner_fold_outer_'+str(of)]) if tr[i] else -1 for i,b in enumerate(ids.base_id)]);assert np.array_equal(ft,tr&(inn!=inf))
            checks.append({'detector':det,'model':str(path.relative_to(ROOT)),'score_max_abs_diff':0,'training_only_scaler_exact':True})
    assert len(checks)==315;pd.DataFrame(checks).to_csv(ROOT/'LR_reload_validation.csv',index=False);dump(ROOT/'LR_reload_validation.json',{'status':'PASSED','models':315,'bitwise_equal':True})
def history():
    deps=read(ROOT/'readonly_dependencies.csv');bad=[]
    for r in deps.itertuples():
        if not Path(r.path).is_file() or sha(r.path)!=r.sha256:bad.append(r.path)
    dump(ROOT/'historical_archive_readonly_validation.json',{'status':'PASSED' if not bad else 'FAILED','SHA256_files_verified':len(deps),'mismatches':bad,'all_sources_readonly':True});assert not bad

def report():
    m=read(ROOT/'metrics.csv');ss=read(ROOT/'seed_summary.csv');delta=read(ROOT/'seed_mean_paired_deltas.csv');lines=['# R02：相同特征与近似容量下的架构归因','','2026-10-18（Asia/Shanghai）。全部计算：compute.example.invalid / researcher。仅固定开发集证据。','']
    def value(det,model,k):return float(ss[(ss.detector==det)&(ss.model==model)&(ss.metric==k)]['mean'].iloc[0])
    def dr(det,a,b,k):return delta[(delta.detector==det)&(delta.candidate==a)&(delta.reference==b)&(delta.metric==k)].iloc[0]
    def phrase(r):return f"{r['delta']:+.6f}，95%配对区间 [{r['low']:+.6f}, {r['high']:+.6f}]"
    def judge(r):return '响应结构优于直接拼接' if r.low>0 else ('响应结构弱于直接拼接' if r.high<0 else '现有开发证据不能确定结构优势')
    for det,label in [('npr','NPR'),('univfd','UnivFD'),('rine4','RINE-4class')]:
        p=dr(det,'S_R','D_R','macro_AUC');sx=dr(det,'S_R','S_X','macro_AUC');dx=dr(det,'D_R','D_X','macro_AUC');hx=dr(det,'Hx_LR','B0_raw','macro_AUC');bridge=dr(det,'S_R','Old_Cfull_R','macro_AUC');inter=dr(det,'interaction','zero','macro_AUC')
        h=value(det,'Hx_LR','macro_AUC');b=value(det,'B0_raw','macro_AUC');sr=value(det,'S_R','macro_AUC');old=value(det,'Old_Cfull_R','macro_AUC')
        denom=sr-b;ratio=(h-b)/denom if denom!=0 else float('nan');oldratio=(h-old)/(sr-old) if sr!=old else float('nan')
        lines += [f'**{label}：{judge(p)}。** 宏AUC S_R−D_R {phrase(p)}。',f'三视图相对同结构原图控制：响应结构 S_R−S_X {phrase(sx)}；直接拼接 D_R−D_X {phrase(dx)}。交互差 {phrase(inter)}，仅描述结构相关增量，不识别独立因果机制。',f'原图线性探针宏AUC={h:.6f}，原始分类头B0={b:.6f}，完整响应S_R={sr:.6f}；Hx_LR−B0 {phrase(hx)}。原图线性重适应占 S_R−B0 宏AUC差值的 {ratio:.1%}；相对旧六维模型提升的对应描述比例为 {oldratio:.1%}。比例只比较固定开发AUC差，不是因果贡献率，可超过100%。S_R−Old_Cfull_R {phrase(bridge)}。','']
        for a,bm in [('S_R','D_R'),('S_R','S_X'),('D_R','D_X'),('Hx_LR','B0_raw'),('S_R','Old_Cfull_R')]:
            f=dr(det,a,bm,'FPR');rr=dr(det,a,bm,'recall');ba=dr(det,a,bm,'balanced_accuracy');v0=value(det,bm,'FPR');v1=value(det,a,'FPR');fp0=value(det,bm,'FP');fp1=value(det,a,'FP');trade='误报增加' if v1>v0 else ('误报减少' if v1<v0 else '误报持平')
            lines += [f'{a} 相对 {bm}：{trade}，Real FP {fp0:.2f}→{fp1:.2f}/569，FPR {v0:.2%}→{v1:.2%}；FPR差 {phrase(f)}；召回差 {phrase(rr)}；bAcc差 {phrase(ba)}。']
        lines += ['新学习模型的FP及FPR为三seed指标均值，FP可非整数；单seed整数FP与Wilson区间均在完整主表。','']
    lines += ['## 完整方法与三个seed结果','','S_X/S_J/S_V/S_R、Old_Cfull_R、B0_raw均复用R01完成结果，不是本轮重训。D_X/D_R为本轮从头训练；Hx_LR是一次确定性拟合流程，不复制成三次独立seed。seed均值是指标均值，不是预测集成。','']
    cols=['method','seed','SD2.1_AUC','SD3.5_AUC','FLUX.1_AUC','macro_AUC','worst_AUC','fold_mean_macro_AUC','FP','FPR','FPR_wilson_low','FPR_wilson_high','SD2.1_recall','SD3.5_recall','FLUX.1_recall','recall','balanced_accuracy']
    for det in DETECTORS:lines += [f'### {det}','',table(m[m.detector==det],cols),'']
    lines += ['## 三seed指标均值','','以下均值为逐seed指标平均；确定性LR/原始分数只算一次。','']
    for det in DETECTORS:
        pv=ss[ss.detector==det].pivot(index='model',columns='metric',values='mean').reset_index();lines += [f'### {det}','',table(pv,['model','SD2.1_AUC','SD3.5_AUC','FLUX.1_AUC','macro_AUC','worst_AUC','FP','FPR','recall','balanced_accuracy']),'']
    lines += ['## 全部预登记配对比较与交互差（seed指标均值）','','逐seed全部指标见 paired_deltas.csv；这里完整列出逐生成器/宏/最差AUC、FPR、总体及逐生成器召回和bAcc。','',table(delta,['detector','candidate','reference','metric','delta','low','high']),'']
    folds=read(ROOT/'fold_metrics.csv');sc=read(ROOT/'score_scale_checks.csv');lines += ['## 训练、量纲和统计边界','','保留逐折及合并OOF AUC，跨折分数排序量纲可改变合并AUC；下表并列，不以合并值替代折内结果。阈值始终由对应外层训练侧四内折OOF Real定出，sort[n-1-floor(.05*n)]、严格score>threshold。每折阈值、Real数/FP、来源ID见 thresholds.csv 与 inner_oof_predictions.csv.gz。','',table(m,['detector','method','macro_AUC','fold_mean_macro_AUC','fold_min_macro_AUC','mean_train_validation_gap']),'','分数分布（按折、标签、校准/外验证）见 score_scale_checks.csv；各折训练验证差距见 fold_metrics.csv；错误修正和新增错误及ID见 error_transfers.csv / error_transfer_ids.csv.gz。保留SD2.1与Real代价，宏AUC改善不自动意味着所有生成器改善。','', '2000次base-ID成组配对bootstrap逐字节复用R01抽样（哈希与2010 base-ID顺序已核验），所有方法/检测器/seed同一抽样和共享Real权重。交互差也在同一轮抽样上作差。区间只包含固定OOF内容抽样，不含重训/开发选择不确定性。多个开发比较不是独立确认，三个固定检测器不是检测器总体的随机样本；未运行外部池和独立校准，不保证未来FPR。','', '## 参数、实际拟合与交付','', '| detector | d | S参数 | D参数 | D−S |','| --- | --- | --- | --- | --- |','| NPR | 512 | 19041 | 19063 | 22 |','| UnivFD | 768 | 27233 | 27255 | 22 |','| RINE-4class | 1024 | 35425 | 35447 | 22 |','','S为共享P、两64→16关系编码器、独立32→16→1融合器；D为同样共享P、三路投影拼接96→27→1。近似容量匹配，参数差22，并非完全相等。Hx_LR只读取h_x，C五候选只从内折选。D_X/D_R的Scaler仅拟合实际使用三槽位，全部probe/inner/outer从头初始化；D_X重复槽位权重照旧。显式内容组早停，probe选epoch后完整inner从头重拟合，outer取四内折epoch中位数半整数向上。','']
    ts=json.loads((ROOT/'training_summary.json').read_text());ls=json.loads((ROOT/'LR_summary.json').read_text());an=json.loads((ROOT/'analysis_summary.json').read_text())
    lines += [f"新增810次MLP拟合（360 probe、360 inner refit、90 outer refit），训练墙钟 {ts['wall_seconds']:.1f}s；315次Hx_LR拟合（选定C的内折模型直接复用用于OOF，不再重复拟合），墙钟 {ls['wall_seconds']:.1f}s；统计 {an['seconds']:.1f}s。8 CPU workers，每worker1线程；GPU未用于训练。VAE调用0、图像编码0、新鉴伪器前向0。",'', '全部810学习模型及315 LR模型、Scaler、训练角色与预测已在远端逐一重载验证，要求逐位相等；文本CSV容差1e-12预先冻结。训练checkpoint含模型、最后epoch模型、优化器与RNG状态，全部轨迹、选epoch/C和逐任务清单已保存。D的96维中间量是投影拼接激活，不冒充专门响应坐标；历史S响应坐标按原模型/Scaler绑定，不跨折解释。','', 'readonly_dependencies.csv 为可解析绝对路径、文件长度和SHA256依赖索引；R01大缓存与历史模型原字节不重复复制。method_source_mapping.csv 列明历史别名及来源。audit_summary.json / historical_archive_readonly_validation.json 为前后只读核验。artifact_sha256.csv 覆盖本轮交付，SYNC_VERIFICATION.json 验证本地同步。','',f'远端：{ROOT}。本地：D:\\AIGC\\results\\{ROOT.name}。','', 'R02已完成；到此停止，不自动执行R03、后续实验或外部测试。']
    (ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
def main():
    check_lock();reload_all();validate_lr();history()
    ledger=[]
    for det in DETECTORS:
        for p in sorted((ROOT/'tasks'/det).rglob('*.pt')):
            meta=json.loads(p.with_suffix('.json').read_text());ledger.append({'detector':det,'model':str(p.relative_to(ROOT)),'phase':'outer_refit' if p.stem=='outer_model' else ('probe' if p.stem.endswith('probe') else 'inner_refit'),'status':'COMPLETE','model_sha256':sha(p),**{k:meta[k] for k in ['seed','selected_epoch','epochs_executed','parameter_count','fit_seconds']}})
    assert len(ledger)==810;pd.DataFrame(ledger).to_csv(ROOT/'completed_fit_tasks.csv',index=False)
    report();dump(ROOT/'completion.json',{'status':'COMPLETE','experiment':'R02','MLP_fits':810,'LR_fits':315,'MLP_outer_models':90,'LR_outer_models':15,'new_detector_forwards':0,'VAE_calls':0,'image_encoding_calls':0,'external_test_calls':0,'follow_on_experiments':False})
if __name__=='__main__':main()
