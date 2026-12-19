from r06_common import *
import numpy as np,pandas as pd,torch,joblib
from r06_model import ResponseModel
from r06_metrics import metrics,MEASURES

def main():
    lock();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    for det in CFG['detectors']:assert json.loads((ROOT/f'training_summary_{det}.json').read_text())['status']=='COMPLETE'
    frozen=json.loads((ROOT/'selection_freeze.json').read_text())
    for name,digest in frozen['files'].items():assert sha(ROOT/name)==digest,name
    rr=rows(A01/'data_manifest.jsonl');y=np.array([r['label'] for r in rr]);gen=np.array([r['generator'] for r in rr]);generators=sorted(set(gen));records=[];deltas=[];coverage=[]
    valid=np.ones(len(rr),bool)
    for det in CFG['detectors']:valid&=np.load(A01/'features'/det/'main_valid.npy')
    assert len(valid)==152598 and valid.sum()==152581;good=np.flatnonzero(valid)
    def append(det,size,seed,method,selection,score,epoch=0):
        result=[]
        for group in ['ALL',*generators]:
            mask=valid if group=='ALL' else valid&(gen==group);m=metrics(y[mask],score[mask]);assert m['TN']+m['FP']+m['FN']+m['TP']==m['N']
            result.append(dict(detector=det,size=size,seed=seed,method=method,selection=selection,epoch=epoch,group=group,operating_point='fixed_probability_0.5',threshold_logit=0,**m))
        macro=dict(result[0],group='MACRO')
        for k in MEASURES:macro[k]=float(np.mean([r[k] for r in result[1:]]))
        for k in ['N','real_n','fake_n','TN','FP','FN','TP']:macro[k]=None
        result.append(macro);records.extend(result);return {r['group']:r for r in result}
    for det,d in CFG['detectors'].items():
        folder=A01/'features'/det;summary=json.loads((folder/'summary.json').read_text())
        for name,key in [('features.npy','feature_array_sha256'),('raw_logits.npy','raw_array_sha256'),('contract.json','contract_sha256')]:assert sha(folder/name)==summary[key],name
        contract=json.loads((folder/'contract.json').read_text());devcontract=json.loads((SOURCE/'features'/det/'contract.json').read_text())
        assert contract['checkpoint_sha256']==devcontract['checkpoint_sha256'] and contract['transform']==devcontract['transform']
        h=np.load(folder/'features.npy',mmap_mode='r');raw=np.load(folder/'raw_logits.npy',mmap_mode='r');native={}
        for slot,name in [(3,'native_full'),(0,'native_aligned')]:native[name]=append(det,0,0,name,'native',np.asarray(raw[:,slot],float))
        out=ROOT/'external'/det;out.mkdir(parents=True,exist_ok=True)
        for size in CFG['train_targets']:
            for seed in CFG['seeds']:
                task=ROOT/'tasks'/det/f'{size}_seed{seed}';result=json.loads((task/'result.json').read_text());scaler=joblib.load(task/'scaler.joblib');byselection={}
                for selection in ['bacc','bce']:
                    path=task/f'best_{selection}.pt';assert sha(path)==result['selections'][selection]['model_sha256'];saved=torch.load(path,map_location='cpu');net=ResponseModel(d,'pre_x_concat').to('cuda:0');net.load_state_dict(saved['state_dict']);net.eval();s=np.full(len(rr),np.nan)
                    with torch.inference_mode():
                        for off in range(0,len(good),2048):
                            ii=good[off:off+2048];inp=scaler.transform(np.asarray(h[ii,:3,:]).reshape(-1,d)).reshape(-1,3,d).astype('float32');s[ii]=net(torch.from_numpy(inp).to('cuda:0'))[0].cpu().numpy()
                    assert np.isfinite(s[valid]).all();np.save(out/f'{size}_seed{seed}_{selection}_scores.npy',s)
                    byselection[selection]=append(det,size,seed,'full_response',selection,s,int(saved['epoch']))
                    for baseline,ref in native.items():
                        for group,r in byselection[selection].items():deltas.append(dict(detector=det,size=size,seed=seed,selection=selection,reference=baseline,group=group,**{'delta_'+k:r[k]-ref[group][k] for k in MEASURES}))
                for group,r in byselection['bacc'].items():deltas.append(dict(detector=det,size=size,seed=seed,selection='bacc',reference='same_trajectory_BCE_selection',group=group,**{'delta_'+k:r[k]-byselection['bce'][group][k] for k in MEASURES}))
                print('EVALUATED',det,size,seed,flush=True)
        for g in generators:coverage.append(dict(detector=det,generator=g,total=int((gen==g).sum()),valid=int((valid&(gen==g)).sum()),excluded=int((~valid&(gen==g)).sum())))
    frame=pd.DataFrame(records);frame.to_csv(ROOT/'per_seed_generator_metrics.csv',index=False);pd.DataFrame(deltas).to_csv(ROOT/'paired_differences.csv',index=False);pd.DataFrame(coverage).to_csv(ROOT/'coverage.csv',index=False)
    summary=frame.groupby(['detector','size','method','selection','group'])[MEASURES].agg(['mean','std']);summary.to_csv(ROOT/'seed_summary.csv')
    details=[]
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,axes=plt.subplots(len(CFG['detectors']),2,figsize=(13,3*len(CFG['detectors'])),squeeze=False)
    for row,det in enumerate(CFG['detectors']):
        for size in CFG['train_targets']:
            for seed in CFG['seeds']:
                task=ROOT/'tasks'/det/f'{size}_seed{seed}';r=json.loads((task/'result.json').read_text());hist=pd.read_csv(task/'history.csv')
                details.append({k:v for k,v in r.items() if k!='selections'}|dict(selected_epoch=r['selections']['bacc']['epoch'],selected_validation_BACC=r['selections']['bacc']['validation_metrics']['BACC'],selected_BCE_epoch=r['selections']['bce']['epoch']))
                if seed==CFG['seeds'][0]:
                    axes[row,0].plot(hist.epoch,hist.train_BCE,label=f'{size} train');axes[row,0].plot(hist.epoch,hist.validation_BCE,label=f'{size} val')
                    axes[row,1].plot(hist.epoch,hist.train_BACC,label=f'{size} train');axes[row,1].plot(hist.epoch,hist.validation_BACC,label=f'{size} val')
        axes[row,0].set_title(det+' BCE');axes[row,1].set_title(det+' BACC @0.5')
        for ax in axes[row]:ax.legend(fontsize=7);ax.set_xlabel('Epoch')
    fig.tight_layout();fig.savefig(ROOT/'learning_curves.png',dpi=160);plt.close(fig);pd.DataFrame(details).to_csv(ROOT/'training_details.csv',index=False)
    lines=['# R06 固定0.5、验证BACC选权重','状态：已完成。0真1假；fake logit>0即概率>0.5；未使用校准集。A01已见，不是新盲测。','主规模50000，三个seed逐模型报告；下表仅主seed20261014的MACRO，各seed完整混淆矩阵见CSV。','|鉴伪器|方法/选模|AUC|ACC|BACC|TNR|TPR|FPR|','|---|---|---:|---:|---:|---:|---:|---:|']
    for det in CFG['detectors']:
        pick=frame[(frame.detector==det)&(frame.group=='MACRO')&(((frame['size']==CFG['primary_train_target'])&(frame.seed==CFG['seeds'][0]))|(frame['size']==0))]
        for _,r in pick.iterrows():lines.append('|'+str(det)+'|'+r['method']+'/'+r['selection']+'|'+'|'.join(f'{100*r[k]:.2f}' for k in MEASURES[:6])+'|')
    lines+=['','完整指标含precision/F1、TN/FP/FN/TP，MACRO混淆矩阵不定义；ALL与逐生成器保留整数计数。BACC早停与历史R05不同，BACC/BCE主对照来自本轮同一训练轨迹；固定0.5不控制外部FPR。','原始训练配置、逐epoch曲线、实际与选中epoch、步数与耗时见training_details.csv及tasks/*/*/history.csv。所有开发选择先冻结，外部不调参，退化必须保留。']
    (ROOT/'REPORT.md').write_text('\n\n'.join(lines),encoding='utf-8')
    dump(ROOT/'verification.json',dict(status='PASSED',common_valid=int(valid.sum()),excluded=int((~valid).sum()),calibration_used=False,external_selection=False,metrics_rows=len(frame),training_tasks=len(details),integer_confusion_checks=True,code_lock_sha256=sha(ROOT/'code_lock.json')))
    dump(ROOT/'completion.json',dict(status='COMPLETE',training_tasks=len(details),external_valid=int(valid.sum())));state('COMPLETE')
if __name__=='__main__':main()
