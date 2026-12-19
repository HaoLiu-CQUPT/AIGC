from r07_common import *
import numpy as np,pandas as pd
from r07_metrics import metrics,MEASURES

def main():
    lock();rr=rows(ROOT/'data_manifest.jsonl');valid=np.load(ROOT/'common_valid.npy');indices=np.flatnonzero(valid&np.array([r['role']=='validation' for r in rr]));y=np.array([rr[i]['label'] for i in indices]);source_indices=[rr[i]['R05_index'] for i in indices];records=[];details=[];delta=[]
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    for det in CFG['detectors']:
        assert json.loads((ROOT/f'training_summary_{det}.json').read_text())['status']=='COMPLETE'
        raw=np.load(SOURCE/'features'/det/'raw_logits.npy',mmap_mode='r')
        native={}
        for slot,name in [(3,'native_full'),(0,'native_aligned')]:
            native[name]=metrics(y,np.asarray(raw[source_indices,slot]));records.append(dict(detector=det,variant=name,seed=0,selection='native',scope='DDA_validation',**native[name]))
        fig,axes=plt.subplots(2,3,figsize=(16,8));axes=axes.flatten()
        byseed={}
        for variant in CFG['variants']:
            for seed in CFG['seeds']:
                task=ROOT/'tasks'/det/f'{variant}_seed{seed}';r=json.loads((task/'result.json').read_text());hist=pd.read_csv(task/'history.csv')
                details.append({k:v for k,v in r.items() if k!='selections'}|dict(selected_epoch=r['selections']['bacc']['epoch'],selected_BCE_epoch=r['selections']['bce']['epoch']))
                for selection in ['bacc','bce']:
                    saved=np.load(task/f'validation_predictions_{selection}.npz');assert np.array_equal(saved['index'],indices) and np.array_equal(saved['label'],y)
                    m=metrics(y,saved['score']);records.append(dict(detector=det,variant=variant,seed=seed,selection=selection,scope='DDA_validation',selected_epoch=r['selections'][selection]['epoch'],**m));byseed[variant,seed,selection]=m
                    for reference,base in native.items():delta.append(dict(detector=det,variant=variant,seed=seed,selection=selection,reference=reference,scope='DDA_validation',**{'delta_'+k:m[k]-base[k] for k in MEASURES}))
                if seed==CFG['seeds'][0]:
                    for ax,key in zip(axes,['train_BCE','validation_BCE','validation_BACC','validation_supcon','validation_relative','lambda_supcon']):ax.plot(hist.epoch,hist[key],label=variant);ax.set_title(key);ax.set_xlabel('epoch')
        for variant in CFG['variants']:
            for seed in CFG['seeds']:
                m=byseed[variant,seed,'bacc'];base=byseed['single_j80',seed,'bacc'];delta.append(dict(detector=det,variant=variant,seed=seed,selection='bacc',reference='single_j80_same_sampling',scope='DDA_validation',**{'delta_'+k:m[k]-base[k] for k in MEASURES}))
        axes[0].legend(fontsize=7);fig.tight_layout();fig.savefig(ROOT/f'learning_curves_{det}.png',dpi=160);plt.close(fig)
    frame=pd.DataFrame(records);frame.to_csv(ROOT/'development_metrics.csv',index=False);pd.DataFrame(details).to_csv(ROOT/'training_details.csv',index=False);pd.DataFrame(delta).to_csv(ROOT/'development_differences.csv',index=False);frame.groupby(['detector','variant','selection'])[MEASURES].agg(['mean','std']).to_csv(ROOT/'development_seed_summary.csv')
    lines=['# R07 开发训练报告','状态：开发特征提取、训练和选模已完成；外部测试尚未运行。不能用本报告宣称外部泛化改善。','0真1假，fake logit>0即概率>0.5，无阈值校准；DDA验证BACC选权重，所有变体/seed保留。','单一COCO-SD-2配对开发来源不等于多生成器验证。主变体tcn12_bce在评估前预定，其他变体为消融；本表仅首seed，完整指标与整数混淆矩阵见development_metrics.csv。','|鉴伪器|变体|AUC|ACC|BACC|TNR|TPR|FPR|','|---|---|---:|---:|---:|---:|---:|---:|']
    for _,r in frame[((frame.seed==CFG['seeds'][0])&(frame.selection=='bacc'))|(frame.seed==0)].iterrows():lines.append('|'+r.detector+'|'+r.variant+'|'+'|'.join(f'{100*r[k]:.2f}' for k in MEASURES[:6])+'|')
    lines+=['','完整实际训练配置、λ、两类辅助loss与分类BCE、实际/选中epoch、步数/耗时/曲线、失败与排除均保留。单档也使用本轮相同的内容组唯一batch采样，不能把R06/R07差异全部归因于多质量。TCN与拼接参数量不同，未做顺序打乱检验，不声称已证明顺序本身造成收益。','外部待按独立性审计和冻结方案评测，主baseline仍为完整冻结鉴伪器的原图原头。']
    (ROOT/'DEVELOPMENT_REPORT.md').write_text('\n\n'.join(lines),encoding='utf-8')
    files={str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'tasks').glob('*/*/*') if p.name in ['result.json','best_bacc.pt','best_bce.pt','scaler.joblib']}
    dump(ROOT/'development_freeze.json',dict(files=files,primary_variant=CFG['primary_variant'],external_read=False,UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    dump(ROOT/'development_completion.json',dict(status='DEVELOPMENT_COMPLETE_EXTERNAL_NOT_RUN',tasks=len(details),external_evaluation=False));state('DEVELOPMENT_COMPLETE_EXTERNAL_NOT_RUN',tasks=len(details))
if __name__=='__main__':main()
