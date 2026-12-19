from r04_common import *
from sklearn.metrics import roc_auc_score

MEASURES=['AUC','ACC','BACC','TNR','TPR','FPR','precision','F1']

def metrics(y,s,p,w=None):
    y=np.asarray(y,int);p=np.asarray(p,bool);s=np.asarray(s,float)
    w=np.ones(len(y)) if w is None else np.asarray(w,float)
    tn=float(w[(y==0)&~p].sum());fp=float(w[(y==0)&p].sum());fn=float(w[(y==1)&~p].sum());tp=float(w[(y==1)&p].sum())
    tnr=tn/(tn+fp) if tn+fp else float('nan');tpr=tp/(tp+fn) if tp+fn else float('nan')
    return {'N':len(y),'real_n':int((y==0).sum()),'fake_n':int((y==1).sum()),'TN':tn,'FP':fp,'FN':fn,'TP':tp,'AUC':float(roc_auc_score(y,s,sample_weight=w)) if len(set(y))==2 else float('nan'),'ACC':(tn+tp)/w.sum(),'BACC':(tnr+tpr)/2,'TNR':tnr,'TPR':tpr,'FPR':1-tnr,'precision':tp/(tp+fp) if tp+fp else 0.,'F1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.}

def grouped(ids,score,pred):
    yield 'ALL',np.ones(len(ids),bool)
    for g in FAMILIES:yield g,ids.group.isin(['Real',g]).to_numpy()

def paired_variants():
    pairs=[]
    for v in VARIANTS:
        if v!=BASELINE:pairs.append(('vs_original',v,BASELINE))
    for b in ['x','no_x']:
        for c in ['concat','abs','signed']:pairs.append(('order',f'post_{b}_{c}',f'pre_{b}_{c}'))
    for a in ['pre','post']:
        for c in ['concat','abs','signed']:pairs.append(('remove_x',f'{a}_no_x_{c}',f'{a}_x_{c}'))
        for b in ['x','no_x']:
            for c in ['abs','signed']:pairs.append(('fusion',f'{a}_{b}_{c}',f'{a}_{b}_concat'))
    return pairs
