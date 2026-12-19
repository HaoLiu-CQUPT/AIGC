from base38 import *
import verify38 as v
import pandas as pd
check('history')
check('verify')
catalog=metadata(OUT/'freeze.json')['catalog']
frames=[]
for row in catalog:
    d,m,s=row['detector'],row['arm'],row['seed']
    path=OUT/'tasks'/f'{d}_{m}_{s}'/'history.csv'
    sub=pd.read_csv(verified(path,row['history']),keep_default_na=False)
    assert len(sub)==row['executed_epochs'] and sub.arm.eq(m).all() and sub.seed.eq(s).all() and sub.detector.eq(d).all()
    assert sub.epoch.tolist()==list(range(1,len(sub)+1)) and sub.bad_epochs.iloc[-1]==30
    assert np.isclose(sub.val_BACC.max(),sub.val_BACC.iloc[row['selected_epoch']-1])
    frames.append(sub)
data=pd.concat(frames,ignore_index=True)
assert len(data.groupby(['detector','arm','seed']))==18
data.to_csv(OUT/'epochs_all.csv',index=False)
old_read=v.read
def read(name):return old_read('epochs_all' if name=='epochs' else name)
v.read=read
v.training()
doc=OUT/'TABLES_ZH.md'
doc.write_text(doc.read_text().replace('](epochs.csv)','](epochs_all.csv)'))
dump(OUT/'final_receipt.json',dict(utc=utc(),runs=18,epochs=len(data),scores_sha256=sha(OUT/'completed.json'),files={x:sha(OUT/x) for x in ('epochs_all.csv','learning.png','gains.png','TABLES_ZH.md','sensitivity.csv')},supersedes='epochs.csv (missing null arm labels)'))
print(len(data),data.groupby(['detector','arm']).size())
