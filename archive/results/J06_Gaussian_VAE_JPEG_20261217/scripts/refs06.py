from score06 import *
from external_sources import external_lock,comparison_inputs,OLD,ALIGNED,NATIVE
import pandas as pd,shutil
def main():
    external_lock()
    rows=getrows()
    screenshot=pd.read_csv(P/'original.csv')
    js=metadata(J4/'ready.json')
    cached=np.load(verified(J4/'cached.npz',js['cache_sha256']))
    history='historical_r05_dev_fpr5.csv'
    shutil.copyfile(verified(J5/history,metadata(J5/'verified.json')['files'][history]),P/history)
    data={'id':np.array([r['id'] for r in rows]),'y':np.array([r['label'] for r in rows]),
          'group':np.array([r.get('component_id',r.get('content_group')) for r in rows],dtype=str),
          'generator':np.array([r.get('generator','SD2.1') for r in rows]),'q':Q,
          'vae_seed':np.array([r['vae_seed'] for r in rows]),'seeds':CFG['seeds']}
    errs={}
    for d,name in DETS.items():
        records,indices,refs,receipt,_,_=comparison_inputs('a01',d)
        idx={records[i]['id']:j for j,i in enumerate(indices)}
        take=np.array([idx[r['id']] for r in rows[:6800]])
        assert len(set(take))==6800
        for i,j in enumerate(take):
            a=records[indices[j]]
            assert all(a[k]==rows[i][k] for k in ['id','label','aligned_pixel_sha256','generator'])
        j5=np.load(verified(J5/(d+'.npz'),metadata(J5/'verified.json')['files'][d+'.npz']))
        assert np.array_equal(j5['id'],data['id'][6800:]) and np.array_equal(j5['y'],data['y'][6800:])
        assert j5['seeds'].tolist()==CFG['seeds']
        z4=cached['a01_'+d][:,slots]
        np.testing.assert_allclose(refs[ALIGNED,0][take],z4[:,0],atol=.002,rtol=.0002)
        data[d+'_raw']=np.concatenate([z4,j5['raw'][:,slots]])
        data[d+'_native']=np.r_[refs[NATIVE,0][take],j5['native']]
        data[d+'_old']=np.concatenate([np.stack([refs[OLD,s][take] for s in CFG['seeds']]),j5['old']],axis=1)
        errs[d]=0.
        for l in [0,1]:
            z=z4[data['y'][:6800]==l].astype(float)
            s=screenshot[(screenshot.dataset=='AIGCDetectBenchmark')&(screenshot.detector==name)&(screenshot.label==l)]
            assert s['view'].tolist()==['original','Q95','Q90','Q80','Q60','Q40']
            target=s[['p25_delta_z','median_delta_z','p75_delta_z']].values
            actual=np.percentile(z-z[:,:1],[25,50,75],axis=0).T
            errs[d]=max(errs[d],float(np.max(np.abs(target-actual))))
        print(name,errs[d],flush=True)
        assert errs[d]<.002
        comparison_inputs.cache_clear()
        del records,idx
    np.savez_compressed(P/'refs.npz',**data)
    dump(P/'refs_done.json',dict(sha256=sha(P/'refs.npz'),original_plot_max_errors=errs,utc=utc()))
if __name__=='__main__':main()
