#!/usr/bin/env python3
"""Create leakage-audited development tables and a label-locked final manifest."""
import csv, hashlib, json, random, sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

OLD = Path('/srv/aigc/DDA_data/eval/results/dual_reference_20260922')
OUT = Path('/srv/aigc/DDA_data/eval/results/dual_reference_separability_20260923')
SEED = 20260923
DIRS = {
    'Real': Path('/srv/aigc/DDA_data/eval/MSCOCO-val2017/extracted/val2017'),
    'SD2.1': Path('/srv/aigc/DDA_data/eval/DDA-COCO/extracted/DDA-COCO/stable-diffusion-2-1/val2017'),
    'SD3.5': Path('/srv/aigc/DDA_data/eval/DDA-COCO/extracted/DDA-COCO/stable-diffusion-3.5-large/val2017'),
    'FLUX.1': Path('/srv/aigc/DDA_data/eval/DDA-COCO/extracted/DDA-COCO/FLUX.1/val2017'),
}

def read_csv(path):
    with path.open(newline='', encoding='utf-8') as f: return list(csv.DictReader(f))

def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(rows[0])
    with path.open('w', newline='', encoding='utf-8') as f:
        w=csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

def base_id(row):
    return Path(row['source']).stem

def feature_rows(split, ckpt):
    manifest=read_csv(OLD/split/'manifest.csv')
    four=read_csv(OLD/split/f'four_branch_{ckpt}.csv')
    vae=read_csv(OLD/split/'vae_reconstruction_metrics.csv')
    paired=read_csv(OLD/split/f'paired_{ckpt}.csv')
    m={r['id']:r for r in manifest}; v={r['id']:r for r in vae}
    q80={r['id']:r for r in paired if r['q']=='80'}
    if not (len(m)==len(four)==len(v)==len(q80)):
        raise RuntimeError(f'{split}/{ckpt}: row-count mismatch')
    if set(m)!=set(r['id'] for r in four) or set(m)!=set(v) or set(m)!=set(q80):
        raise RuntimeError(f'{split}/{ckpt}: id mismatch')
    out=[]
    for r in four:
        mr=m[r['id']]; vr=v[r['id']]; pr=q80[r['id']]
        sx,sj,sr,sjr=map(float,(r['s_x'],r['s_jx'],r['s_rx'],r['s_jrx']))
        span=sjr-sj; left=sx-sj; right=sjr-sx
        out.append({
          'id':r['id'],'base_image_id':base_id(mr),'group':mr['group'],'label':int(mr['label']),
          'checkpoint':ckpt,'split':split,'s_x':sx,'s_jx':sj,'s_rx':sr,'s_jrx':sjr,
          'delta_jpeg':sj-sx,'delta_vae_raw':sr-sx,'delta_vae_matched':sjr-sj,
          'left_gap':left,'right_gap':right,'reference_span':span,
          'relative_position':left/(span+1e-8),'dual_order':int(sj<sx<sjr),
          'min_margin':min(left,right),'jpeg_psnr':float(pr['psnr_db']),
          'vae_psnr':float(vr['content_psnr_db']),'content_change_flag':int(vr['content_change_flag'])
        })
    return out

def main():
    if OUT.exists(): raise SystemExit(f'Refusing to overwrite existing {OUT}')
    OUT.mkdir(parents=True)
    (OUT/'features').mkdir(); (OUT/'models').mkdir(); (OUT/'tables').mkdir(); (OUT/'figures').mkdir(); (OUT/'logs').mkdir()
    manifests={s:read_csv(OLD/s/'manifest.csv') for s in ('pilot','confirm')}
    for s,rows in manifests.items():
        if len({r['id'] for r in rows})!=len(rows): raise RuntimeError(f'duplicate id in {s}')
        bad=[r['id'] for r in rows if (r['group']=='Real') != (r['label']=='0')]
        if bad: raise RuntimeError(f'label mismatch in {s}: {bad[:3]}')
    source_overlap=set(r['source'] for r in manifests['pilot']) & set(r['source'] for r in manifests['confirm'])
    pilot_base=set(map(base_id,manifests['pilot'])); confirm_base=set(map(base_id,manifests['confirm']))
    base_overlap=pilot_base & confirm_base
    audit={
      'source_files':{}, 'row_counts':{}, 'duplicate_ids':{}, 'missing_or_nonfinite':{},
      'pilot_confirm_exact_source_overlap_n':len(source_overlap),
      'pilot_confirm_base_image_id_overlap_n':len(base_overlap),
      'pilot_confirm_base_image_id_overlap_examples':sorted(base_overlap)[:20],
      'label_rule':'Real=0; SD2.1/SD3.5/FLUX.1=1',
      'classification_excludes':['source/path','group/generator','file size','format','JPEG/VAE quality fields'],
      'checkpoint_handling':'independent models and outputs'
    }
    all_features={}
    for split in ('pilot','confirm'):
      for ckpt in ('reproduced','author'):
        rows=feature_rows(split,ckpt); all_features[(split,ckpt)]=rows
        numeric=['s_x','s_jx','s_rx','s_jrx','delta_jpeg','delta_vae_raw','delta_vae_matched','left_gap','right_gap','reference_span','relative_position','min_margin','jpeg_psnr','vae_psnr']
        import math
        audit['row_counts'][f'{split}_{ckpt}']=len(rows)
        audit['duplicate_ids'][f'{split}_{ckpt}']=len(rows)-len({r['id'] for r in rows})
        audit['missing_or_nonfinite'][f'{split}_{ckpt}']=sum(not math.isfinite(float(r[k])) for r in rows for k in numeric)
        write_csv(OUT/'features'/f'{split}_{ckpt}_all.csv',rows)
        clean=rows if split=='pilot' else [r for r in rows if r['base_image_id'] not in pilot_base]
        write_csv(OUT/'features'/f'{split}_{ckpt}_group_clean.csv',clean)
        audit['row_counts'][f'{split}_{ckpt}_group_clean']=len(clean)
    for split in ('pilot','confirm'):
      for fn in ('manifest.csv','paired_reproduced.csv','paired_author.csv','four_branch_reproduced.csv','four_branch_author.csv','vae_reconstruction_metrics.csv'):
        p=OLD/split/fn; audit['source_files'][str(p)]={'sha256':sha(p),'rows_excluding_header':sum(1 for _ in p.open(encoding='utf-8'))-1}

    # Final locked ids are common to all four sources and absent by base id from every old sample.
    pool={g:{p.stem:p for p in d.glob('*') if p.is_file()} for g,d in DIRS.items()}
    common=set.intersection(*(set(x) for x in pool.values()))
    old_base=pilot_base|confirm_base
    eligible=sorted(common-old_base)
    rng=random.Random(SEED); chosen=sorted(rng.sample(eligible, min(1000,len(eligible))))
    locked=[]
    for bid in chosen:
      for group in ('Real','SD2.1','SD3.5','FLUX.1'):
        p=pool[group][bid]
        locked.append({'id':f'{group.replace(".","")}_{bid}','base_image_id':bid,'group':group,
                       'label':int(group!='Real'),'source':str(p),'seed':SEED})
    write_csv(OUT/'locked_test_manifest.csv',locked)
    write_csv(OUT/'base_image_id_groups.csv',[{'split':'pilot','id':r['id'],'base_image_id':base_id(r),'group':r['group']} for r in manifests['pilot']]+[{'split':'confirm','id':r['id'],'base_image_id':base_id(r),'group':r['group']} for r in manifests['confirm']]+[{'split':'locked','id':r['id'],'base_image_id':r['base_image_id'],'group':r['group']} for r in locked])
    audit.update({'eligible_locked_base_ids':len(eligible),'locked_base_ids':len(chosen),'locked_rows':len(locked),
                  'locked_overlap_with_old_base_ids':len(set(chosen)&old_base),
                  'confirm_group_clean_rule':'remove every confirm row whose base_image_id appears anywhere in pilot'})
    (OUT/'data_audit.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding='utf-8')
    feature_def={
      'epsilon':1e-8,
      'definitions':{'delta_jpeg':'s_jx-s_x','delta_vae_raw':'s_rx-s_x','delta_vae_matched':'s_jrx-s_jx','left_gap':'s_x-s_jx','right_gap':'s_jrx-s_x','reference_span':'s_jrx-s_jx','relative_position':'(s_x-s_jx)/(s_jrx-s_jx+epsilon)','dual_order':'1[s_jx<s_x<s_jrx]','min_margin':'min(s_x-s_jx,s_jrx-s_x)'},
      'selected_response_features':['delta_jpeg','delta_vae_matched','relative_position','dual_order','min_margin'],
      'excluded_exact_linear_duplicates':['left_gap=-delta_jpeg','reference_span=delta_vae_matched','right_gap=delta_vae_matched+delta_jpeg'],
      'quality_fields_policy':'jpeg_psnr, vae_psnr, content_change_flag are sensitivity/stratification only; never classifier inputs.'}
    (OUT/'feature_definitions.json').write_text(json.dumps(feature_def,indent=2),encoding='utf-8')
    script_hashes={Path(x).name:sha(Path(x)) for x in sys.argv[1:] if Path(x).is_file()}
    protocol={'created_at':datetime.now(timezone.utc).isoformat(),'seed':SEED,'old_results':str(OLD),'output':str(OUT),'q':80,'jpeg_main_subsampling':'4:2:0','jpeg_control_subsampling':'4:4:4','development':'pilot only; grouped 5-fold CV chooses C and threshold','confirm':'first independent test after removing base-id overlap with pilot','locked':'one-shot final test; no retuning','bootstrap':'1000 paired resamples of base_image_id','primary_model':'standardized class-balanced L2 logistic regression','script_hashes_at_lock':script_hashes}
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    locked_protocol={'locked_at':datetime.now(timezone.utc).isoformat(),'seed':SEED,'n_per_group':len(chosen),'n_rows':len(locked),'base_image_ids':chosen,'old_base_ids_excluded':len(old_base),'q':80,'vae':str(OLD/'vae_sd21'),'checkpoints':{'reproduced':'/home/researcher/av_deepfake/DDA/outputs/dda_full_reproduction_20260918_203615/model_epoch_0.pth','author':'/srv/aigc/DDA_data/pretrained/dda/DDA_ckpt.pth'},'feature_definitions_sha256':sha(OUT/'feature_definitions.json'),'manifest_sha256':sha(OUT/'locked_test_manifest.csv'),'analysis_script_hashes':script_hashes,'one_shot_rule':'Models, feature sets, hyperparameters and thresholds are frozen from pilot before locked labels are scored/evaluated.'}
    (OUT/'locked_test_protocol.json').write_text(json.dumps(locked_protocol,indent=2),encoding='utf-8')
    print(json.dumps(audit,indent=2,ensure_ascii=False))

if __name__=='__main__': main()
