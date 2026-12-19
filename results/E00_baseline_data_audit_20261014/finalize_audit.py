"""Derive manifests and gap counts from read-only E00 snapshots, no model use."""
import csv, json, hashlib
from pathlib import Path
from collections import Counter,defaultdict
O=Path(__file__).resolve().parent;ROOT=O.parents[1]
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(name,rows,fields=None):
    if fields is None:fields=list(dict.fromkeys(k for r in rows for k in r))
    with (O/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def dump(name,value):(O/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
def main():
    a=json.loads((O/'remote_audit.json').read_text(encoding='utf-8'))
    dev=read(O/'development_ids.csv'); ids={r['id'] for r in dev};branches=a['development_branches']
    assert len(branches)==2257*4 and all(r['exists'] for r in branches)
    assert {r['id'] for r in branches}==ids
    src={r['id']:r for r in branches if r['branch']=='x'}
    assert all(r['matches_manifest_sha256'] for r in src.values())
    for r in dev:
        assert src[r['id']]['path']==r['source_path']
        r['source_sha256']=src[r['id']]['sha256'];r['hash_status']='current_remote_bytes_match_original_manifest'
    write('development_ids.csv',dev)
    write('development_branch_hashes.csv',branches)
    geom=a['development_geometry'];write('image_geometry.csv',geom)
    write('weight_hashes.csv',a['weight_files'])
    dups=defaultdict(list)
    for r in src.values():dups[r['sha256']].append(r)
    duprows=[dict(sha256=h,n=len(rs),ids='|'.join(x['id'] for x in rs),base_ids='|'.join(sorted({x['base_id'] for x in rs})),cross_base=len({x['base_id'] for x in rs})>1) for h,rs in dups.items() if len(rs)>1]
    write('exact_source_duplicate_groups.csv',duprows,['sha256','n','ids','base_ids','cross_base'])
    inventory=[]
    for r in a['csv_inventory']:
        inventory.append({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()})
    write('remote_csv_inventory.csv',inventory)
    current_code=[]
    for path,r in a['implementation_sources'].items():
        local=ROOT/Path(path).name
        current_code.append(dict(remote_path=path,remote_sha256=r['sha256'],local_path=str(local) if local.is_file() else '',local_sha256=hashlib.sha256(local.read_bytes()).hexdigest() if local.is_file() else '',same_as_root_copy=hashlib.sha256(local.read_bytes()).hexdigest()==r['sha256'] if local.is_file() else 'not_applicable'))
    write('implementation_source_hash_comparison.csv',current_code)
    # Snapshot-derived minimum score requests. This is a registry, never an executable job.
    missing=[]
    pathmap={(r['id'],r['branch']):r['path'] for r in branches}
    for det in ('dda_author','dda_reproduced','npr','univfd','rine4'):
        for r in dev:
            for branch in (('x','J80','J80R21','R21') if det.startswith('dda_') else ('R21',)):
                missing.append(dict(detector=det,id=r['id'],base_id=r['base_id'],branch=branch,q=80 if branch in ('J80','J80R21') else '',path=pathmap[(r['id'],branch)],needed_for='E01/E02/E03 shared base' if branch!='R21' else 'E01 R substitution and optional G4',reason='only sigmoid archived on common development set' if det.startswith('dda_') else 'three-branch raw archive omits R21',execution='NOT_RUN',priority='author exploration' if det=='dda_author' else 'confirm shortlist' if det=='dda_reproduced' else 'optional independent detector'))
            for q in (95,90,70,50):
                for branch in ('Jq','JqR21'):
                    missing.append(dict(detector=det,id=r['id'],base_id=r['base_id'],branch=branch,q=q,path='',needed_for='E02A additional q; x/q80 reused from base',reason='no verified raw-logit cache for this q/ID/protocol',execution='NOT_RUN',priority='author exploration' if det=='dda_author' else 'confirm shortlist' if det=='dda_reproduced' else 'optional independent detector'))
    write('missing_scores_legacy_full_xJ.csv',missing)
    changed_ids={r['id'] for r in geom if r['width']!=r['crop_width'] or r['height']!=r['crop_height']}
    # Prove identical ORIGINAL detector input by source-coordinate equality only.
    # No image generation or forward. Padding cases are conservatively not certified.
    proof=[];equivalent={d:set() for d in ('dda_author','dda_reproduced','npr','univfd','rine4')}
    for g in geom:
        w,h,nw,nh,l,t=[int(g[k]) for k in ('width','height','crop_width','crop_height','crop_left','crop_top')]
        for det in equivalent:
            size=336 if det.startswith('dda_') else 224
            same=(w,h)==(nw,nh)
            if not same and det=='npr':same=l==0 and t==0 and nw==w-w%2 and nh==h-h%2
            elif not same:same=nw>=size and nh>=size and round((w-size)/2)==l+round((nw-size)/2) and round((h-size)/2)==t+round((nh-size)/2)
            if same:equivalent[det].add(g['id'])
            proof.append(dict(detector=det,id=g['id'],base_id=g['base_id'],geometric_crop_changed=g['id'] in changed_ids,original_preprocess_identical_by_coordinates=same,scope='x only; never infer Jcrop equivalence after reencoding',evidence='installed_preprocess_source.json and image_geometry.csv; all source EXIF=1; padding cases not certified'))
    write('original_preprocess_equivalence.csv',proof)
    aligned=[]
    for r in missing:
        t=dict(r)
        if r['id'] in changed_ids and r['branch'] in ('x','J80','Jq'):
            if r['branch']=='x' and r['id'] in equivalent[r['detector']]:
                t['branch']='x_full_shared';t['reason']+='; full original and aligned crop have provably identical detector input coordinates'
            else:
                t['branch']=r['branch']+'_crop';t['path']=''
                t['reason']+='; aligned crop input needs control PNG/JPEG generation, reuse same R21'
        aligned.append(t)
    for det in ('dda_author','dda_reproduced','npr','univfd','rine4'):
        for r in dev:
            if r['id'] not in changed_ids:continue
            for branch in (('x_full_B0',) if det.startswith('dda_') else ('x_crop','J80_crop')):
                if branch in ('x_full_B0','x_crop') and r['id'] in equivalent[det]:continue
                aligned.append(dict(detector=det,id=r['id'],base_id=r['base_id'],branch=branch,q=80 if branch=='J80_crop' else '',path=pathmap[(r['id'],'x')] if branch=='x_full_B0' else '',needed_for='E01/E02/E03 aligned baseline and separate full-image B0',reason='full-image B0 original raw missing' if branch=='x_full_B0' else 'legacy full-image raw cannot stand in for cropped-view control',execution='NOT_RUN',priority='author exploration' if det=='dda_author' else 'confirm shortlist' if det=='dda_reproduced' else 'optional independent detector'))
    missing=aligned
    write('missing_scores.csv',missing)
    missingcounts=Counter((r['detector'],r['needed_for'],r['branch'],str(r['q'])) for r in missing)
    write('missing_score_summary.csv',[dict(detector=k[0],needed_for=k[1],branch=k[2],q=k[3],count=v,execution='NOT_RUN') for k,v in sorted(missingcounts.items())])
    changed=[r for r in geom if r['width']!=r['crop_width'] or r['height']!=r['crop_height']]
    write('crop_control_missing.csv',[dict(id=r['id'],base_id=r['base_id'],source_split=r['source_split'],crop_left=r['crop_left'],crop_top=r['crop_top'],crop_width=r['crop_width'],crop_height=r['crop_height'],required='save identity_png and crop_only_png; aligned J80(crop); score crop and Jcrop only if pixels/preprocessing differ',status='NOT_GENERATED_NOT_SCORED') for r in changed])
    cache=[]
    for det in ('dda_author','dda_reproduced','npr','univfd','rine4'):
        for branch in ('x','J80','R21','J80R21'):
            true=not det.startswith('dda_') and branch!='R21'
            cache.append(dict(detector=det,scope='common_development_2257',branch=branch,images=2257,image_cache='verified_all_bytes_and_headers',raw_logit_cache='YES_legacy_geometry' if true else 'MISSING',reusable=(f'{len(equivalent[det])} original inputs provably identical in aligned main' if branch=='x' else '1894 reusable aligned; 363 Jcrop need new scores' if branch=='J80' else '2257 reusable in aligned main') if true else 'image pixels only; score required',limitation='aligned crop controls separately required; no matrix substitution; do not inverse sigmoid'))
    for r in read(O/'local_cache_inventory.csv')+read(O/'additional_local_cache_inventory.csv'):
        if r.get('scope') in ('pilot','confirm'):continue
        cache.append(dict(detector=r.get('detector','see checkpoint in file'),scope=r.get('scope','additional_archive'),branch=r.get('variants',''),images=r['images'],image_cache='paths or historical manifest only; not all current external images rehashed',raw_logit_cache=r.get('true_raw_logit',r.get('raw_logit','')),reusable='retrospective diagnostics only; see local archive inventories',limitation=r['path']))
    cache.append(dict(detector='DDA author/reproduced',scope='old_matrix_smoke',branch='original/identity/reconstruction/JPEG420/444/repeat',images='20 per checkpoint if complete; exact branch_counts in remote_csv_inventory',image_cache='remote matrix inventory',raw_logit_cache='YES in per_image_scores.csv; different IDs/implementation',reusable='matrix implementation diagnostic only',limitation='mode+pad+round; development intersection zero; not mainline sample/truncate'))
    write('cache_reuse.csv',cache)
    seen_hash={r['sha256'] for r in read(O/'seen_pool_ids.csv') if r['sha256']}
    compare=Counter()
    for pool in ('EvalGEN_all_including_Flux','AIGC_fixed_sample_including_ProGAN'):
        hs={r['sha256'] for r in read(O/'seen_pool_ids.csv') if r['pool']==pool and r['sha256']}
        compare[pool]=len(set(dups)&hs)
    matrix_ids={str(r['base_id']).zfill(12) for rs in a['matrix_sample_manifests'].values() for r in rs}
    baseids={r['base_id'] for r in dev}
    matrix_intersection=baseids&matrix_ids
    summary={'remote_snapshot_utc':a['timestamp_utc'],'development_images':2257,'branches_verified':len(branches),'branch_missing':sum(not r['exists'] for r in branches),'source_hash_mismatch':sum(not r['matches_manifest_sha256'] for r in src.values()),'source_exact_duplicate_groups':len(duprows),'source_cross_base_exact_duplicate_groups':sum(r['cross_base'] for r in duprows),'near_duplicate_audit':'not performed; no embedding/perceptual computation in E00','source_hash_overlap_with_archived_external_manifests':dict(compare),'geometry_changes':len(changed),'geometry_changes_by_group':dict(Counter(r['group'] for r in changed)),'exif_orientation_counts':dict(Counter(r['exif_orientation'] for r in geom)),'branch_jpeg_sampling_counts':dict(Counter(str(r.get('jpeg_sampling')) for r in branches if r['branch'] in ('J80','J80R21'))),'matrix_dev_base_intersection':len(matrix_intersection),'DDA_legacy_raw_gap_per_checkpoint_BJR':2257*3,'DDA_legacy_raw_gap_per_checkpoint_E01':2257*4,'DDA_aligned_BJR_plus_full_B0_per_checkpoint':2257*3+len(changed),'DDA_aligned_E01_plus_full_B0_per_checkpoint':2257*4+len(changed),'nonDDA_E01_add_R_per_detector':2257,'nonDDA_aligned_x_J_crop_per_detector':len(changed)*2,'E02A_additional_q_scores_per_detector':2257*8,'new_blind_pool_verified':False,'independent_calibration_verified':False,'no_training_scoring_or_image_generation':True}
    dump('audit_summary.json',summary)
    summary['cropped_original_input_equivalence_proved']={d:len(changed_ids&v) for d,v in equivalent.items()}
    summary['aligned_BJR_plus_full_B0_missing']={d:2257*3+len(changed_ids-equivalent[d]) if d.startswith('dda_') else 363+len(changed_ids-equivalent[d]) for d in equivalent}
    summary['aligned_E01_plus_full_B0_missing']={d:n+2257 for d,n in summary['aligned_BJR_plus_full_B0_missing'].items()}
    # Supersede coarse file-difference budgets with the proved input-equivalence counts.
    summary['DDA_aligned_BJR_plus_full_B0_per_checkpoint']=summary['aligned_BJR_plus_full_B0_missing']['dda_author']
    summary['DDA_aligned_E01_plus_full_B0_per_checkpoint']=summary['aligned_E01_plus_full_B0_missing']['dda_author']
    summary['nonDDA_aligned_x_J_crop_per_detector']= {d:summary['aligned_BJR_plus_full_B0_missing'][d] for d in ('npr','univfd','rine4')}
    dump('audit_summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
