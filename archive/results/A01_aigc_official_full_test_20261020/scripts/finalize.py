"""Readonly/source revalidation, complete metadata delivery and remote cache index."""
from common import *
import concurrent.futures,tarfile,subprocess

def main():
    started=time.time()
    for det in DETECTORS:
        assert json.loads((ROOT/'statistics'/det/'summary.json').read_text())['status']=='COMPLETE'
        assert json.loads((ROOT/'predictions'/det/'summary.json').read_text())['external_reloaded_learning_models']==80
    historical=csvread(ROOT/'readonly_before.csv')
    def check(r):
        actual=sha(r['path']);assert actual==r['sha256'],'Readonly dependency changed: '+r['path']
        return {'path':r['path'],'before_sha256':r['sha256'],'after_sha256':actual,'equal':True}
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        verified=[]
        for i,r in enumerate(pool.map(check,historical)):
            verified.append(r)
            if i%5000==0:print('AFTER_HISTORY',i,len(historical),flush=True)
    csvwrite(ROOT/'readonly_after.csv',verified)
    dump(ROOT/'historical_readonly_validation.json',{'all_equal':True,'files':len(verified),'before_sha256':sha(ROOT/'readonly_before.csv'),'after_sha256':sha(ROOT/'readonly_after.csv')})
    data=records();source_rows=[{'path':r['source_path'],'sha256':r['file_sha256']} for r in data if r.get('source_path')]
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        sources=[]
        for i,r in enumerate(pool.map(check,source_rows)):
            sources.append(r)
            if i%20000==0:print('AFTER_SOURCE',i,len(source_rows),flush=True)
    csvwrite(ROOT/'source_after.csv',sources)
    dump(ROOT/'source_readonly_validation.json',{'all_equal':True,'files':len(sources),'evidence_sha256':sha(ROOT/'source_after.csv')})
    cache={str(ARCHIVE):{'path':str(ARCHIVE),'bytes':ARCHIVE.stat().st_size,'sha256':json.loads((ROOT/'archive_verified.json').read_text())['sha256'],'role':'official_complete_archive'}}
    for r in data:
        if r.get('source_path'):cache[r['source_path']]={'path':r['source_path'],'bytes':Path(r['source_path']).stat().st_size,'sha256':r['file_sha256'],'role':'official_source'}
    for line in (ROOT/'reference_manifest.jsonl').open():
        r=json.loads(line)
        for branch in ['x','J80','R21']:
            path=r.get(branch+'_path')
            if path:cache[path]={'path':path,'bytes':Path(path).stat().st_size,'sha256':r[branch+'_sha256'],'role':branch}
    for det in DETECTORS:
        s=json.loads((ROOT/'features'/det/'summary.json').read_text())
        path=ROOT/'features'/det/'features.npy'
        cache[str(path)]={'path':str(path),'bytes':path.stat().st_size,'sha256':s['feature_array_sha256'],'role':'native_h_'+det}
    csvwrite(ROOT/'large_cache_index.csv',list(cache.values()))
    (ROOT/'REPRODUCE.md').write_text('''# A01 重建说明

全部图像、模型、统计运算在compute.example.invalid / researcher执行。Python为/home/researcher/miniconda3/envs/dda/bin/python，使用-B避免写入历史源码目录。不要重新训练已有合格模型或在TEST拟合Scaler/阈值。

config、image_lock和preperformance_lock固定全部选择；model_catalog记录320个实际outer模型及各自Scaler、阈值和训练侧inner OOF来源。DDA新开发对照在前日A01目录，已完整本地同步；原模型/R00/R01/R02/前日A01文件均为只读依赖，路径、大小、前后哈希见readonly_before/after。

完整官方ZIP位于前日continuation_network_restored/data/test_set.zip，归档SHA256、全部条目、稳定ID、内容关系和失败见archive_verified、archive_entries与data_manifest。读取完整ZIP路径保留所有目录，不能回退到旧1600图范围。source_after复核所有新源图字节。

大规模源图、参考PNG/JPEG和h数组留服务器；large_cache_index为完整必要缓存的路径、大小和SHA256。reference_manifest及reference_shards关联每ID的三路路径/种子/哈希；features/<detector>/input_manifest关联每个分支的文件/像素/预处理张量/特征哈希及原图/历史缓存复用证明。feature_index=index*4+branch，分支顺序x/J80/R21/full；features.npy布局N×4×d，raw_logits.npy为N×4。full只用于原模型全视野对照。

已有完成缓存不得盲目重跑。需要重建时在另一目录按同冻结配置运行audit、freeze images、references和features；VAE必须posterior sample/fp16/原归一化顺序/中心8倍数裁剪/uint8 truncate/无后JPEG。GPU UUID在config按当时资源冻结；新设备重建应记录资源差异，不能改变图像契约或以TEST成绩选择。

predictions/<detector>/shard_*.npz包括逐ID原始score、probability、threshold、prediction、模型条件与feature索引；conditions.json把条件映射到模型/Scaler/fold/seed与哈希。AUC必须用原始score，不能逆sigmoid或按标签翻转方向。scores.npy是分片同一原始分数矩阵的冗余便捷视图。

bootstrap/component_order和component_weights为全检测器/方法共享的外部内容组件抽样，provenance记录PCG64/NumPy版本、seed20261019、2000次及精确算法。statistics保留全部逐模型、逐seed、逐生成器、宏/最差、配对区间、无效抽样及错误迁移ID。interval只包含固定模型/阈值的外部内容抽样不确定性。

外部重载使用首/末有效样本并重建原评分分片批形状，避免改变BLAS批形状造成假不一致；DEV所有320模型按原完整二进制记录逐位复核。cases响应与示例绑定预登记固定DDA模型，不跨模型解释坐标。

本地交付不复制几百GB图片/h；完整协议、代码、清单、压缩预测、统计、日志、报告和必要依赖索引全部同步并逐文件校验。交付tar不包含自身清单摘要、交付包描述或最终SYNC_VERIFICATION，避免循环哈希；这些小型校验文件随包另行交付。完成A01后停止，不自动调参或运行其他实验。
''',encoding='utf-8')
    import report
    report.main()
    status=json.loads((ROOT/'report_status.json').read_text())
    dump(ROOT/'completion.json',{'status':'COMPUTE_COMPLETE_SYNC_PENDING','scope':status['status'],'full_valid_source_coverage':status['full_valid_source_coverage'],
         'four_detectors':list(DETECTORS),'learning_outer_models':320,'source_and_history_readonly':True,'test_training':False,'test_scaler_fit':False,
         'test_threshold_tuning':False,'all_seeds_and_folds_retained':True,'follow_on_experiments':False,'finalize_seconds':time.time()-started})
    import shutil
    if (ROOT/'logs/pipeline.log').exists():shutil.copy2(ROOT/'logs/pipeline.log',ROOT/'logs/pipeline_snapshot_before_pack.log')
    exclude={'artifact_sha256.csv','artifact_manifest.json','delivery_archive.json','SYNC_VERIFICATION.json','delivery_status.json'}
    payload=[]
    for path in sorted(ROOT.rglob('*')):
        if not path.is_file():continue
        rel=path.relative_to(ROOT)
        if rel.parts[0] in ['source','references']:continue
        if path.name=='features.npy' and rel.parts[0]=='features':continue
        if path.name in exclude or path.suffix=='.pid' or '__pycache__' in rel.parts:continue
        if str(rel)=='logs/pipeline.log':continue # still open; deliver separately after process exit
        # Large duplicate scores.npy is reproducible directly from delivered NPZ shards.
        if path.name=='scores.npy' and rel.parts[0]=='predictions':continue
        payload.append({'path':str(rel),'bytes':path.stat().st_size,'sha256':sha(path)})
    csvwrite(ROOT/'artifact_sha256.csv',payload)
    dump(ROOT/'artifact_manifest.json',{'files':len(payload),'bytes':sum(r['bytes'] for r in payload),'manifest_sha256':sha(ROOT/'artifact_sha256.csv'),
         'large_remote_cache_index_sha256':sha(ROOT/'large_cache_index.csv'),'compute_complete':True,'local_sync':'must be verified separately'})
    archive=ROOT.parent/(ROOT.name+'_delivery.tar.gz')
    with tarfile.open(archive,'w:gz',compresslevel=3) as tar:
        for row in payload:tar.add(ROOT/row['path'],arcname=ROOT.name+'/'+row['path'],recursive=False)
        for name in ['artifact_sha256.csv','artifact_manifest.json']:tar.add(ROOT/name,arcname=ROOT.name+'/'+name,recursive=False)
    dump(ROOT/'delivery_archive.json',{'path':str(archive),'bytes':archive.stat().st_size,'sha256':sha(archive),'payload_manifest_sha256':sha(ROOT/'artifact_sha256.csv')})
    print('DELIVERY_ARCHIVE_READY',archive.stat().st_size,flush=True)

if __name__=='__main__':main()
