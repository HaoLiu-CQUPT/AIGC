"""Complete Chinese report and teacher-facing Markdown slide outline; retain failures."""
from common import *
import numpy as np
from a01_statistics import METHODS,PAIRS

def number(value,digits=4):
    try:return format(float(value),'.%df'%digits)
    except (ValueError,TypeError):return str(value)

def percent(value):return number(float(value)*100,2)+'%'
def auc_ci(row):return number(row['AUC'])+' ['+number(row['AUC_low'])+', '+number(row['AUC_high'])+']'
def interval(row):return ('%+.4f'%float(row['delta']))+' ['+number(row['low'])+', '+number(row['high'])+']'
def table(headers,rows):
    return ['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(str(v).replace('|','/') for v in row)+' |' for row in rows]

def verdict(delta):
    if float(delta['low'])>0:return '高于'
    if float(delta['high'])<0:return '低于'
    return '尚不能确认高于'

def cases():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    import shutil
    refs={r['id']:r for r in [json.loads(x) for x in (ROOT/'reference_manifest.jsonl').open()]}
    data=records();folder=ROOT/'cases';folder.mkdir(exist_ok=True)
    cond=json.loads((ROOT/'predictions/dda/conditions.json').read_text())
    score=np.load(ROOT/'predictions/dda/scores.npy',mmap_mode='r');valid=np.load(ROOT/'features/dda/main_valid.npy')
    a,=[i for i,r in enumerate(cond) if r['method']=='S_R' and r['seed']==20261014 and r['outer_fold']==0]
    b,=[i for i,r in enumerate(cond) if r['method']=='Hx_LR' and r['outer_fold']==0]
    pool=set(json.loads((ROOT/'case_pool.json').read_text())['ids'])
    entries=sorted([i for i,r in enumerate(data) if r['id'] in pool and valid[i]],key=lambda i:data[i]['id'])
    good=[i for i in entries if (score[i,a]>cond[a]['threshold'])==bool(data[i]['label']) and (score[i,b]>cond[b]['threshold'])!=bool(data[i]['label'])]
    bad=[i for i in entries if (score[i,a]>cond[a]['threshold'])!=bool(data[i]['label']) and (score[i,b]>cond[b]['threshold'])==bool(data[i]['label'])]
    if not good:good=[i for i in entries if (score[i,a]>cond[a]['threshold'])==bool(data[i]['label'])]
    if not bad:bad=[i for i in entries if (score[i,a]>cond[a]['threshold'])!=bool(data[i]['label'])]
    selected=[]
    if good:selected.append(('correct_or_repaired',good[0]))
    if bad:selected.append(('failure_or_new_error',bad[0]))
    with np.load(ROOT/'predictions/dda/case_responses.npz') as saved:
        response={str(sid):np.array(r) for sid,r in zip(saved['id'],saved['r'])}
    trace=[]
    for kind,i in selected:
        row=data[i];ref=refs[row['id']];figure,axes=plt.subplots(1,4,figsize=(12,3),gridspec_kw={'width_ratios':[1,1,1,.8]})
        for axis,branch,title in zip(axes[:3],['x','J80','R21'],['Aligned original','JPEG80 (4:2:0)','SD2.1 VAE PNG']):
            with Image.open(ref[branch+'_path']) as im:axis.imshow(im.convert('RGB'))
            axis.set_title(title,fontsize=10);axis.axis('off')
        axes[3].imshow(response[row['id']].reshape(8,4),cmap='coolwarm',aspect='auto');axes[3].set_title('Learned r (32 dims)',fontsize=9);axes[3].axis('off')
        truth='Fake' if row['label'] else 'Real';prediction='Fake' if score[i,a]>cond[a]['threshold'] else 'Real'
        figure.suptitle(row['generator']+' | Actual: '+truth+' | S_R: '+prediction+' | fixed seed20261014 outer0',fontsize=10)
        figure.tight_layout();path=folder/(kind+'.png');figure.savefig(path,dpi=160,bbox_inches='tight');plt.close(figure)
        trace.append({'kind':kind,'id':row['id'],'zip_path':row['zip_path'],'component_id':row['component_id'],'label':row['label'],
             'source_sha256':row['file_sha256'],'figure':str(path.relative_to(ROOT)),
             'S_R_condition':cond[a],'Hx_LR_condition':cond[b],'S_R_score':float(score[i,a]),'Hx_LR_score':float(score[i,b]),
             'r':response[row['id']].tolist(),
             'reference_paths':{k:ref[k] for k in ref if k.endswith('_path') or k.endswith('_sha256')},
             'selection':'first applicable ID in frozen pool; fixed DDA model, not best seed/model; illustrative only',
             'interpretation':'response coordinates have no identified physical meaning; displayed PNGs retain source image processing history'})
    dump(folder/'trace.json',trace)
    return trace

def main():
    audit=json.loads((ROOT/'audit_summary.json').read_text());ref=json.loads((ROOT/'reference_summary.json').read_text());config=json.loads((ROOT/'config.json').read_text())
    boot=json.loads((ROOT/'bootstrap/provenance.json').read_text());data=records();all_rows={};pairs={};features={};costs={}
    for det in DETECTORS:
        all_rows[det]=csvread(ROOT/'statistics'/det/'method_generator_metrics.csv');pairs[det]=csvread(ROOT/'statistics'/det/'paired_deltas.csv')
        features[det]=json.loads((ROOT/'features'/det/'summary.json').read_text());costs[det]=json.loads((ROOT/'statistics'/det/'summary.json').read_text())
    def metric(det,method,group='macro'):return next(r for r in all_rows[det] if r['method']==method and r['generator']==group)
    def delta(det,a,b,kind='AUC',group='macro'):return next(r for r in pairs[det] if r['candidate']==a and r['reference']==b and r['metric']==kind and r['generator']==group)
    full=ref['reference_success']==audit['valid_images'] and all(f['main_valid']==audit['valid_images'] for f in features.values())
    status='官方完整归档内全部可解码合法图评估完成' if full else '官方完整归档已审计；存在处理失败，方法成绩为共同有效子集'
    title='四个固定鉴伪器在官方完整 test 上的外部评估' if full else '官方完整 test 归档审计与四鉴伪器共同有效子集评估'
    lines=['# A01：'+title,'',status+'。全部实验计算在compute.example.invalid / researcher；本地只准备、同步和文件核验。','']
    summaries=[]
    for det in DETECTORS:
        sr=metric(det,'S_R');hx=metric(det,'Hx_LR');strong=delta(det,'S_R','Hx_LR');original=delta(det,'S_R','B0_raw_aligned');vae=delta(det,'S_R','S_J');structure=delta(det,'S_R','D_R')
        text=(f"**{det}：完整响应相对强原图基线{verdict(strong)}。** S_R宏AUC={number(sr['AUC'])}，Hx_LR={number(hx['AUC'])}；差值{interval(strong)}。"
              f"相对原模型差值{interval(original)}；VAE在JPEG之外的增量{interval(vae)}；相对直接拼接的差值{interval(structure)}。"
              f"实际Real宏误报率 S_R={percent(sr['FPR'])}、Hx_LR={percent(hx['FPR'])}；假图宏检出率分别{percent(sr['recall'])}、{percent(hx['recall'])}。")
        summaries.append(text);lines += [text,'']
    lines += ['差值与区间均基于固定模型的外部内容组件配对抽样；没有因结果更换seed、外折、模型、Scaler或阈值。判断重点是S_R能否超过Hx_LR与同结构S_X，不能只看相对原分类头的提升。','',
      '## 数据来源、完整范围和访问边界','',
      f"官方仓库：[AIGCDetectBenchmark](https://github.com/Ekko-zn/AIGCDetectBenchmark)。使用其指向的[ModelScope数据仓库](https://modelscope.cn/datasets/aemilia/AIGCDetectionBenchmark/files)当前冻结归档 AIGCDetectionBenchMark/test_set.zip，revision 88f342f3d3c6291dee09a556cbb6dbd89c2a6ce8。完整文件36,422,769,596字节，实际SHA256为44f21174fc6dc4be2090e27b281ca9ad36c155554e8088f9d3300ba5368aeb23；下载完成后及本次审计均已完整核验。",
      '', 'README的UI链接含test.zip；同一仓库当前完整树只列test_set.zip，两个test.zip候选路径返回404。没有声称对不存在的test.zip做过字节比较；实际评估范围由仓库现有完整归档与完整条目清单确定。', '',
      f"全归档{audit['N_entries']}个文件、17个生成器；成功解码{audit['valid_images']}，解码失败{audit['decode_failures']}。去重内容组件{boot['components']}，精确像素唯一图{audit['pixel_unique_valid']}。历史1600图标记={audit['historical_1600_count']}；保留其官方归属与历史标记，不以pilot替代全量。这是已研究基准上的外部评估，归档覆盖完整，实际评分范围以下表为准，不是新封存盲测。", '',
      f"内部近重复规则：{audit['screen']}。确认近重复关系{audit['near_relations']}；跨标签组件条目{audit['mixed_label_entries']}，没有按标签冲突或成绩静默删图。历史已见源路径{audit['seen_sources']}，当前缺失{audit['seen_missing']}；可用的历史声明文件哈希与当前可读源图像素哈希分别用于比对。缺失源图的像素关系及未穷尽的语义/近重复仍是限制。", '',
      '同一Real内容出现在不同生成器目录时，逐生成器评价保留其原归属，bootstrap共用组件权重。所有生成器使用自身官方Real对照；不替换为COCO。']
    rows=[]
    for broken in csvread(ROOT/'decode_failures.csv'):
        lines += ['', '原始损坏条目：`'+broken['zip_path']+'`；'+broken['failure']+'。保留原始字节及失败记录，不用其他COCO/Real图替换。']
    for gen in config['generators']:
        group=[r for r in data if r['generator']==gen]
        rows.append([gen,sum(r['label']==0 for r in group),sum(r['label']==1 for r in group),sum(r['decode_ok'] for r in group),len({r['component_id'] for r in group if r['decode_ok']})])
    lines += ['']+table(['生成器','Real文件','Fake文件','成功解码','内容组件'],rows)
    if (ROOT/'coverage_by_generator.csv').exists():
        coverage=csvread(ROOT/'coverage_by_generator.csv')
        lines += ['', '实际评分范围（每个鉴伪器所有方法使用同一交集，未完成项不视为正确或错误预测）：','']
        lines += table(['鉴伪器','生成器','有效Real','有效Fake','缺失Real','缺失Fake'],
            [[r[k] for k in ['detector','generator','effective_real','effective_fake','missing_real','missing_fake']] for r in coverage])
    overlap=[]
    for pool in sorted({p for r in data for p in r.get('seen_pools',[])}):
        matched=[r for r in data if pool in r.get('seen_pools',[])]
        overlap.append([pool,len(matched),len({r['component_id'] for r in matched}),sum(r['label']==0 for r in matched),sum(r['label']==1 for r in matched)])
    lines += ['', '与历史已见池的文件/解码像素精确重叠（池之间可以重叠，计数不能相加解释为独立图数）：','']
    lines += table(['历史池','本轮重叠条目','重叠内容组件','Real条目','Fake条目'],overlap)
    lines += ['', '## 冻结框架、模型及阈值','',
      '主三路为同视野x、JPEG80(x)、纯SD2.1 VAE重建R21(x)。VAE采用原posterior sample、每稳定ID的SHA256种子、fp16、中心裁至8倍数、uint8截断；R21仅存PNG，不加后置JPEG。JPEG固定q80/4:2:0/非渐进/不优化。PNG储存不消除源图JPEG历史。', '',
      '每个鉴伪器保留原完整模型及分类头前表示：DDA作者权重1024维且保留LoRA；NPR512维；UnivFD768维；RINE-4class完整聚合后1024维。原参数全部冻结；各自保持原生预处理。h经对应模型自身训练侧Scaler，再经共享P(d→32)+ReLU、两个关系编码器(64→16)+ReLU，拼成r32，由独立MLP32→16→1融合。', '',
      'S_X=(x,x,x)，S_J=(x,J,x)，S_V=(x,x,R)，S_R=(x,J,R)均使用历史从头训练的各自模型。Hx_LR只读h_x；D_R为共享P后三路96维直接拼接、96→27→1，参数比S多22，近似容量匹配。不能将提升全部解释为参考或特定隐坐标的物理机制。', '',
      'DDA的S来自R00；另三检测器S来自R01；D_R/Hx_LR来自R02，DDA缺失对照已于10月19日仅在原2257图/2010组DEV补齐：135次D_R拟合、105次LR拟合。本日没有重训这些模型。320个实际outer模型/Scaler已在TEST性能前逐一重载，DEV二进制预测逐位一致，阈值均由各自训练侧四inner OOF Real恢复核对；原全部240个DDA拟合的重载证据与模型也保留在前日只读目录。', '',
      '每个S/D条件为5外折×3seed=15个固定模型，先每seed五外折指标均值，再三seed均值；Hx_LR仅五个确定性outer。B0_aligned是一套原头排序、五份冻结DEV阈值视图。B0_full另用全源图与原生预处理，二值指标标为原模型默认阈值0。所有判定严格score>自身阈值；Test不训练、不拟合Scaler、不选参数、不调阈值。5%仅是开发侧校准目标，不保证外部误报。', '',
      '## 主结果与强原图比较','', '下表AUC为固定模型指标均值；并非把外折/seed分数集成，也不把同一测试集重复15次增加独立样本。宏平均对17个生成器等权；排除ProGAN的兼容宏平均覆盖其余16个实际目录，不称严格未见。区间为95%外部组件抽样区间。']
    for det in DETECTORS:
        lines += ['', '### '+det, '']
        main=[]
        for method in METHODS:
            r=metric(det,method);ex=metric(det,method,'macro_excluding_ProGAN')
            main.append([method,auc_ci(r),number(ex['AUC']),r['worst_group']+' '+number(r['worst_group_AUC']),percent(r['FPR']),percent(r['recall']),percent(r['ACC']),percent(r['bAcc'])])
        lines += table(['方法','宏AUC [95%CI]','排除ProGAN宏AUC','最差组AUC','Real宏FPR','Fake宏检出率','宏ACC','宏bAcc'],main)
        lines += ['', '预登记的主要及补充配对比较：','']
        comparisons=[]
        for a,b in PAIRS:
            row=[a+' − '+b,interval(delta(det,a,b))]
            for m in ['FPR','recall','bAcc']:
                row.append('—（只比较AUC）' if b=='B0_raw_full' else interval(delta(det,a,b,m)))
            comparisons.append(row)
        lines += table(['配对','宏AUC差 [CI]','宏FPR差 [CI]','宏检出率差 [CI]','宏bAcc差 [CI]'],comparisons)
        lines += ['', '三个seed全部保留，表中是每seed五outer指标均值；确定性LR不复制成三个seed：','']
        seedrows=csvread(ROOT/'statistics'/det/'seed_macro_metrics.csv')
        lines += table(['方法','seed','宏AUC','宏FPR','宏检出率','宏bAcc'],[[r['method'],r['seed'],number(r['macro_AUC']),percent(r['macro_FPR']),percent(r['macro_recall']),percent(r['macro_bAcc'])] for r in seedrows])
        lines += ['', '逐生成器完整方法表（各自官方Real，所有方法使用该检测器相同有效交集）：','']
        detail=[]
        for gen in config['generators']:
            for method in METHODS:
                r=metric(det,method,gen)
                detail.append([gen,method,r['nReal'],r['nFake'],r['content_components'],auc_ci(r),number(r['AP']),percent(r['FPR'])+' ['+percent(r['FPR_low'])+', '+percent(r['FPR_high'])+']',percent(r['recall']),percent(r['ACC']),percent(r['bAcc']),number(r['FP_model_mean'],2)])
        lines += table(['生成器','方法','Real','Fake','组件','AUC [CI]','AP','FPR [CI]','检出率','ACC','bAcc','FP模型均值'],detail)
    lines += ['', '## 失败、误报代价、成本及统计边界','',
      f"参考成功{ref['reference_success']}/{audit['valid_images']}个可解码图；VAE调用{ref['VAE_attempts']}，上限{config['N']}。编码/参考失败逐项保留在reference_manifest与分片中，解码失败见decode_failures.csv。不同方法不单独删除失败图。"]
    if (ROOT/'processing_failures.csv').exists():
        failed=csvread(ROOT/'processing_failures.csv')
        lines += ['', '失败范围在性能前审查并冻结，见PREPERFORMANCE_FAILURE_REVIEW.md和processing_failure_review.json。没有缩图、切块、改精度或重试以改变失败项；高分辨率失败可能改变Real构成，共同有效子集的结论不能外推到全部官方条目。全局组件抽样不重抽，投影到原定有效交集计算。', '']
        lines += table(['官方路径','阶段','鉴伪器','分支','失败原因'],
            [[r['zip_path'],r['stage'],r.get('detector',''),r['branch'],r['failure']] for r in failed])
    if (ROOT/'reference_recovery_audit.json').exists():
        lines += ['', '服务器期间重启，参考恢复审计见reference_recovery_audit.json及REFERENCE_INTERRUPTION_RECOVERY.md：已提交参考分片138240条，另390张完整PNG与sidecar核验后复用；3个已记账但未完整提交的VAE输出保留为系统中断失败，不重复调用。仅剩余未调用ID按相同冻结实现继续。原阶段进度保留；参考耗时和GPU峰值仅为最终续跑阶段，不能声称全生命周期峰值。']
    costrows=[]
    if (ROOT/'resource_flow_control.jsonl').exists():
        lines += ['', '资源控制记录见resource_flow_control.jsonl和resource_restart_summary.json：先暂挂三组特征进程，内存压力持续后将其已提交缓存fsync并结束本任务进程，随后也将DDA按同样方式保存并释放，使A01仅保留VAE运行；待参考结束后按原代码逐行核验缓存并逐一续算四个鉴伪器。已验证输出不重复，未提交调用仍保留并计入总预算。下表提取墙钟和torch峰值为最终运行阶段，包含等待/恢复；原中断阶段未保存精确torch显存峰值，不能将最终阶段峰值称为全程峰值。各阶段记录和中断前进度完整保留。']
    for det,feature in features.items():
        costrows.append([det,feature['main_valid'],audit['valid_images'],feature['native_forwards'],feature['budget'],feature['tensor_equivalence_reused'],number(feature['seconds'],1),number(feature['peak_allocated']/1024**3,2),feature['physical_gpu']])
    lines += ['']+table(['检测器','主表有效图','可解码图','实际基础单图前向','预算上限','精确张量复用','最终阶段墙钟秒（含等待）','最终阶段峰值allocated GiB','物理GPU'],costrows)
    lines += ['', f"VAE最终续跑阶段墙钟{number(ref['seconds'],1)}秒，最终阶段GPU峰值allocated={number(ref['peak_allocated']/1024**3,2)} GiB；实际GPU UUID及库版本见config/reference_summary/features各contract。编码次数见pair_summary，前向每次调用与缓存来源见ledger/input_manifest。", '',
      f"bootstrap固定2000次、seed20261019，共{boot['components']}个外部内容组件；全方法、检测器、外折、seed同一抽样。跨生成器共享Real权重也相同。抽样只反映固定模型/阈值的外部内容不确定性，不包含训练、开发选择、校准或跨实验选择不确定性；多重比较未校正；四个鉴伪器不是模型总体的随机样本。两类缺席抽样不重抽，按NaN记录，逐指标有效/无效次数在完整CSV。", '',
      'FPR/检出率/ACC/bAcc均按各自冻结阈值计算；更多假图检出与更多真实图误报可能同时发生。FP模型均值可以非整数，实体模型的整数FP、逐生成器Wilson辅助区间与组件bootstrap区间均在per_model_generator_metrics.csv；有内容重复时主要解读组件区间，不把文件条目当独立内容。', '',
      '每模型、每生成器原始成绩和区间在statistics/<detector>/per_model_generator_metrics.csv；逐生成器配对区间在paired_deltas.csv；修正/新增错误数量及全部ID在error_transfers.csv和error_transfer_ids.csv.gz。native_baseline_all_available_images.csv另外保留原图基线所有可用合法图成绩。最差组同时报告聚合后最差组与各模型最差AUC均值，避免混淆聚合顺序。', '',
      '近重复/跨标签关系与历史重叠不按成绩删除；筛查不能证明全部语义内容独立。官方测试家族及原鉴伪器预训练语料存在已见或未知关系，不能把全部非ProGAN说成严格未见。当前结论仅限本次固定模型与冻结归档。']
    trace=cases();lines += ['', '## 可追溯展示样例','', '展示固定DDA S_R seed20261014 outer0及同外折Hx_LR；来自性能前冻结的候选池，按ID取首个适用修正/失败案例，不选择最好seed或检测器；不能当作总体提升证据。']
    for item in trace:
        lines += ['', '!['+item['kind']+']('+item['figure']+')', '',
          f"{item['kind']}：ID `{item['id']}`；官方路径 `{item['zip_path']}`；标签={item['label']}；S_R raw={number(item['S_R_score'])}（阈值{number(item['S_R_condition']['threshold'])}），Hx_LR raw={number(item['Hx_LR_score'])}（阈值{number(item['Hx_LR_condition']['threshold'])}）。完整源图/特征/模型/Scaler哈希与r32见cases/trace.json。r坐标未被识别为确定物理机制。"]
    lines += ['', '## 交付与复现','',
      '本轮目录：`/srv/aigc/DDA_data/eval/results/A01_aigc_official_full_test_20261020`；本地同名结果目录。此前10月19日目录是已完成DEV和下载的只读来源，其阻塞报告属于历史阶段，不能视作本轮最终状态。', '',
      'code/config/image_lock/preperformance_lock冻结范围、权重/Scaler/阈值来源与主要比较；所有320外挂模型在Test前DEV精确重载，在外部评分落盘后再次重载验证固定首/末有效样本并保持原分片批形状，逐位复现分数。完整分片NPZ包含ID、生成器、标签、组件、score/probability/阈值/预测、条件标识及feature索引；conditions.json关联每个模型/Scaler/fold/seed和哈希。', '',
      '大规模源图、派生图与h留在远端；large_cache_index.csv提供完整路径/大小/哈希，reference/data/input manifests提供逐键映射，REPRODUCE.md说明依赖与重建。完整新增模型已在前日归档同步保留，readonly_before/after关联本轮实际只读依赖。最终历史只读核验、全新源图哈希复核及本地逐文件SYNC_VERIFICATION为交付边界。', '',
      '本轮完成后停止，不自动调参、选择新seed或运行其他实验。']
    (ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    ppt=['# A01 向老师汇报用摘要','', '## 1. 研究问题','',
         '在原图之外加入JPEG参考和SD2.1 VAE重建参考，学习两类处理响应，再用独立MLP判断真假。重点检验参考是否超过强原图基线，而非只超过旧分类头。', '',
         '## 2. 框架和训练边界','', '原图 / JPEG80 / 纯VAE重建 → 同一个冻结鉴伪器 → 头前特征 → 共享投影与两个关系编码器 → 32维学习响应 → 独立MLP。四个鉴伪器分别评估。只用原DEV训练的外折模型和各自Scaler/开发阈值，test没有训练或调阈值。', '',
         '## 3. 数据规模和完整性','', f"官方完整归档36.42GB，完整SHA256通过；17个生成器、{audit['N_entries']}个文件，{audit['valid_images']}个可解码图。旧1600图没有替代全量。本轮覆盖状态：{status}。重复内容按组件一起抽样，各生成器仍使用官方各自Real。", '',
         '## 4. 四个鉴伪器的主要结果','']
    if not full:
        ppt.insert(ppt.index('## 4. 四个鉴伪器的主要结果'),
            '有效范围：'+ '；'.join(det+' '+str(features[det]['main_valid'])+'/'+str(audit['N_entries']) for det in DETECTORS)+'。除原始损坏外还有全尺寸VAE显存失败及服务器重启时未提交的参考输出；不能把这些子集成绩称为完整test成绩。逐路径缺失见REPORT.md与processing_failures.csv。')
    ppt += table(['鉴伪器','原模型宏AUC','强原图Hx_LR','完整响应S_R','S_R−Hx_LR [95%CI]','S_R实际宏FPR'],
       [[det,number(metric(det,'B0_raw_aligned')['AUC']),number(metric(det,'Hx_LR')['AUC']),number(metric(det,'S_R')['AUC']),interval(delta(det,'S_R','Hx_LR')),percent(metric(det,'S_R')['FPR'])] for det in DETECTORS])
    ppt += ['', '## 5. 能否证明参考有效','']+summaries+['', '正向区间表示本次固定模型在内容抽样下较稳定的改善；跨0表示不能确认优势，不能当作已经有效。退化和误报增加也完整保留。', '',
       '## 6. VAE与结构贡献','']
    ppt += table(['鉴伪器','VAE增量：S_R−JPEG-only','结构：S_R−直接拼接','同结构参考：S_R−S_X'],
       [[det,interval(delta(det,'S_R','S_J')),interval(delta(det,'S_R','D_R')),interval(delta(det,'S_R','S_X'))] for det in DETECTORS])
    ppt += ['', '## 7. 展示成功和失败样例','', '样例使用预先固定的模型和候选池，完整路径及哈希可追溯；不能把个例作为总体提升证据。']
    for item in trace:ppt += ['', '!['+item['kind']+']('+item['figure']+')', '', item['zip_path']]
    ppt += ['', '## 8. 结论边界','',
       '所有seed和外折均保留，指标先五外折平均再三seed平均，不是预测集成。2000次内容组件配对bootstrap共用抽样；区间不含重训/校准/开发选择不确定性，多重比较未校正。开发5%误报目标不保证外部误报。基准此前已研究，不称新盲测；学到的响应坐标不宣称有确定物理意义。', '',
       '完整报告与逐生成器、逐模型、误报/检出率、ACC/bAcc和失败项见REPORT.md及统计CSV。完成A01后停止，不自动扩展实验。']
    (ROOT/'PPT_SUMMARY.md').write_text('\n'.join(ppt)+'\n',encoding='utf-8')
    dump(ROOT/'report_status.json',{'full_valid_source_coverage':full,'status':status,'trace_examples':len(trace),'test_metrics_complete':True})
    print('REPORTS_WRITTEN',status,flush=True)

if __name__=='__main__':main()
