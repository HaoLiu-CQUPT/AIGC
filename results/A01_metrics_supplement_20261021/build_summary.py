"""Present already-computed A01 metrics; no fitting, scoring or statistics runs."""
from pathlib import Path
import csv,hashlib,json,shutil

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'A01_aigc_official_full_test_20261020'
DETECTORS={'dda':'DDA 作者权重','npr':'NPR','univfd':'UnivFD','rine4':'RINE-4class'}
METHODS=['B0_raw_aligned','Hx_LR','S_X','S_J','S_V','S_R','D_R']
NAMES={'B0_raw_aligned':'原分类头（同视野）','Hx_LR':'原图特征＋LR','S_X':'同结构原图','S_J':'JPEG-only','S_V':'VAE-only','S_R':'完整响应','D_R':'直接拼接'}
PAIRS=['B0_raw_aligned','Hx_LR','S_X','S_J','D_R']

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def read(p):
    with p.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))

def table(headers,rows):
    return ['| '+' | '.join(headers)+' |','| '+' | '.join('---' for _ in headers)+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows]

def pct(v):return f'{float(v)*100:.2f}%'
def ci(r,m):return f"{pct(r[m])} [{pct(r[m+'_low'])}, {pct(r[m+'_high'])}]"
def delta(r):return f"{float(r['delta'])*100:+.2f} [{float(r['low'])*100:+.2f}, {float(r['high'])*100:+.2f}]"

def main():
    assert not (ROOT/'DELIVERY_VERIFICATION.json').exists(),'Completed supplement is immutable'
    original=read(SOURCE/'artifact_sha256.csv');expected={r['path']:r for r in original}
    provenance=[];metrics={};pairs={}
    (ROOT/'sources').mkdir(exist_ok=True)
    for d in DETECTORS:
        for filename in ['method_generator_metrics.csv','paired_deltas.csv']:
            rel=f'statistics/{d}/{filename}';p=SOURCE/rel
            assert sha(p)==expected[rel]['sha256'] and p.stat().st_size==int(expected[rel]['bytes'])
            q=ROOT/'sources'/f'{d}_{filename}';shutil.copyfile(p,q)
            provenance.append(dict(path=str(p),sha256=sha(p),copy=str(q.relative_to(ROOT)),original_payload_sha256=expected[rel]['sha256']))
        metrics[d]={(r['generator'],r['method']):r for r in read(ROOT/'sources'/f'{d}_method_generator_metrics.csv')}
        pairs[d]={(r['generator'],r['candidate'],r['reference'],r['metric']):r for r in read(ROOT/'sources'/f'{d}_paired_deltas.csv')}
    base=[
        '# A01 多指标补充汇总', '',
        '本文件只整理原 A01 已计算并落盘的结果，没有重新训练、评分、计算统计或调整阈值。原始已核验归档保持只读。', '',
        '官方完整归档 152598 条、17 个生成器；四个鉴伪器的共同有效集均为 152581 张。17 条失败为 1 张源图损坏、13 张全尺寸 VAE 显存不足、3 张服务器重启时参考输出未完整提交。所有成绩属于共同有效子集。', '',
        '各指标先对每个固定模型分别计算，再按既定外折与 seed 规则平均；17 个生成器等权宏平均。学习方法先五外折再三 seed；确定性 LR 只有五外折；原分类头只有一套排序，二值指标平均五份训练侧阈值视图。不是预测集成，也不是把全部文件混在一起计算总体准确率。', '',
        'ACC、bAcc、检出率和误报率均使用各自冻结的开发阈值，严格 score>threshold。此处原分类头为 B0_raw_aligned，不把它与全视野、默认 0 阈值的 B0_raw_full 混为一谈。原始默认阈值附表仍见原 A01 报告。', '',
        '指标读法：ACC=全部判对比例；bAcc=真图判对率与假图判对率各占一半；假图检出率=假图中抓到的比例；真图误报率=真图中误判为假的比例（越低越好）；AUC=分数区分真假的排序能力；AP=精确率-召回率曲线的平均精度。', '',
        '本测试各生成器真假数量基本平衡，因此 ACC 和 bAcc 接近。AUC/AP 无需指定单一阈值；二值指标体现冻结阈值下实际会怎样判，不能只凭 AUC 的提升替代准确率和误报判断。', '',
        '## 原分类头与完整框架', '',
    ]
    overview=[]
    for d,name in DETECTORS.items():
        for m in ['B0_raw_aligned','S_R']:
            r=metrics[d]['macro',m]
            overview.append([name,NAMES[m],ci(r,'ACC'),ci(r,'bAcc'),pct(r['recall']),pct(r['FPR'])])
    base+=table(['鉴伪器','方法','宏ACC [95%CI]','宏bAcc [95%CI]','宏假图检出率↑','宏真图误报率↓'],overview)
    base+=['', '四个鉴伪器的完整响应在宏 ACC 和 bAcc 上也都低于原分类头，结论并非只由 AUC 决定。DDA 虽减少误报，却漏掉更多假图；另外三个相对原头同时出现误报增加和检出率下降。', '', '## 全部固定方法', '']
    for d,name in DETECTORS.items():
        base+=['### '+name, '']
        rows=[]
        for m in METHODS:
            r=metrics[d]['macro',m]
            rows.append([NAMES[m],f"{float(r['AUC']):.4f}",f"{float(r['AP']):.4f}",ci(r,'ACC'),ci(r,'bAcc'),ci(r,'recall'),ci(r,'FPR')])
        base+=table(['方法','宏AUC↑','宏AP↑','宏ACC [CI]↑','宏bAcc [CI]↑','宏假图检出率 [CI]↑','宏真图误报率 [CI]↓'],rows)+['']
    base+=['## 配对差异：完整响应减去对照', '',
        '下表直接读取原 paired_deltas.csv，全部单位为百分点，括号为原 2000 次内容组件配对 bootstrap 的 95% 区间。ACC/bAcc/检出率为正通常更好；误报率为正表示误报更多。', '']
    rows=[]
    for d,name in DETECTORS.items():
        for ref in PAIRS:
            rows.append([name,'完整响应 − '+NAMES[ref]]+[delta(pairs[d]['macro','S_R',ref,m]) for m in ['ACC','bAcc','recall','FPR']])
    base+=table(['鉴伪器','配对','ΔACC [CI]','ΔbAcc [CI]','Δ假图检出率 [CI]','Δ真图误报率 [CI]'],rows)
    interpretation=[
        'DDA：完整响应 ACC 82.29%，原头 84.42%，同结构原图 86.21%。相对原头，误报降低约 3.14 个百分点，但假图检出率下降约 7.42 个百分点。相对直接拼接，虽然 AUC 更高，ACC 却下降约 0.26 个百分点。',
        'NPR：完整响应 ACC 59.65%，原头 88.32%；假图检出率只有 41.71%。超过 Hx_LR 不足以说明参考成功，因为原头、同结构原图和 JPEG-only 都更强。',
        'UnivFD：完整响应 ACC 62.72%，原头 81.72%；完整响应虽比同结构原图 AUC 略高，ACC 却低约 1.62 个百分点。',
        'RINE-4class：完整响应 ACC 85.61%，原头 87.88%。相对 JPEG-only，AUC 增加约 2.29 个百分点，ACC 只增加约 0.34 个百分点，同时假图检出率增加约 6.95、真图误报率增加约 6.28 个百分点。这是更容易判成假的取舍，不能只讲排序提升。相对直接拼接，完整响应 ACC 增加约 0.94 个百分点。',
    ]
    base+=['', '## 大白话解读', '']
    for x in interpretation:base+=[x,'']
    base+=['区间只反映固定模型和固定阈值的外部内容抽样不确定性，不包含重新训练、开发选择或校准不确定性；多重比较未校正。未改变任何模型、seed、外折、有效集合或阈值。', '',
        '逐生成器与全部区间见本目录 sources/*_method_generator_metrics.csv；全部原配对差异见 sources/*_paired_deltas.csv。原始全套逐模型、逐 seed、逐图结果仍在 [A01 原始报告](../A01_aigc_official_full_test_20261020/REPORT.md)及同目录结果中。']
    (ROOT/'METRICS_SUMMARY.md').write_text('\n'.join(base)+'\n',encoding='utf-8')
    ppt=['# A01 多指标汇报摘要', '',
        '## 1. 本次补充什么', '',
        '在原有 AUC/AP 之外，把 ACC、平衡准确率、假图检出率、真图误报率放在同一张表里。使用同一次 A01 的现有结果，没有重跑实验或调阈值。', '',
        '## 2. 数据与比较口径', '',
        '官方 17 个生成器，归档 152598 条；共同有效集 152581 张，17 条失败完整保留。各生成器等权宏平均，所有外折和 seed 保留。二值指标使用各自冻结开发阈值。', '',
        '## 3. 实际判得怎么样', '']+table(['鉴伪器','方法','ACC [95%CI]','bAcc [95%CI]','假图检出率','真图误报率'],overview)
    ppt+=['', '## 4. 怎样解读', '']
    for x in interpretation:ppt+=[x,'']
    ppt+=['## 5. 结论', '',
        '四个完整框架在 AUC、ACC 和 bAcc 上均未超过原分类头。RINE 在外挂模型内部有参考增益，但仍有误报代价，且原头更强。本轮不支持把完整框架作为普遍优于原模型的替代方案。', '',
        'ACC 是判对多少；假图检出率是漏掉多少假图；误报率是真图被冤枉多少。需要同时报告，不能只报一个最高指标。', '',
        '完整固定方法、配对差异与区间见 [多指标汇总](METRICS_SUMMARY.md)。原动机、架构和两个可追溯案例见 [原汇报摘要](../A01_aigc_official_full_test_20261020/PPT_SUMMARY.md)。']
    (ROOT/'PPT_SUMMARY.md').write_text('\n'.join(ppt)+'\n',encoding='utf-8')
    for item in provenance:assert sha(Path(item['path']))==item['sha256']
    (ROOT/'provenance.json').write_text(json.dumps(dict(source=str(SOURCE),sources=provenance,original_archive_unchanged=True,
        new_training_calls=0,new_scoring_calls=0,new_statistical_computation=False,threshold_changes=0,
        action='Formatting and explaining previously computed metrics and intervals only'),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    files=[dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(ROOT.rglob('*')) if p.is_file() and p.name!='artifact_sha256.csv']
    with (ROOT/'artifact_sha256.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['path','bytes','sha256']);w.writeheader();w.writerows(files)
    print('METRICS_SUPPLEMENT_WRITTEN',len(files),flush=True)

if __name__=='__main__':main()
