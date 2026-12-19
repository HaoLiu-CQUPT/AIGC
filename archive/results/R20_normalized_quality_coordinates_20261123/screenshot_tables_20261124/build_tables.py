"""Server-side statistics and screenshot-style PNG tables for R20 + frozen R17."""
from pathlib import Path
import hashlib
import json
import math
import textwrap

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT=Path('/srv/aigc/DDA_data/eval/results')
R20=ROOT/'R20_normalized_quality_coordinates_20261123'
R17=ROOT/'R17_tcn8_controlled_ablation_20261118'
OUT=R20/'screenshot_tables_20261124'
OUT.mkdir(exist_ok=True)
DETECTORS={'dda':'DDA','univfd':'UnivFD','rine4':'RINE','fatformer':'FatFormer','c2pclip':'C2P-CLIP'}
METRICS=['AUC','AP','ACC','BACC','precision','F1']
FULL=['AUC','AP','ACC','BACC','TNR','TPR','FPR','precision','F1']
DISPLAY={'precision':'Precision','F1':'F1'}
DATASETS={'a01':('AIGCDetectBenchmark · 17 生成器 · 152,581 张 · 保留 17 张历史排除',152581),
          'genimage':('GenImage 固定子集 · 8 生成器 · 99,991 张 · 排除 9 张已知 DDA 开发重叠',99991)}
METHODS=[('native_full','原图原分类头'),('R05_full_framework','R05 完整框架'),
         ('baseline','八档差分 TCN 去 VAE + Lsup'),
         ('quality_gaps','质量编码 · 旧加权间距（未归一化）'),
         ('uniform01','质量编码 · 等间距归一化 [0,1]'),
         ('weighted01','质量编码 · 加权间距归一化 [0,1]'),
         ('alpha_000','共享 α · 初始 0'),('alpha_010','共享 α · 初始 0.1'),
         ('conv1_k3','Conv1d · 1 层 × 核 3'),('conv1_k5','Conv1d · 1 层 × 核 5'),
         ('conv1_k7','Conv1d · 1 层 × 核 7'),('conv2_k5','Conv1d · 2 层 × 核 5'),
         ('conv2_k7','Conv1d · 2 层 × 核 7'),('conv3_k3','Conv1d · 3 层 × 核 3'),
         ('conv3_k5','Conv1d · 3 层 × 核 5'),('conv3_k7','Conv1d · 3 层 × 核 7'),
         ('pixel_residual','像素残差 · 原图减 JPEG')]
LABELS=dict(METHODS)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):return json.loads(p.read_text(encoding='utf8'))


def load(root,name):
    completion=read(root/'completion.json')
    p=root/name
    assert sha(p)==completion['files'][name],p
    return pd.read_csv(p)


def code(scaler,name):
    return name if name in ['native_full','R05_full_framework'] else f'{scaler}_{name}'


old=load(R17,'per_seed_generator_metrics.csv')
new=load(R20,'per_seed_generator_metrics.csv')
old=old[old.dataset.isin(DATASETS)].copy()
new=new[new.dataset.isin(DATASETS)].copy()
records=[]
data_sources={}
for scaler in ['r16','r13']:
    for name,label in METHODS:
        variant=code(scaler,name)
        source=new if variant in set(new.variant) else old
        frame=source[(source.scaler==scaler)&(source.variant==variant)].copy()
        assert len(frame)>0,(scaler,name)
        frame['method']=name
        frame['label']=label
        frame['source_experiment']='R20' if source is new else 'R17'
        records.append(frame)
        data_sources[scaler,variant]=frame.source_experiment.iloc[0]
detail=pd.concat(records,ignore_index=True)
assert not detail.duplicated(['detector','dataset','scaler','method','seed','group']).any()
assert len(detail)==14210,len(detail)
for (det,dataset,scaler,method),frame in detail.groupby(['detector','dataset','scaler','method']):
    n=1 if method=='native_full' else 3
    assert len(frame.seed.unique())==n
    assert set(frame[frame.group=='ALL'].N)=={DATASETS[dataset][1]},(det,dataset,scaler,method)
    expected_groups=19 if dataset=='a01' else 10
    assert len(frame)==n*expected_groups
    assert set(frame.threshold_logit)=={0}
detail.to_csv(OUT/'完整逐seed逐生成器指标及混淆矩阵.csv',index=False)
keys=['detector','dataset','scaler','method','label','group']
summary=detail.groupby(keys,sort=False)[FULL].mean().reset_index()
summary.to_csv(OUT/'完整指标_三seed均值.csv',index=False)

# Assert the historical methods shared by R17/R20 agree before mixing table rows.
a=load(R17,'summary_seed_mean.csv')
b=load(R20,'summary_seed_mean.csv')
b=b[b.detector.isin(DETECTORS)]
for scaler in ['r13','r16']:
    for name in ['baseline','quality_gaps']:
        variant=code(scaler,name)
        left=a[(a.variant==variant)&a.dataset.isin(DATASETS)].set_index(['detector','dataset','group']).sort_index()
        right=b[(b.variant==variant)&b.dataset.isin(DATASETS)].set_index(['detector','dataset','group']).sort_index()
        assert left.index.equals(right.index)
        assert np.allclose(left[FULL],right[FULL],atol=1e-12,rtol=0)

pairs=load(R20,'per_seed_paired_differences.csv')
pairs=pairs[pairs.dataset.isin(DATASETS)].copy()
pairs.to_csv(OUT/'新坐标相对各对照_逐seed完整差值.csv',index=False)
ps=load(R20,'paired_seed_mean.csv')
ps=ps[ps.dataset.isin(DATASETS)&(ps.detector!='five_detector_equal')].copy()
ps.to_csv(OUT/'新坐标相对各对照_三seed平均差值.csv',index=False)

REGULAR='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
BOLD='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
def font(size,bold=False):return ImageFont.truetype(BOLD if bold else REGULAR,size)
INK='#20334B';MUTED='#58708F';RED='#D21A18';BLUE='#DEE9F5';PALE='#F5F8FC';NEW='#EAF4EE'
W=1800;M=32;METHOD_W=640;ROW=47;HEADER=46;BAND=45
COL=(W-2*M-METHOD_W)/6
audit=[]


def table_rows(det,dataset,scaler):
    frame=summary[(summary.detector==det)&(summary.dataset==dataset)&(summary.scaler==scaler)&(summary.group=='MACRO')]
    assert len(frame)==17
    return [frame[frame.method==name].iloc[0] for name,_ in METHODS]


def draw(det,scaler):
    title_h=175
    section_h=BAND+HEADER+len(METHODS)*ROW
    footer_h=255
    H=title_h+2*section_h+40+footer_h
    im=Image.new('RGB',(W,H),'white')
    d=ImageDraw.Draw(im)
    d.text((M,18),f'R20 · {DETECTORS[det]} 对比表',font=font(52,True),fill=INK)
    d.text((M,91),'生成器等权 MACRO（%）；外挂为三个 seed 的指标均值，非预测集成。',font=font(29),fill=MUTED)
    d.text((M,132),f'{scaler.upper()} scaler；0 真 / 1 假，固定 p_fake > 0.5 判假；绿色为本轮新坐标。',font=font(29),fill=MUTED)
    y=title_h
    for dataset,(title,n) in DATASETS.items():
        d.rectangle((M,y,W-M,y+BAND),fill=BLUE)
        d.text((M+8,y+3),title,font=font(29,True),fill=INK)
        y+=BAND
        d.rectangle((M,y,W-M,y+HEADER),fill='#EDF3FA')
        d.text((M+8,y+4),'方法',font=font(30,True),fill=INK)
        for j,metric in enumerate(METRICS):
            x=M+METHOD_W+(j+.5)*COL
            d.text((x,y+4),DISPLAY.get(metric,metric)+' ↑',font=font(29,True),fill=INK,anchor='mt')
        y+=HEADER
        rows=table_rows(det,dataset,scaler)
        best={m:max(float(r[m]) for r in rows) for m in METRICS}
        for i,((name,label),r) in enumerate(zip(METHODS,rows)):
            bold=name in ['native_full','R05_full_framework','baseline','weighted01']
            fill=NEW if name in ['uniform01','weighted01'] else (BLUE if name=='baseline' else (PALE if i%2==0 else 'white'))
            d.rectangle((M,y,W-M,y+ROW),fill=fill)
            ff=font(30,bold)
            assert d.textlength(label,font=ff)<METHOD_W-16,label
            d.text((M+8,y+3),label,font=ff,fill=INK)
            for j,metric in enumerate(METRICS):
                value=float(r[metric])
                winner=math.isclose(value,best[metric],abs_tol=1e-12,rel_tol=0)
                x=M+METHOD_W+(j+.5)*COL
                d.text((x,y+3),f'{100*value:.2f}',font=font(31,winner or bold),fill=RED if winner else INK,anchor='mt')
                audit.append(dict(detector=det,dataset=dataset,scaler=scaler,method=name,metric=metric,
                                  value=value,display=f'{100*value:.2f}',highlighted=winner))
            y+=ROW
        d.line((M,y,W-M,y),fill='#9CB2CC',width=2)
        y+=40
    foot=[
        '红色：本表同一测试集各列最优（未舍入数值比较）；显示同分不一定精确并列。',
        '旧加权坐标未重新归一化；新等间距为 (75−q)/35；新加权为累计间距除以 9.5。',
        '原头整体冻结；R05 沿用既存完整框架权重；新坐标与历史消融分别标记，不混作同轮重训。',
        'GenImage 为既有固定子集，非官方完整评测分区；两套基准均已见，不称新盲测。',
        'BACC=(TNR+TPR)/2；TNR、TPR、FPR、混淆矩阵与完整配对差值另附。'
    ]
    if det in ['fatformer','c2pclip']:
        foot[2]='原头整体冻结；此鉴伪器的 R05 为旧完整结构在相应鉴伪器上的既存重训权重。'
    for line in foot:
        assert d.textlength(line,font=font(26))<=W-2*M,line
        d.text((M,y),line,font=font(26),fill=MUTED)
        y+=39
    assert y<=H,(y,H)
    folder=OUT/('R16主表' if scaler=='r16' else 'R13附表')
    folder.mkdir(exist_ok=True)
    p=folder/f'R20_{DETECTORS[det]}_{scaler}_双测试集对比.png'
    im.save(p)
    # Keep a reusable vector-independent high-quality raster, without upscaling.
    return p


files=[]
for scaler in ['r16','r13']:
    for det in DETECTORS:files.append(draw(det,scaler))


def md_table(rows,columns):
    best={k:(min if k=='FPR' else max)(float(r[k]) for r in rows) for k in columns}
    lines=['|方法|'+'|'.join(DISPLAY.get(k,k)+(' ↓' if k=='FPR' else ' ↑') for k in columns)+'|',
           '|---|'+'|'.join(['---:']*len(columns))+'|']
    for r in rows:
        fields=[]
        for k in columns:
            text=f'{100*float(r[k]):.2f}'
            if math.isclose(float(r[k]),best[k],abs_tol=1e-12,rel_tol=0):text=f'**{text}**'
            fields.append(text)
        lines.append('|'+r['label']+'|'+'|'.join(fields)+'|')
    return lines


lines=['# R20 双测试集对比表（含历史 R17 消融）','',
       '主表采用与用户截图一致的 R16 scaler；R13 scaler 单独列在后半部分。单位为%，生成器等权MACRO，'
       '外挂为三seed指标均值，不是分数集成。固定严格p_fake>0.5。各列最优加粗；'
       '按未舍入值比较，1e-12数值误差内作并列。', '',
       '绿色PNG行是本轮重新训练的uniform01和weighted01；其余为已冻结的历史对照。'
       '模型的损失/选模并非全部相同：R05保持历史BCE选模，其他TCN沿用DDA验证固定0.5最高BACC。', '',
       '原图原头、R05、旧TCN与新坐标均使用相同有效外测样本。A01为152,581张/17生成器；'
       'GenImage为R17固定子集排除9张已知DDA开发重叠后的99,991张/8生成器，非官方完整评测分区；'
       '两套均已见。FatFormer/C2P-CLIP的R05是旧结构在相应鉴伪器上的既存重训模型。','']
for scaler in ['r16','r13']:
    lines += [f'## {scaler.upper()} '+('主表' if scaler=='r16' else '附表'),'']
    for det,label in DETECTORS.items():
        lines += [f'### {label}','']
        for dataset,(title,n) in DATASETS.items():
            lines += [f'**{title}**','',*md_table(table_rows(det,dataset,scaler),FULL),'']
lines += ['## 新坐标相对各对照的完整差值','',
          '差值单位为百分点，以下同时给出相对原头、R05、历史等间距TCN、历史未归一化加权TCN；'
          'weighted01还与本轮uniform01配对。ΔFPR>0表示真图误报增加，ΔTPR>0表示假图检出增加。', '']
for scaler in ['r16','r13']:
    for dataset in DATASETS:
        lines += [f'### {scaler.upper()} / {dataset} / MACRO','',
                  '|鉴伪器|新坐标|对照|'+'|'.join('Δ'+DISPLAY.get(k,k) for k in FULL)+'|',
                  '|---|---|---|'+'|'.join(['---:']*len(FULL))+'|']
        frame=ps[(ps.scaler==scaler)&(ps.dataset==dataset)&(ps.group=='MACRO')]
        for r in frame.itertuples(index=False):
            newname=r.variant.split('_',1)[1]
            ref=r.reference
            refname=ref.split('_',1)[1] if ref.startswith(scaler+'_') else ref
            fields=[f'{100*getattr(r,"delta_"+k):+.2f}' for k in FULL]
            lines.append('|'+ '|'.join([DETECTORS[r.detector],LABELS[newname],LABELS[refname],*fields])+'|')
        lines.append('')
lines += ['## 混淆矩阵、训练与历史锚点','',
          '完整逐seed逐生成器指标及混淆矩阵.csv保留TN/FP/FN/TP整数；MACRO不填写混淆计数。'
          'ALL为每模型对样本汇总的整数计数，与生成器等权MACRO区分。新坐标逐seed完整差值另存CSV。', '',
          '60项新训练已全部完成；固定50,000训练图（24,996内容组）和5,000独立验证图（2,500组），无校准集。'
          '联合训练外挂，整体冻结鉴伪器。balanced BCE + λLsup，λ=0.1*min(1,(epoch−1)/30)，τ=0.1；'
          'Adam lr0.001、weight_decay0.01、batch64、无调度、最多500轮、patience30；'
          '验证最高BACC选模，同分优先较低BCE再优先较早轮次。实际36–205轮，选中7–199轮，'
          '3,852,132步，任务累计9.836小时（并行重叠）。逐任务详情和学习曲线见上级training_details.csv与learning_curves。', '',
          '历史R05五万、三seed、17生成器dev_fpr5锚点保留在上级historical_r05_dev_fpr5.csv；'
          '它与本轮固定0.5分开解释，不把跨阈值差异归因于模型改善。'
          '本轮未新增外测失败；A01保留17张历史无效排除，GenImage保留9张开发重叠排除。','']
(OUT/'完整对比表与配对差值.md').write_text('\n'.join(lines),encoding='utf8')

# A compact index for model-vs-model tradeoffs without relying on table highlights.
focus=ps[(ps.scaler=='r16')&(ps.group=='MACRO')&(ps.variant=='r16_weighted01')&
         ps.reference.isin(['native_full','R05_full_framework','r16_baseline','r16_quality_gaps','r16_uniform01'])]
focus.to_csv(OUT/'R16_加权归一化_双测试集完整配对差值.csv',index=False)
audit_path=OUT/'数值与红色最优值核验.json'
audit_path.write_text(json.dumps(dict(rule='Within each detector/dataset/scaler; unrounded MACRO three-seed means; max of 17 methods; absolute tie tolerance 1e-12',
                                    main_metrics=METRICS,source_common_methods_verified=True,
                                    identical_effective_samples_verified=True,cells=audit),ensure_ascii=False,indent=2),encoding='utf8')
import zipfile
with zipfile.ZipFile(OUT/'R20_双测试集结果表_全部文件.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in OUT.rglob('*'):
        if p.is_file() and p.suffix!='.zip' and p.name!='manifest.json':z.write(p,p.relative_to(OUT).as_posix())
all_files=[p for p in OUT.rglob('*') if p.is_file() and p.name!='manifest.json']
(OUT/'manifest.json').write_text(json.dumps(dict(status='COMPLETE',tables=10,methods_per_table=17,
        source_hashes={f'{root.name}/{name}':sha(root/name) for root,name in [(R17,'per_seed_generator_metrics.csv'),
                       (R20,'per_seed_generator_metrics.csv'),(R20,'paired_seed_mean.csv')]},
        files={p.relative_to(OUT).as_posix():sha(p) for p in all_files}),ensure_ascii=False,indent=2),encoding='utf8')
print('TABLES_COMPLETE',len(files),'DETAIL_ROWS',len(detail))
print(focus[['detector','dataset','reference','delta_AUC','delta_ACC','delta_BACC','delta_TNR','delta_TPR','delta_FPR']].to_string(index=False))
