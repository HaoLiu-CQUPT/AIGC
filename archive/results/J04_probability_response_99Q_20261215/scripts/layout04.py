from curves04 import *
for file,h in metadata(OUT/'layout_lock.json')['files'].items():verified(OUT/file,h)
receipt=metadata(OUT/'completed.json')
records=list(csv.DictReader(verified(OUT/'probability_change.csv',receipt['files']['probability_change.csv']).open(encoding='utf-8-sig')))
assert len(records)==297
fig,axes=plt.subplots(3,5,figsize=(16,10.5))
fig.subplots_adjust(left=.067,right=.978,top=.817,bottom=.092,wspace=.33,hspace=.51)
fig.text(.02,.946,'三个数据集的 JPEG 判假概率响应',weight='bold',fontsize=18)
fig.text(.02,.904,'同一列使用相同的纵轴刻度。每个质量档都从原图独立压缩，先取判假概率变化的绝对值，再对全部抽样求平均。',fontsize=11.5,color=MUTE)
for i,(ds,name) in enumerate(NAMES.items()):
    sub=[r for r in records if r['dataset']==name]
    assert [int(r['jpeg_quality']) for r in sub]==list(Q)
    for j,(d,display) in enumerate(DETS.items()):
        panel(axes[i,j],np.array([float(r[display]) for r in sub]),display if i==0 else '',max(float(r[display]) for r in records))
    fig.text(.023,axes[i,0].get_position().y1+(.043 if i==0 else .014),name+'   /   '+format(DS[ds],',')+' 张',weight='bold',fontsize=11.5,color=BLUE)
fig.text(.5,.025,'JPEG 质量从 99 递减至 1，向右压缩增强。纵轴以概率为单位，0.10 表示平均绝对变化为 10 个百分点。',ha='center',fontsize=11,color=MUTE)
emit(fig,'Comparison')
files=list(receipt['files'])
bundle='JPEG_probability_99Q.zip'
with zipfile.ZipFile(OUT/'new.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in files:
        if f!=bundle:z.write(OUT/f,f)
(OUT/'new.zip').replace(OUT/bundle)
receipt['files']={f:sha(OUT/f) for f in files}
receipt['layout_update']=utc()
dump(OUT/'completed.json',receipt)
print('updated',utc())
