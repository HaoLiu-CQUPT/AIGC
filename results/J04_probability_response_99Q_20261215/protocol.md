# J04｜原头判假概率响应，Q99 至 Q1
用上次三张图的完整抽样，不按原图分数匹配或重新抽样。AIGCDetectBenchmark 是 J01 的 6800 张外部图，按 ID 和源像素校验对齐到 R07/R08/R09。AIGI-Now 和 Chameleon 沿用 R38 的 1800 和 1000 张。R38 两者原图与五档分数、A01 原图与十二档分数复用，按 J01 的原始五档回核。每个新增 JPEG 独立从同一对齐 RGB 图编码，Pillow subsampling=2，optimize=False，progressive=False。五个完整鉴伪器保持冻结，官方变换、原头、float32、禁 TF32，与原 R29 一致。
D(q)=mean_i |sigmoid(z_i(q)) - sigmoid(z_i(原图))|，FatFormer 的 z 为假类减真类 logit。按所有抽样逐图等权，保留 99 个整数质量的实测点，不平滑、不插值、不按标签分组。d 是与该曲线比较的阈值，不在外测上选 d 或质量。无新训练或分类决策。校验同图、有限分数、原图和已知质量回放。保留所有分块，不替换失败图。
