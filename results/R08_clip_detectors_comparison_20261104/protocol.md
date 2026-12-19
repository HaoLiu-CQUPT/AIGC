# R08：新增 CLIP 鉴伪器三方比较（2026-11-04）

用户授权新增除 UnivFD/RINE 之外的 CLIP 鉴伪器，并在训练后自动完成 AIGCDetectBenchmark 的原图 baseline、R05 完整结构、新 12 档 TCN 对照。候选锁定 FatFormer 官方 4-class checkpoint、C2P-CLIP 官方 20240901 checkpoint；不按本轮外测效果更换候选或权重。

## 三方参照及额外受控对照

1. native_full：作者完整冻结模型、原生原图预处理与原分类输出，绝不以 CLIP 骨干或另训 LR/MLP 替代。另存 native_aligned 说明框架输入对齐的影响。
2. r05_legacy_bce：新增鉴伪器没有历史 R05 外挂权重，必须从头训练 R05 的 pre_x_concat 完整结构（x/J80/R21、共享 P、E_J/E_R 各16维、拼接32维、MLP），沿用 R05 Adam/批采样/最低验证 BCE 选模和早停；取消校准，只按固定0.5外测。它是“R05结构在新鉴伪器上重训”，不是已有历史权重，也不是历史FPR5%结果。
3. tcn12_bce：严格使用已登记 R07 主结构和 BCE；不按外测选择 SupCon/relative/both。沿用 R07 内容组唯一batch、固定0.5验证BACC选模/早停。
4. single_j80：额外用同一 R07 训练与选模流程重训单档结构，分离训练流程与结构变化；不能代替上面的原R05流程对照。

全部外挂每鉴伪器分别训练3seed：20261014/20261015/20261016。完整冻结鉴伪器骨干、原头、文本/视觉适配器；不微调、不为测试集另训。原图 baseline 为同一固定模型，不虚构三个训练seed。

## 数据及训练

复用 R07 已审计 DDA COCO-SD-2 的50000训练/5000验证清单（24996/2500内容组）；原5000校准组不使用、不并入训练。复用已有固定 SD2.1 R21 重建及对齐规则。核验原文件/对齐像素/R21文件哈希，核查清单级已知精确重叠；继承历史审计范围，不将缺少官方训练图清单冒称为完整去重证明。新增失败按共同内容组排除，两个新增鉴伪器的全部条件共用有效开发/外测样本。

JPEG质量为95/90/85/80/75/70/65/60/55/50/45/40，从同一对齐原图各自独立生成，subsampling=2、optimize=False、progressive=False。每鉴伪器的共享 StandardScaler 仅在训练侧 x/J80/R21 拟合，固定给所有结构。P后作有符号差分，质量编码Linear1→32，两层Conv1d32→32(k3,pad1)+ReLU，沿质量均值池化，接R07双关系编码器和MLP。只使用类别平衡 BCE，辅助损失权重均为0。

Adam lr0.001、weight_decay0.01、batch64、无学习率调度，最多500epoch、patience30。R05流程以最低验证BCE选模并早停；受控single及TCN按严格0.5验证BACC最高选模，同BACC按BCE更低、再按epoch更早；30epoch无严格BACC提升早停。逐epoch保存训练/验证loss、完整指标、训练步数、耗时、实际/选中epoch及参数/权重/特征/代码哈希与重载验证。不能把不同早停轨迹的差异仅归因于结构。

## 接口核验

C2P-CLIP：完整作者模型的归一化768维视觉投影为原FC输入；严格加载官方完整推理权重，原输出为fake logit。仅替换初始化时的联网预训练加载，使用官方CLIP配置构造后严格加载完整checkpoint，不改变forward。

FatFormer：作者模型有图像条件文本分支，不能拿裸CLIP embedding当完整鉴伪器。完整执行原forward，读取其分类计算的原输入：归一化CLS768、归一化增强图像768、真假条件文本各768，共3072维；以冻结logit_scale重放完整两路相似度相加，核验与作者两类输出一致。原图baseline始终用原完整forward。保留所有频率适配器、文本条件和交互模块，不训练它们。官方transform为Resize(256,256)+CenterCrop224+ImageNet normalization；C2P沿用官方小图平铺/CenterCrop224/CLIP normalization。逐样本小批量重放核验批尺寸不改变特征及分数。

官方4-class权重文件头确认FatFormer适配器在视觉block7/15/23，共3个（不能照抄CLI默认8）；上下文为8×768。构造参数以官方checkpoint为准并严格加载全部原权重。attempt_001仅完成准备和外挂形状/梯度检查，尚未读取完整权重、未训练、未外测；为修正原生模型构造配置保留该尝试代码/状态/日志后重新锁定，研究方案不变。每次加载前核验解压官方源码与锁定archive逐文件一致。

## 外测与报告

全部18个外挂开发任务完成、DDA侧选模和Scaler冻结后，自动开始外部特征和三方评测；AIGCDetectBenchmark为已见基准，不称新盲测。继承R07外测152581历史有效图和17历史排除；新增失败真实保留，两个鉴伪器和所有条件使用同一交集。标签0真1假，高分判假，严格p_fake>0.5（二元logit>0；FatFormer二类logit_fake−logit_real>0）。不在测试侧选架构、权重、epoch、阈值或数据量。

逐鉴伪器/生成器、17生成器等权MACRO、ALL分别报告AUC、ACC、BACC、TNR、TPR、FPR、precision/F1、TN/FP/FN/TP及相对native_full与r05_legacy_bce的配对差值；额外报告single_j80参照。MACRO/seed均值不伪造整数混淆矩阵。给出每seed原始指标、均值/样本标准差、实际训练记录和学习曲线、退化及样本失败。历史UnivFD/RINE R05 FPR5%截图仅作单独历史回顾，不跨鉴伪器或阈值算增益。

代码/配置/官方源代码和权重锁定后启动。仅用空闲GPU5/6，监测进程和进度，不终止其他作业。外部报告独立从保存分数重算复核后才能宣称完成。

官方来源：
- https://github.com/Michel-liu/FatFormer
- https://drive.google.com/file/d/1Q_Kgq4ygDf8XEHgAf-SgDN6Ru_IOTLkj/view
- https://github.com/chuangchuangtan/C2P-CLIP-DeepfakeDetection
- https://drive.google.com/drive/folders/1WZStlW2zpH85NZit1-JADMvzovEEZEj9
