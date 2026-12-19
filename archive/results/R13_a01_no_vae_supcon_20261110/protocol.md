# R13 去 VAE 后的档位与 Lsup 消融

2026-11-10 用户要求在 DDA、UnivFD、RINE、FatFormer、C2P-CLIP 上控制变量。主设计为去 VAE 的 12 档 / 八档 × BCE / BCE+Lsup 四格。复用 12 档去 VAE BCE，新增 12 档去 VAE + Lsup、八档去 VAE BCE、八档去 VAE + Lsup，每鉴伪器每新增变体三个固定 seed，共 45 个新增训练任务。保留有 VAE 的四个对应组合为额外对照。

每次直接比较只改一个因素。固定档位比较加入 Lsup，固定损失比较缩减档位，固定档位和损失比较去 VAE。八档只接收 J75–J40，12 档为 J95–J40 每 5 一档。去 VAE 组仅输入原图和 JPEG 特征，移除 VAE 重建输入和重建关系编码器，保持共享层初始化和融合输入宽度，重建槽恒零。沿用每个鉴伪器的固定 scaler，其历史拟合包含 R21。无 Lrel。Lsup 用原 R11/R12 监督对比公式，作用于融合前关系表征。去 VAE 时有效输入为 16 维 JPEG 关系加 16 个零。温度 0.1，批内同类异内容为正，异类为负。启用权重 0.1×min(1,(epoch−1)/30)，否则为零。总损失为类别平衡 BCE 加加权 Lsup。

复用已核验的 50,000 张 DDA 训练及 5,000 张验证数据、内容组、同组不重复 batch、冻结鉴伪器和缓存。仅外挂 A/B 联合训练。Adam，lr 0.001，weight decay 0.01，batch 64，无调度。最多 500 epoch，最高验证 BACC 选权重，同值较低 BCE 再较早 epoch。连续 30 epoch 无严格 BACC 增益早停。三个 seed 20261014/15/16。无校准。

新增权重全部开发冻结后才评测 AIGCDetectBenchmark 官方测试集，不以外测结果选权重、配置或阈值。使用已见的 152,581 张共同有效图和 17 个生成器，保留 17 张历史排除。标签 0 真、1 假，分数越大越假，严格 p_fake>0.5。逐 seed、逐生成器、MACRO、ALL 提供 AUC、ACC、BACC、TNR、TPR、FPR、precision、F1 和整数混淆矩阵。相对原图原头、R05 完整框架和直接消融参照报告全指标差值。DDA、UnivFD、RINE 用历史冻结 R05，FatFormer、C2P-CLIP 用对应鉴伪器上重训的完整 R05。历史 dev_fpr5 单列，DDA 验证与外测分表。
