# R16 八档有效视图 scaler 对照

在服务器 YL3 运行。五个冻结鉴伪器分别重训八档差分 TCN 去 VAE + Lsup 的三个原种子。唯一实验变量是 scaler 的拟合视图。R13 当前版使用 DDA 训练侧 x/J80/R21 的历史共享 scaler。R16 每个鉴伪器用同一训练清单的 x/J75/J70/J65/J60/J55/J50/J45/J40 共同拟合一个逐特征维 StandardScaler，共 50,000 张图 × 9 路特征，跨三个种子共享。按块使用 sklearn StandardScaler.partial_fit，输入和分块顺序固定。验证图、外测图不参与拟合。复用已缓存的原始冻结特征，对照不另训鉴伪器。

保持 R13 的代码、假类分数定义、训练/验证清单与顺序、结构、内容组 batch、同种子初始权重、Adam lr 0.001、weight decay 0.01、batch 64、恒定学习率、BCE + 逐步增权 Lsup。Lsup 温度 0.1，权重 0.1×min(1,(epoch−1)/30)，批内同类异内容为正对。最多 500 轮，DDA 固定 0.5 最高验证 BACC、同分最低验证 BCE、再同分最早轮次。30 轮无严格 BACC 改善早停，无校准集。每种子保存逐轮记录、最优权重、scaler 和开发预测。

全部 15 个任务冻结后，配对比较 DDA 验证、AIGCDetectBenchmark（历史共同有效 152581 张，17 生成器，17 个历史排除）以及 GenImage（排除与 DDA 开发集已知重叠的 9 张后 99991 张，8 生成器）。外测沿用 R14 的原图原头、R05 完整框架、R13 当前模型固定 0.5 的结果和样本清单。按生成器、MACRO 和 ALL 报告 AUC、AP（有可验证分数时）、ACC、BACC、TNR、TPR、FPR、precision、F1、TN/FP/FN/TP 及相对三种参照的差值。两套测试均为已见基准，内容部分重叠。单列历史 R05 五万训练、三 seed、17 生成器 MACRO 开发侧 FPR5 锚点。原图原头使用单个冻结模型，FatFormer 和 C2P-CLIP 的 R05 为以前在各自鉴伪器上重训的完整旧结构。
