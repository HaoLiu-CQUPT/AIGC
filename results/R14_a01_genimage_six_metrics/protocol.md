# AIGCDetectBenchmark 与 GenImage 的六指标对照

五个鉴伪器为 DDA、UnivFD、RINE、FatFormer、C2P-CLIP。主表沿用上次的 11 行，展示 AUC、AP、ACC、BACC、Precision、F1，附录保留固定 0.5 下的原图原分类头、同视野原头及 R05 完整框架。DDA、UnivFD、RINE 复用历史冻结 R05，FatFormer、C2P-CLIP 复用在对应鉴伪器重训的 R05 完整结构。历史 R05 dev_fpr5 锚点沿用 R13 单独表。

AIGCDetectBenchmark 使用原有共同有效样本 152,581 张、17 个生成器，保留 17 张历史排除，复用已保存分数补算 AP。GenImage 使用 R10 冻结特征、原生原头分数和内容审计掩码。主表覆盖八个官方生成器及排除 9 张已知与 DDA 开发重叠图后的 99,991 张。另列 100,000 张官方完整范围及 A01 无已知精确重叠诊断范围。两个基准均已见。诊断范围的单类生成器不进入 AUC、AP、BACC 的宏平均。

GenImage 复用 AIGCDetectBenchmark 同一批已在 DDA 开发侧选定的权重和 scaler。复用 R10 原图原头、同视野原头、R05 和 12 档 BCE 分数。其余九种方法每鉴伪器使用三个种子，补做 135 次冻结外挂推理。选定 epoch 和训练流程保持来源实验 R11、R12、R13 的记录。GenImage 无重新训练、选模、调参或校准。

标签 0 真、1 假，分数越高越假，固定严格概率大于 0.5，即 fake logit 大于 0。AP 采用官方代码的阶梯积分定义，按假类分数排序。每个生成器内先算指标，再在生成器间等权平均，最后汇总三个种子，原头使用单个冻结模型。ALL 指标按范围内所有图片汇总。完整记录逐种子逐生成器、ALL、MACRO 的检测指标与整数混淆矩阵，以及相对原头和 R05 的同样本配对差值。
