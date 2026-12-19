# A01 完整官方测试执行协议（2026-10-20续接）

本轮按TASK_PROMPT执行，其明确范围优先于历史共同协议中R02/R03禁止新增前向等不同任务限制。只执行A01；DDA作者权重、NPR、UnivFD、RINE-4class全部报告。所有图像、模型、统计计算在compute.example.invalid / researcher；本地仅代码准备、同步、文件哈希核验和查看。

当前完整官方ZIP已下载并完整SHA256核验。全部17目录、152598条目进入源图审计；其中1张DALLE2 Real JPEG截断，保留原始字节与失败，不用其他Real替换。主评估范围为152597张可解码合法图；任何额外处理失败将触发评分前检查，不静默删除。官方各生成器自己的Real对照和ProGAN均保留。旧1600图全保留并标记，本轮不称新盲测。

完整源图/像素/EXIF/JPEG/路径ID/内容组件/旧池重叠记录见data_manifest和审计清单；稳定ID为A01_+SHA256完整ZIP相对路径。近重复筛查和局限在audit_summary，不能视为穷尽语义独立性。内容重复在官方逐生成器归属中保留，统计共用组件权重。

参考与预算由config和image_lock冻结：中心裁至8倍数的同视野x/JPEG80/纯SD2.1 VAE；q80/420/optimize=False/progressive=False；VAE历史权重、posterior sample、按稳定ID的SHA256前8位种子、fp16、原归一化与latent缩放运算顺序、uint8截断，不加后JPEG、不改padding/mode/round。不按生成器选择VAE。N次VAE/JPEG、12N aligned基础前向与4N full前向为无缓存上限；功能smoke计入，精确像素和逐字节相同预处理张量可复用，所有实际调用/失败逐项记录。

四个完整冻结鉴伪器保留原LoRA/适配器/聚合/原头，头前d分别1024/512/768/1024。原完整前向同时获取h与raw logit，原完整头重放核验。主S采用共享P(d→32)+ReLU、两个64→16关系编码器+ReLU、r32、独立MLP32→16→1；S_X/S_J/S_V/S_R/Hx_LR/D_R及B0_aligned和原生全源图B0_full全部保留。D_R为共享P后96→27→1，比S多22参数。r坐标不赋予确定物理含义。

仅使用历史各自outer/seed模型、各自训练Scaler与开发阈值；不使用R03任务模型、inner/probe替代outer，不新建全DEV部署集成。DDA缺失开发对照已于10月19日在原2257图/2010组完成135次D_R和105次LR拟合，本次复用。320个outer在本次TEST性能前逐一重载，DEV完整二进制预测逐位相同，Scaler训练行与阈值来源验证。TEST不训练、拟合Scaler、选epoch/C/q/层/seed或调阈值。

S/D每seed五outer指标均值，再三seed均值；Hx_LR仅五确定性outer；不是预测集成或15倍独立图数。所有score是pre-sigmoid；probability仅sigmoid展示值，不宣称独立校准。分类严格score>各自阈值，B0_full单独使用原模型默认0阈值。开发5%目标不保证外部FPR。

所有方法在每检测器内部同一个有效交集评估；原图基线另保留所有可用合法图附表。逐生成器/17组等权宏/排除ProGAN的16组兼容宏/最差组，保存AUC/AP/ACC/bAcc/FPR/Fake检出率、FP与组件数、全部错误转移。主比较S_R对B0_aligned、Hx_LR、S_X、S_J、D_R；补充S_R−S_V、S_J−S_X、S_V−S_X及S_R−B0_full AUC。

2000次、seed20261019的外部内容组件配对bootstrap，全部方法/检测器/outer/seed共享实际组件顺序与权重矩阵；跨生成器共享Real共权，缺少两类的抽样记无效、不重抽。区间仅含固定模型/阈值的外部内容抽样，不含训练/开发选择/校准不确定性，多重比较未校正。不能把15模型或四检测器当独立随机样本。所有退化、误报增加和失败保留。

评分前preperformance_lock冻结全部代码/数据/组件/模型/Scaler/阈值/预算/主要比较与有效掩码。外部评分落盘后重载全部320学习模型，固定首末有效行保持原分片批形状，要求分数逐位相同；阈值文本核验atol1e-12/rtol0不事后放宽。原头同次前向重放逐位一致；历史缓存h的独立头重放采用原atol1e-4/rtol1e-5。

交付完整协议、代码、清单、模型依赖、压缩逐图预测、统计、日志、REPORT和PPT_SUMMARY；大图与h留服务器但给完整路径/哈希/分片索引。历史及新源图前后只读核验，本地逐文件SHA256同步校验。完成本轮后停止，不自动调参、扩池或运行其他实验。
